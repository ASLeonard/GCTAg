#include "gpu_cublaslt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
  #include <omp.h>
#endif

#include "cpu.h"
#include "mem.hpp"
#include "mlma_woodbury.hpp"

#ifdef GCTA_USE_CUDA
  #include <cuda_runtime_api.h>
  #include <cublasLt.h>
  #include <cublas_v2.h>
  #include <cusolverDn.h>
#endif

namespace gcta_gpu {

#ifdef GCTA_USE_CUDA

namespace {

constexpr size_t kWorkspaceBytes = 32ULL << 20;

inline int round_up_i(int v, int align) noexcept {
    return ((v + align - 1) / align) * align;
}

inline void clear_cuda_sticky_error() noexcept {
    (void)cudaGetLastError();
}

inline bool cuda_ok(cudaError_t err) noexcept {
    if (err == cudaSuccess) return true;
    clear_cuda_sticky_error();
    return false;
}

inline std::string cuda_err_str(cudaError_t err) {
    const char* name = cudaGetErrorName(err);
    const char* msg  = cudaGetErrorString(err);
    return std::string(name ? name : "cudaError") + ": " + (msg ? msg : "unknown");
}

inline bool is_ptr_aligned(const void* p, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(p) % align) == 0;
}

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() noexcept = default;
    ~DeviceBuffer() { reset(); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : ptr_(o.ptr_), count_(o.count_) { o.ptr_ = nullptr; o.count_ = 0; }
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) { reset(); ptr_ = o.ptr_; count_ = o.count_; o.ptr_ = nullptr; o.count_ = 0; }
        return *this;
    }

    void reset() noexcept {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
            clear_cuda_sticky_error();
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    bool try_allocate(size_t count) noexcept {
        if (count <= count_ && ptr_ != nullptr) return true;
        reset();
        if (count == 0) return true;
        void* p = nullptr;
        if (!cuda_ok(cudaMalloc(&p, count * sizeof(T)))) return false;
        ptr_ = static_cast<T*>(p);
        count_ = count;
        return true;
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return count_; }
    size_t bytes() const noexcept { return count_ * sizeof(T); }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
};

template <typename T>
class HostStagingBuffer {
public:
    HostStagingBuffer() noexcept = default;
    ~HostStagingBuffer() { reset(); }
    HostStagingBuffer(const HostStagingBuffer&) = delete;
    HostStagingBuffer& operator=(const HostStagingBuffer&) = delete;

    void reset() noexcept {
        if (ptr_ != nullptr) {
            if (pinned_) {
                cudaFreeHost(ptr_);
                clear_cuda_sticky_error();
            } else {
                ::operator delete(ptr_, std::align_val_t{64});
            }
            ptr_ = nullptr;
            count_ = 0;
            pinned_ = false;
        }
    }

    bool ensure(size_t count) noexcept {
        if (count <= count_ && ptr_ != nullptr) return true;
        reset();
        if (count == 0) return true;
        void* p = nullptr;
        if (cuda_ok(cudaHostAlloc(&p, count * sizeof(T), cudaHostAllocDefault))) {
            pinned_ = true;
        } else {
            p = ::operator new(count * sizeof(T), std::align_val_t{64}, std::nothrow);
            if (!p) return false;
            pinned_ = false;
        }
        ptr_ = static_cast<T*>(p);
        count_ = count;
        return true;
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
    bool pinned_ = false;
};

struct StreamEventPair {
    cudaStream_t stream_a = nullptr;
    cudaStream_t stream_b = nullptr;
    cudaEvent_t  ev_a[2]{nullptr, nullptr};
    cudaEvent_t  ev_b[2]{nullptr, nullptr};
    bool ready = false;

    bool ensure() noexcept {
        if (ready) return true;
        if (!cuda_ok(cudaStreamCreateWithFlags(&stream_a, cudaStreamNonBlocking)) ||
            !cuda_ok(cudaStreamCreateWithFlags(&stream_b, cudaStreamNonBlocking))) {
            destroy();
            return false;
        }
        for (int i = 0; i < 2; ++i) {
            if (!cuda_ok(cudaEventCreateWithFlags(&ev_a[i], cudaEventDisableTiming)) ||
                !cuda_ok(cudaEventCreateWithFlags(&ev_b[i], cudaEventDisableTiming))) {
                destroy();
                return false;
            }
        }
        ready = true;
        return true;
    }

    void destroy() noexcept {
        for (int i = 0; i < 2; ++i) {
            if (ev_a[i]) { cudaEventDestroy(ev_a[i]); ev_a[i] = nullptr; }
            if (ev_b[i]) { cudaEventDestroy(ev_b[i]); ev_b[i] = nullptr; }
        }
        if (stream_a) { cudaStreamDestroy(stream_a); stream_a = nullptr; }
        if (stream_b) { cudaStreamDestroy(stream_b); stream_b = nullptr; }
        ready = false;
        clear_cuda_sticky_error();
    }

    ~StreamEventPair() { destroy(); }
};

struct AlgoKey {
    int compute_type = 0, scale_type = 0, type_a = 0, type_b = 0, type_c = 0;
    int trans_a = 0, trans_b = 0, m_bucket = 0, n_bucket = 0, k_bucket = 0;
    int lda_align = 0, ldb_align = 0, ldc_align = 0;
    uint32_t ptra_align = 0, ptrb_align = 0, ptrc_align = 0;

    bool operator==(const AlgoKey&) const noexcept = default;
};

struct AlgoKeyHash {
    size_t operator()(const AlgoKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint32_t v) {
            h ^= static_cast<uint64_t>(v);
            h *= 1099511628211ULL;
        };
        mix(static_cast<uint32_t>(k.compute_type)); mix(static_cast<uint32_t>(k.scale_type));
        mix(static_cast<uint32_t>(k.type_a));       mix(static_cast<uint32_t>(k.type_b));
        mix(static_cast<uint32_t>(k.type_c));       mix(static_cast<uint32_t>(k.trans_a));
        mix(static_cast<uint32_t>(k.trans_b));      mix(static_cast<uint32_t>(k.m_bucket));
        mix(static_cast<uint32_t>(k.n_bucket));     mix(static_cast<uint32_t>(k.k_bucket));
        mix(static_cast<uint32_t>(k.lda_align));    mix(static_cast<uint32_t>(k.ldb_align));
        mix(static_cast<uint32_t>(k.ldc_align));    mix(k.ptra_align);
        mix(k.ptrb_align);                          mix(k.ptrc_align);
        return static_cast<size_t>(h);
    }
};

inline int dim_bucket(int d) noexcept {
    if (d <= 64) return 64;
    if (d <= 256) return round_up_i(d, 64);
    if (d <= 1024) return round_up_i(d, 256);
    if (d <= 4096) return round_up_i(d, 1024);
    return round_up_i(d, 4096);
}

inline int stride_align_class(int ld, int elem_bytes) noexcept {
    const size_t bytes = static_cast<size_t>(ld) * static_cast<size_t>(elem_bytes);
    if (bytes % 16 == 0) return 16;
    if (bytes % 8 == 0) return 8;
    if (bytes % 4 == 0) return 4;
    return 1;
}

inline uint32_t ptr_align_class(const void* p) noexcept {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    if (addr == 0) return 256u;
    if ((addr & 255u) == 0) return 256u;
    if ((addr & 127u) == 0) return 128u;
    if ((addr & 63u) == 0)  return 64u;
    if ((addr & 31u) == 0)  return 32u;
    if ((addr & 15u) == 0)  return 16u;
    if ((addr & 7u) == 0)   return 8u;
    if ((addr & 3u) == 0)   return 4u;
    if ((addr & 1u) == 0)   return 2u;
    return 1u;
}

struct GpuContext {
    std::mutex algo_mu;
    std::mutex edge_mu;
    std::mutex workspace_mu;
    std::mutex dense_mu;
    GpuDeviceInfo info;
    cublasLtHandle_t lt_handle = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasHandle_t blas_handle = nullptr;
    cusolverDnHandle_t solver_handle = nullptr;
    cudaStream_t default_stream = nullptr;
    void* workspace_dev = nullptr;
    size_t workspace_bytes = 0;
    cudaEvent_t workspace_done_ev = nullptr;
    bool workspace_event_recorded = false;
    std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoKeyHash> algo_cache;
    DeviceBuffer<uint8_t> edge_dev[3];  // Reusable fallback buffers for A, B, C (guarded by edge_mu)
};

GpuContext& ctx() {
    static GpuContext instance;
    return instance;
}

bool ensure_blas_handle(GpuContext& c) noexcept {
    if (c.blas_handle) return true;
    if (!c.default_stream) return false;
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        clear_cuda_sticky_error();
        return false;
    }
    // CUBLAS_DEFAULT_MATH uses full IEEE-754 FP32 FMA (TF32 requires CUBLAS_TF32_TENSOR_OP_MATH).
    if (cublasSetStream(h, c.default_stream) != CUBLAS_STATUS_SUCCESS ||
        cublasSetMathMode(h, CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(h);
        clear_cuda_sticky_error();
        return false;
    }
    c.blas_handle = h;
    return true;
}

bool ensure_solver_handle(GpuContext& c) noexcept {
    if (c.solver_handle) return true;
    if (!c.default_stream) return false;
    cusolverDnHandle_t h = nullptr;
    if (cusolverDnCreate(&h) != CUSOLVER_STATUS_SUCCESS) {
        clear_cuda_sticky_error();
        return false;
    }
    if (cusolverDnSetStream(h, c.default_stream) != CUSOLVER_STATUS_SUCCESS) {
        cusolverDnDestroy(h);
        clear_cuda_sticky_error();
        return false;
    }
    c.solver_handle = h;
    return true;
}

size_t current_avail_vram_bytes() noexcept {
    const size_t cap = usable_vram_bytes();
    size_t free_b = cap, total_b = cap;
    if (!cuda_ok(cudaMemGetInfo(&free_b, &total_b))) {
        return cap;
    }
    const size_t reserve = std::min<size_t>(512ULL << 20, free_b / 10ULL);
    const size_t safe_free = (free_b > reserve) ? (free_b - reserve) : (free_b / 2ULL);
    return std::min(cap, safe_free);
}

bool select_or_query_algo(
    GpuContext& c,
    cublasLtMatmulDesc_t op_desc,
    cublasLtMatrixLayout_t layout_a,
    cublasLtMatrixLayout_t layout_b,
    cublasLtMatrixLayout_t layout_c,
    const AlgoKey& key,
    cublasLtMatmulAlgo_t& out_algo,
    size_t& out_ws_bytes)
{
    {
        std::lock_guard<std::mutex> lk(c.algo_mu);
        if (auto it = c.algo_cache.find(key); it != c.algo_cache.end()) {
            cublasLtMatmulHeuristicResult_t chk{};
            if (cublasLtMatmulAlgoCheck(c.lt_handle, op_desc, layout_a, layout_b,
                                        layout_c, layout_c, &it->second, &chk) == CUBLAS_STATUS_SUCCESS &&
                chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= c.workspace_bytes) {
                out_algo = it->second;
                out_ws_bytes = chk.workspaceSize;
                return true;
            }
            c.algo_cache.erase(it);
        }
    }

    cublasLtMatmulPreference_t local_pref = nullptr;
    cublasLtMatmulPreference_t use_pref = c.pref;
    if (cublasLtMatmulPreferenceCreate(&local_pref) == CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceSetAttribute(
            local_pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &c.workspace_bytes, sizeof(c.workspace_bytes));
        cublasLtMatmulPreferenceSetAttribute(
            local_pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &key.ptra_align, sizeof(key.ptra_align));
        cublasLtMatmulPreferenceSetAttribute(
            local_pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &key.ptrb_align, sizeof(key.ptrb_align));
        cublasLtMatmulPreferenceSetAttribute(
            local_pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &key.ptrc_align, sizeof(key.ptrc_align));
        cublasLtMatmulPreferenceSetAttribute(
            local_pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &key.ptrc_align, sizeof(key.ptrc_align));
        use_pref = local_pref;
    }

    constexpr int kMaxResults = 8;
    cublasLtMatmulHeuristicResult_t results[kMaxResults]{};
    int returned = 0;
    const cublasStatus_t h_st = cublasLtMatmulAlgoGetHeuristic(
        c.lt_handle, op_desc, layout_a, layout_b, layout_c, layout_c,
        use_pref, kMaxResults, results, &returned);
    if (local_pref) cublasLtMatmulPreferenceDestroy(local_pref);
    if (h_st != CUBLAS_STATUS_SUCCESS || returned <= 0) {
        return false;
    }
    for (int i = 0; i < returned; ++i) {
        if (results[i].state == CUBLAS_STATUS_SUCCESS &&
            results[i].workspaceSize <= c.workspace_bytes) {
            out_algo = results[i].algo;
            out_ws_bytes = results[i].workspaceSize;
            std::lock_guard<std::mutex> lk(c.algo_mu);
            if (c.algo_cache.size() < 2048) c.algo_cache.emplace(key, out_algo);
            return true;
        }
    }
    return false;
}

bool run_cublaslt_matmul(
    cublasComputeType_t compute_type, cudaDataType_t scale_type,
    cudaDataType_t type_a, cudaDataType_t type_b, cudaDataType_t type_c,
    cublasOperation_t op_a, cublasOperation_t op_b,
    int M, int N, int K,
    const void* alpha, const void* A_dev, int lda,
    const void* B_dev, int ldb,
    const void* beta, void* C_dev, int ldc,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return true;
    GpuContext& c = ctx();
    if (!c.lt_handle) return false;

    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    auto cleanup = [&]() noexcept {
        if (lc) cublasLtMatrixLayoutDestroy(lc);
        if (lb) cublasLtMatrixLayoutDestroy(lb);
        if (la) cublasLtMatrixLayoutDestroy(la);
        if (op_desc) cublasLtMatmulDescDestroy(op_desc);
    };

    if (cublasLtMatmulDescCreate(&op_desc, compute_type, scale_type) != CUBLAS_STATUS_SUCCESS) {
        cleanup();
        return false;
    }
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a));
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b));

    const uint64_t a_rows = (op_a == CUBLAS_OP_N) ? M : K;
    const uint64_t a_cols = (op_a == CUBLAS_OP_N) ? K : M;
    const uint64_t b_rows = (op_b == CUBLAS_OP_N) ? K : N;
    const uint64_t b_cols = (op_b == CUBLAS_OP_N) ? N : K;

    if (cublasLtMatrixLayoutCreate(&la, type_a, a_rows, a_cols, lda) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&lb, type_b, b_rows, b_cols, ldb) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&lc, type_c, M, N, ldc) != CUBLAS_STATUS_SUCCESS) {
        cleanup();
        return false;
    }

    auto elem_sz = [](cudaDataType_t dt) noexcept {
        return dt == CUDA_R_8I ? 1 : (dt == CUDA_R_16F ? 2 : (dt == CUDA_R_64F ? 8 : 4));
    };
    const AlgoKey key{
        static_cast<int>(compute_type), static_cast<int>(scale_type),
        static_cast<int>(type_a), static_cast<int>(type_b), static_cast<int>(type_c),
        static_cast<int>(op_a), static_cast<int>(op_b),
        dim_bucket(M), dim_bucket(N), dim_bucket(K),
        stride_align_class(lda, elem_sz(type_a)),
        stride_align_class(ldb, elem_sz(type_b)),
        stride_align_class(ldc, elem_sz(type_c)),
        ptr_align_class(A_dev),
        ptr_align_class(B_dev),
        ptr_align_class(C_dev)
    };

    cublasLtMatmulAlgo_t algo{};
    size_t algo_ws_bytes = 0;
    bool ok = select_or_query_algo(c, op_desc, la, lb, lc, key, algo, algo_ws_bytes);
    if (ok) {
        cudaStream_t eff_stream = stream ? stream : c.default_stream;
        if (algo_ws_bytes > 0 && c.workspace_dev != nullptr && c.workspace_bytes >= algo_ws_bytes) {
            std::lock_guard<std::mutex> ws_lk(c.workspace_mu);
            if (c.workspace_event_recorded && c.workspace_done_ev != nullptr &&
                !cuda_ok(cudaStreamWaitEvent(eff_stream, c.workspace_done_ev, 0))) {
                ok = false;
            } else {
                ok = (cublasLtMatmul(c.lt_handle, op_desc, alpha, A_dev, la, B_dev, lb, beta,
                                     C_dev, lc, C_dev, lc, &algo, c.workspace_dev, c.workspace_bytes,
                                     eff_stream) == CUBLAS_STATUS_SUCCESS);
                if (c.workspace_done_ev != nullptr) {
                    if (cuda_ok(cudaEventRecord(c.workspace_done_ev, eff_stream))) {
                        c.workspace_event_recorded = true;
                    } else {
                        cudaStreamSynchronize(eff_stream);
                        c.workspace_event_recorded = false;
                    }
                }
            }
        } else {
            ok = (cublasLtMatmul(c.lt_handle, op_desc, alpha, A_dev, la, B_dev, lb, beta,
                                 C_dev, lc, C_dev, lc, &algo, nullptr, 0,
                                 eff_stream) == CUBLAS_STATUS_SUCCESS);
        }
    }
    cleanup();
    return ok;
}

bool stage_edge_matrix_d2d(
    DeviceBuffer<uint8_t>& buf, const void* src, int ld_src,
    int rows, int cols, int rows_pad, int cols_pad, size_t elem_b, cudaStream_t s)
{
    const size_t need = static_cast<size_t>(rows_pad) * static_cast<size_t>(cols_pad) * elem_b;
    if (!buf.try_allocate(need) || !cuda_ok(cudaMemsetAsync(buf.data(), 0, need, s))) return false;
    return cuda_ok(cudaMemcpy2DAsync(
        buf.data(), static_cast<size_t>(rows_pad) * elem_b,
        src, static_cast<size_t>(ld_src) * elem_b,
        static_cast<size_t>(rows) * elem_b, static_cast<size_t>(cols),
        cudaMemcpyDeviceToDevice, s));
}

bool run_padded_edge_matmul(
    cublasComputeType_t compute_type, cudaDataType_t scale_type,
    cudaDataType_t type_ab, cudaDataType_t type_c,
    size_t ab_bytes, size_t c_bytes, int align_mult,
    cublasOperation_t op_a, cublasOperation_t op_b,
    int M, int N, int K,
    const void* alpha, const void* A_dev, int lda,
    const void* B_dev, int ldb,
    const void* beta, void* C_dev, int ldc,
    bool beta_is_zero, const void* zero_beta,
    cudaStream_t stream)
{
    GpuContext& c = ctx();
    std::lock_guard<std::mutex> lk(c.edge_mu);
    cudaStream_t s = stream ? stream : c.default_stream;

    const int m_pad = round_up_i(M, align_mult);
    const int n_pad = round_up_i(N, align_mult);
    const int k_pad = round_up_i(K, align_mult);
    const bool tA = (op_a == CUBLAS_OP_T);
    const bool tB = (op_b == CUBLAS_OP_T);
    const int a_r = tA ? K : M, a_c = tA ? M : K, a_rp = tA ? k_pad : m_pad, a_cp = tA ? m_pad : k_pad;
    const int b_r = tB ? N : K, b_c = tB ? K : N, b_rp = tB ? n_pad : k_pad, b_cp = tB ? k_pad : n_pad;

    auto sync_and_fail = [&]() noexcept {
        if (s) { cudaStreamSynchronize(s); clear_cuda_sticky_error(); }
        return false;
    };

    if (!stage_edge_matrix_d2d(c.edge_dev[0], A_dev, lda, a_r, a_c, a_rp, a_cp, ab_bytes, s) ||
        !stage_edge_matrix_d2d(c.edge_dev[1], B_dev, ldb, b_r, b_c, b_rp, b_cp, ab_bytes, s)) {
        return sync_and_fail();
    }
    const size_t need_c = static_cast<size_t>(m_pad) * static_cast<size_t>(n_pad) * c_bytes;
    if (!c.edge_dev[2].try_allocate(need_c)) return sync_and_fail();
    if (!beta_is_zero) {
        if ((m_pad > M || n_pad > N) && !cuda_ok(cudaMemsetAsync(c.edge_dev[2].data(), 0, need_c, s))) {
            return sync_and_fail();
        }
        if (!cuda_ok(cudaMemcpy2DAsync(
                c.edge_dev[2].data(), static_cast<size_t>(m_pad) * c_bytes,
                C_dev, static_cast<size_t>(ldc) * c_bytes,
                static_cast<size_t>(M) * c_bytes, static_cast<size_t>(N),
                cudaMemcpyDeviceToDevice, s))) {
            return sync_and_fail();
        }
    }
    if (!run_cublaslt_matmul(
            compute_type, scale_type, type_ab, type_ab, type_c, op_a, op_b,
            m_pad, n_pad, k_pad,
            alpha, c.edge_dev[0].data(), a_rp, c.edge_dev[1].data(), b_rp,
            beta_is_zero ? zero_beta : beta, c.edge_dev[2].data(), m_pad, s)) {
        return sync_and_fail();
    }
    if (!cuda_ok(cudaMemcpy2DAsync(
            C_dev, static_cast<size_t>(ldc) * c_bytes,
            c.edge_dev[2].data(), static_cast<size_t>(m_pad) * c_bytes,
            static_cast<size_t>(M) * c_bytes, static_cast<size_t>(N),
            cudaMemcpyDeviceToDevice, s))) {
        return sync_and_fail();
    }
    return cuda_ok(cudaStreamSynchronize(s));
}

bool gemm_s8s8s32_tn_dev_impl(
    int M, int N, int K,
    const int8_t* A_kn_dev, int lda,
    const int8_t* B_kn_dev, int ldb,
    int32_t beta, int32_t* C_col_dev, int ldc, cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return true;
    const int32_t alpha_i32 = 1, beta_i32 = beta, zero_i32 = 0;
    const bool aligned_ok =
        (K % 16 == 0) && (lda % 16 == 0) && (ldb % 16 == 0) && (ldc % 4 == 0) &&
        is_ptr_aligned(A_kn_dev, 16) && is_ptr_aligned(B_kn_dev, 16) && is_ptr_aligned(C_col_dev, 16);

    if (aligned_ok && run_cublaslt_matmul(
            CUBLAS_COMPUTE_32I, CUDA_R_32I, CUDA_R_8I, CUDA_R_8I, CUDA_R_32I,
            CUBLAS_OP_T, CUBLAS_OP_N, M, N, K,
            &alpha_i32, A_kn_dev, lda, B_kn_dev, ldb, &beta_i32, C_col_dev, ldc, stream)) {
        return true;
    }
    return run_padded_edge_matmul(
        CUBLAS_COMPUTE_32I, CUDA_R_32I, CUDA_R_8I, CUDA_R_32I, 1, 4, 16,
        CUBLAS_OP_T, CUBLAS_OP_N, M, N, K,
        &alpha_i32, A_kn_dev, lda, B_kn_dev, ldb, &beta_i32, C_col_dev, ldc,
        beta == 0, &zero_i32, stream);
}

bool gemm_fp16_colmajor_dev_impl(
    char transA, char transB, int m, int n, int k,
    float alpha, const uint16_t* A_dev, int lda, const uint16_t* B_dev, int ldb,
    float beta, float* C_dev, int ldc, cudaStream_t stream)
{
    if (m <= 0 || n <= 0 || k <= 0) return true;
    const cublasOperation_t op_a = (transA == 'T' || transA == 't') ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_b = (transB == 'T' || transB == 't') ? CUBLAS_OP_T : CUBLAS_OP_N;
    if (run_cublaslt_matmul(
            CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_16F, CUDA_R_32F,
            op_a, op_b, m, n, k, &alpha, A_dev, lda, B_dev, ldb, &beta, C_dev, ldc, stream)) {
        return true;
    }
    const float zero_f32 = 0.0f;
    return run_padded_edge_matmul(
        CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_32F, 2, 4, 8,
        op_a, op_b, m, n, k,
        &alpha, A_dev, lda, B_dev, ldb, &beta, C_dev, ldc,
        beta == 0.0f, &zero_f32, stream);
}

bool gemm_fp32_colmajor_dev_impl(
    char transA, char transB, int m, int n, int k,
    float alpha, const float* A_dev, int lda, const float* B_dev, int ldb,
    float beta, float* C_dev, int ldc, cudaStream_t stream)
{
    if (m <= 0 || n <= 0 || k <= 0) return true;
    const cublasOperation_t op_a = (transA == 'T' || transA == 't') ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_b = (transB == 'T' || transB == 't') ? CUBLAS_OP_T : CUBLAS_OP_N;
    if (run_cublaslt_matmul(
            CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F,
            op_a, op_b, m, n, k, &alpha, A_dev, lda, B_dev, ldb, &beta, C_dev, ldc, stream)) {
        return true;
    }
    const float zero_f32 = 0.0f;
    return run_padded_edge_matmul(
        CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, 4, 4, 4,
        op_a, op_b, m, n, k,
        &alpha, A_dev, lda, B_dev, ldb, &beta, C_dev, ldc,
        beta == 0.0f, &zero_f32, stream);
}

bool gemm_strip_tn(
    bool row_major, int rows, int cols, int K_pad16,
    const int8_t* A_kn, const int8_t* B_kn, int ldK,
    int32_t beta, int32_t* C_dev, int ldc, cudaStream_t stream)
{
    const int m_lt = row_major ? cols : rows;
    const int n_lt = row_major ? rows : cols;
    const int8_t* const a_lt = row_major ? B_kn : A_kn;
    const int8_t* const b_lt = row_major ? A_kn : B_kn;
    return gemm_s8s8s32_tn_dev_impl(m_lt, n_lt, K_pad16, a_lt, ldK, b_lt, ldK, beta, C_dev, ldc, stream);
}

bool syrk_lower_tn(
    bool row_major, int rows, int K_pad16,
    const int8_t* A_strip, int ldK,
    int32_t beta, int32_t* C_diag_origin, int ldc, int diag_block, cudaStream_t stream)
{
    const int kDiagSub = std::max(64, round_up_i(diag_block, 16));
    for (int j = 0; j < rows; j += kDiagSub) {
        const int jb = std::min(kDiagSub, rows - j);
        const int8_t* const A_j = A_strip + static_cast<size_t>(j) * static_cast<size_t>(ldK);
        const size_t diag_off = row_major
            ? (static_cast<size_t>(j) * static_cast<size_t>(ldc) + j)
            : (j + static_cast<size_t>(j) * static_cast<size_t>(ldc));
        if (!gemm_s8s8s32_tn_dev_impl(jb, jb, K_pad16, A_j, ldK, A_j, ldK,
                                     beta, C_diag_origin + diag_off, ldc, stream)) {
            return false;
        }
        const int rem = rows - (j + jb);
        if (rem > 0) {
            const int8_t* const A_below = A_strip + static_cast<size_t>(j + jb) * static_cast<size_t>(ldK);
            const size_t sub_off = row_major
                ? (static_cast<size_t>(j + jb) * static_cast<size_t>(ldc) + j)
                : ((j + jb) + static_cast<size_t>(j) * static_cast<size_t>(ldc));
            if (!gemm_strip_tn(row_major, rem, jb, K_pad16, A_below, A_j, ldK,
                               beta, C_diag_origin + sub_off, ldc, stream)) {
                return false;
            }
        }
    }
    return true;
}

template <typename T>
bool copy_2d_sync_stream(T* dst, int ldd, const T* src, int lds, int rows, int cols,
                         cudaMemcpyKind kind, cudaStream_t s) noexcept {
    return cuda_ok(cudaMemcpy2DAsync(
        dst, static_cast<size_t>(ldd) * sizeof(T),
        src, static_cast<size_t>(lds) * sizeof(T),
        static_cast<size_t>(rows) * sizeof(T), static_cast<size_t>(cols), kind, s));
}

GpuMode env_gpu_mode_override() noexcept {
    const char* env = std::getenv("GCTA_GPU");
    if (!env || env[0] == '\0') return GpuMode::Auto;
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "OFF") == 0) return GpuMode::Off;
    if (std::strcmp(env, "1") == 0 || std::strcmp(env, "on") == 0 || std::strcmp(env, "ON") == 0) return GpuMode::ForceOn;
    return GpuMode::Auto;
}

}  // namespace

void init(const GpuInitOptions& opts) {
    shutdown();
    GpuContext& c = ctx();
    c.info = GpuDeviceInfo{};
    c.info.compiled_with_cuda = true;

    GpuMode mode = (opts.mode == GpuMode::Auto) ? env_gpu_mode_override() : opts.mode;
    if (mode == GpuMode::Off) return;

    auto fail_or_return = [&](const std::string& msg) {
        clear_cuda_sticky_error();
        shutdown();
        if (mode == GpuMode::ForceOn) throw std::runtime_error(msg);
    };

    if (!std::isfinite(opts.vram_limit_gb) || opts.vram_limit_gb < 0.0) {
        return fail_or_return("Invalid --gpu-vram-gb (must be finite and >= 0).");
    }

    int count = 0;
    const cudaError_t cnt_err = cudaGetDeviceCount(&count);
    if (cnt_err != cudaSuccess || count <= 0) {
        return fail_or_return("No CUDA-capable GPU detected (cudaGetDeviceCount: " +
                              cuda_err_str(cnt_err) + ", count=" + std::to_string(count) + ").");
    }
    if (opts.device_id < 0 || opts.device_id >= count) {
        return fail_or_return("Invalid --gpu-device " + std::to_string(opts.device_id) +
                              " (visible devices: " + std::to_string(count) + ").");
    }

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, opts.device_id) != cudaSuccess) {
        return fail_or_return("cudaGetDeviceProperties failed for device " + std::to_string(opts.device_id));
    }
    const int sm = prop.major * 10 + prop.minor;
    if (sm < 70) {
        return fail_or_return(std::string("GPU '") + prop.name + "' has compute capability " +
                              std::to_string(prop.major) + "." + std::to_string(prop.minor) +
                              " (< 7.0 Volta/Turing Tensor Core minimum).");
    }
    if (cudaSetDevice(opts.device_id) != cudaSuccess) {
        return fail_or_return("cudaSetDevice failed for device " + std::to_string(opts.device_id));
    }
    if (cublasLtCreate(&c.lt_handle) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulPreferenceCreate(&c.pref) != CUBLAS_STATUS_SUCCESS ||
        cudaStreamCreateWithFlags(&c.default_stream, cudaStreamNonBlocking) != cudaSuccess) {
        return fail_or_return("CUDA / cuBLASLt initialization failed.");
    }

    if (cuda_ok(cudaMalloc(&c.workspace_dev, kWorkspaceBytes))) {
        c.workspace_bytes = kWorkspaceBytes;
        cublasLtMatmulPreferenceSetAttribute(
            c.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &c.workspace_bytes, sizeof(c.workspace_bytes));
        if (!cuda_ok(cudaEventCreateWithFlags(&c.workspace_done_ev, cudaEventDisableTiming))) {
            c.workspace_done_ev = nullptr;
        }
        c.workspace_event_recorded = false;
    } else {
        c.workspace_dev = nullptr;
        c.workspace_bytes = 0;
        c.workspace_done_ev = nullptr;
        c.workspace_event_recorded = false;
    }

    size_t free_b = prop.totalGlobalMem, total_b = prop.totalGlobalMem;
    if (!cuda_ok(cudaMemGetInfo(&free_b, &total_b))) {
        free_b = total_b = prop.totalGlobalMem;
    }
    size_t usable_b = 0;
    if (opts.vram_limit_gb > 0.0) {
        const double req_bytes_d = opts.vram_limit_gb * static_cast<double>(1ULL << 30);
        const double free_bytes_d = static_cast<double>(free_b);
        usable_b = (req_bytes_d >= free_bytes_d) ? free_b : static_cast<size_t>(req_bytes_d);
    } else {
        const size_t reserve_b = std::max<size_t>(512ULL << 20, free_b / 12ULL);
        usable_b = (free_b > reserve_b) ? (free_b - reserve_b) : (free_b / 2ULL);
    }

    c.info.active = true;
    c.info.int8_imma = (sm >= 75);
    c.info.fp16_hmma = (sm >= 70);
    int perf_ratio = 0;
    const bool has_ratio = cuda_ok(cudaDeviceGetAttribute(
        &perf_ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, opts.device_id));
    c.info.fast_fp64 = has_ratio && (perf_ratio > 0 && perf_ratio <= 8);
    c.info.device_id = opts.device_id;
    c.info.sm_major = prop.major;
    c.info.sm_minor = prop.minor;
    c.info.multi_processor_count = prop.multiProcessorCount;
    c.info.total_vram_bytes = total_b;
    c.info.free_vram_bytes = free_b;
    c.info.usable_vram_bytes = usable_b;
    c.info.name = prop.name;

    detail::g_gpu_active = true;
    set_gpu_io_offload_active(true);
    detail::g_gpu_int8_imma = c.info.int8_imma;
    detail::g_gpu_fp16_hmma = c.info.fp16_hmma;
    detail::g_gpu_fast_fp64 = c.info.fast_fp64;
    detail::g_usable_vram_bytes = usable_b;
}

void shutdown() noexcept {
    GpuContext& c = ctx();
    detail::g_gpu_active = false;
    set_gpu_io_offload_active(false);
    detail::g_gpu_int8_imma = false;
    detail::g_gpu_fp16_hmma = false;
    detail::g_gpu_fast_fp64 = false;
    detail::g_usable_vram_bytes = 0;

    if (c.default_stream) cudaStreamSynchronize(c.default_stream);
    {
        std::lock_guard<std::mutex> lk(c.dense_mu);
        if (c.solver_handle) { cusolverDnDestroy(c.solver_handle); c.solver_handle = nullptr; }
        if (c.blas_handle)   { cublasDestroy(c.blas_handle); c.blas_handle = nullptr; }
    }
    {
        std::lock_guard<std::mutex> lk(c.edge_mu);
        for (auto& e : c.edge_dev) e.reset();
    }
    {
        std::lock_guard<std::mutex> lk(c.algo_mu);
        c.algo_cache.clear();
    }
    {
        std::lock_guard<std::mutex> lk(c.workspace_mu);
        if (c.workspace_done_ev) {
            cudaEventSynchronize(c.workspace_done_ev);
            cudaEventDestroy(c.workspace_done_ev);
            c.workspace_done_ev = nullptr;
        }
        c.workspace_event_recorded = false;
        if (c.workspace_dev) { cudaFree(c.workspace_dev); c.workspace_dev = nullptr; c.workspace_bytes = 0; }
    }
    if (c.default_stream) { cudaStreamDestroy(c.default_stream); c.default_stream = nullptr; }
    if (c.pref)           { cublasLtMatmulPreferenceDestroy(c.pref); c.pref = nullptr; }
    if (c.lt_handle)      { cublasLtDestroy(c.lt_handle); c.lt_handle = nullptr; }
    c.info = GpuDeviceInfo{};
    c.info.compiled_with_cuda = true;
    clear_cuda_sticky_error();
}

const GpuDeviceInfo& device_info() noexcept { return ctx().info; }

std::string device_summary_string() {
    const GpuDeviceInfo& i = ctx().info;
    if (!i.active) return "inactive (CPU BLAS fallback)";
    return std::format(
        "GPU {}: {} (SM {}.{}, {} SMs, {:.2f}/{:.2f} GiB VRAM usable, INT8={}, FP16={}, FP64={})",
        i.device_id, i.name, i.sm_major, i.sm_minor, i.multi_processor_count,
        static_cast<double>(i.usable_vram_bytes) / static_cast<double>(1ULL << 30),
        static_cast<double>(i.total_vram_bytes) / static_cast<double>(1ULL << 30),
        i.int8_imma ? "on" : "off", i.fp16_hmma ? "on" : "off", i.fast_fp64 ? "fast" : "1:64");
}

bool gemm_s8s8s32_tn_dev(
    int M, int N, int K, const int8_t* A_kn_dev, int lda,
    const int8_t* B_kn_dev, int ldb, int32_t beta, int32_t* C_col_dev, int ldc, void* cuda_stream)
{
    return has_int8_imma() &&
           gemm_s8s8s32_tn_dev_impl(M, N, K, A_kn_dev, lda, B_kn_dev, ldb, beta, C_col_dev, ldc,
                                   static_cast<cudaStream_t>(cuda_stream));
}

bool gemm_u8s8s32_kmajor_nt_host(
    int rows, int cols, int K, const int8_t* A_kmajor, int ldK,
    const int8_t* B_kmajor, int32_t* C_col, int ldc, int32_t beta)
{
    if (!has_int8_imma() || rows <= 0 || cols <= 0 || K <= 0 ||
        !A_kmajor || !B_kmajor || !C_col || ldc < rows) {
        return false;
    }
    const int K_pad16 = round_up_i(K, 16);
    if (K_pad16 > ldK) return false;

    const int ldc_dev = round_up_i(rows, 16);
    DeviceBuffer<int8_t> A_dev, B_dev;
    DeviceBuffer<int32_t> C_dev;
    const size_t a_n = static_cast<size_t>(rows) * K_pad16;
    const size_t b_n = static_cast<size_t>(cols) * K_pad16;
    if (!A_dev.try_allocate(a_n) || !B_dev.try_allocate(b_n) ||
        !C_dev.try_allocate(static_cast<size_t>(ldc_dev) * cols)) {
        return false;
    }
    cudaStream_t s = ctx().default_stream;
    auto sync_fail = [&]() noexcept {
        if (s) { cudaStreamSynchronize(s); clear_cuda_sticky_error(); }
        return false;
    };
    if (K == K_pad16 && ldK == K_pad16) {
        if (!cuda_ok(cudaMemcpyAsync(A_dev.data(), A_kmajor, a_n, cudaMemcpyHostToDevice, s)) ||
            !cuda_ok(cudaMemcpyAsync(B_dev.data(), B_kmajor, b_n, cudaMemcpyHostToDevice, s))) {
            return sync_fail();
        }
    } else {
        if ((K_pad16 > K && (!cuda_ok(cudaMemsetAsync(A_dev.data(), 0, a_n, s)) ||
                             !cuda_ok(cudaMemsetAsync(B_dev.data(), 0, b_n, s)))) ||
            !copy_2d_sync_stream(A_dev.data(), K_pad16, A_kmajor, ldK, K, rows, cudaMemcpyHostToDevice, s) ||
            !copy_2d_sync_stream(B_dev.data(), K_pad16, B_kmajor, ldK, K, cols, cudaMemcpyHostToDevice, s)) {
            return sync_fail();
        }
    }
    if (beta != 0 && !copy_2d_sync_stream(C_dev.data(), ldc_dev, C_col, ldc, rows, cols, cudaMemcpyHostToDevice, s)) {
        return sync_fail();
    }
    if (!gemm_s8s8s32_tn_dev_impl(rows, cols, K_pad16, A_dev.data(), K_pad16, B_dev.data(), K_pad16, beta, C_dev.data(), ldc_dev, s) ||
        !copy_2d_sync_stream(C_col, ldc, C_dev.data(), ldc_dev, rows, cols, cudaMemcpyDeviceToHost, s)) {
        return sync_fail();
    }
    return cuda_ok(cudaStreamSynchronize(s));
}

bool gemm_u8s8s32_kmajor_nt_rowmajor_host(
    int rows, int cols, int K, const int8_t* A_kmajor, int ldK,
    const int8_t* B_kmajor, int32_t* C_row, int ldc, int32_t beta)
{
    // Row-major C(rows x cols) == Col-major C(cols x rows) = B_kn^T * A_kn
    return gemm_u8s8s32_kmajor_nt_host(cols, rows, K, B_kmajor, ldK, A_kmajor, C_row, ldc, beta);
}

bool gemm_s8s8s32_colmajor_nn_host(
    int rows, int cols, int K, const int8_t* A_col, int lda,
    const int8_t* B_col, int ldb, int32_t* C_col, int ldc, int32_t beta)
{
    if (!has_int8_imma() || rows <= 0 || cols <= 0 || K <= 0 ||
        !A_col || !B_col || !C_col || lda < rows || ldb < K || ldc < rows) {
        return false;
    }
    const int K_pad16 = round_up_i(K, 16);
    const int R_pad4  = round_up_i(rows, 4);
    const int ldc_dev = round_up_i(rows, 16);

    AlignedRawBuffer<int8_t, 64> A_kn(static_cast<size_t>(K_pad16) * R_pad4);
    std::memset(A_kn.data(), 0, A_kn.size());
    #pragma omp parallel for schedule(static) if (static_cast<size_t>(rows) * K >= 65536)
    for (int r = 0; r < rows; ++r) {
        int8_t* dst = A_kn.data() + static_cast<size_t>(r) * K_pad16;
        for (int k = 0; k < K; ++k) dst[k] = A_col[r + static_cast<size_t>(k) * lda];
    }

    DeviceBuffer<int8_t> A_dev, B_dev;
    DeviceBuffer<int32_t> C_dev;
    if (!A_dev.try_allocate(A_kn.size()) || !B_dev.try_allocate(static_cast<size_t>(K_pad16) * cols) ||
        !C_dev.try_allocate(static_cast<size_t>(ldc_dev) * cols)) {
        return false;
    }
    cudaStream_t s = ctx().default_stream;
    auto sync_fail = [&]() noexcept {
        if (s) { cudaStreamSynchronize(s); clear_cuda_sticky_error(); }
        return false;
    };
    if (!cuda_ok(cudaMemcpyAsync(A_dev.data(), A_kn.data(), A_kn.size(), cudaMemcpyHostToDevice, s))) return sync_fail();
    if (K_pad16 > K && !cuda_ok(cudaMemsetAsync(B_dev.data(), 0, B_dev.bytes(), s))) return sync_fail();
    if (!copy_2d_sync_stream(B_dev.data(), K_pad16, B_col, ldb, K, cols, cudaMemcpyHostToDevice, s)) return sync_fail();
    if (beta != 0 && !copy_2d_sync_stream(C_dev.data(), ldc_dev, C_col, ldc, rows, cols, cudaMemcpyHostToDevice, s)) return sync_fail();

    if (!gemm_s8s8s32_tn_dev_impl(rows, cols, K_pad16, A_dev.data(), K_pad16, B_dev.data(), K_pad16, beta, C_dev.data(), ldc_dev, s) ||
        !copy_2d_sync_stream(C_col, ldc, C_dev.data(), ldc_dev, rows, cols, cudaMemcpyDeviceToHost, s)) {
        return sync_fail();
    }
    return cuda_ok(cudaStreamSynchronize(s));
}

bool gemm_fp16_colmajor_host(
    char transA, char transB, int m, int n, int k,
    float alpha, const uint16_t* A_fp16, int lda, const uint16_t* B_fp16, int ldb,
    float beta, float* C_f32, int ldc)
{
    if (!has_fp16_hmma() || m <= 0 || n <= 0 || k <= 0 || !A_fp16 || !B_fp16 || !C_f32) return false;
    const bool tA = (transA == 'T' || transA == 't'), tB = (transB == 'T' || transB == 't');
    const int a_r = tA ? k : m, a_c = tA ? m : k, b_r = tB ? n : k, b_c = tB ? k : n;
    if (lda < a_r || ldb < b_r || ldc < m) return false;

    DeviceBuffer<uint16_t> A_dev, B_dev;
    DeviceBuffer<float> C_dev;
    if (!A_dev.try_allocate(static_cast<size_t>(a_r) * a_c) ||
        !B_dev.try_allocate(static_cast<size_t>(b_r) * b_c) ||
        !C_dev.try_allocate(static_cast<size_t>(m) * n)) {
        return false;
    }
    cudaStream_t s = ctx().default_stream;
    auto sync_fail = [&]() noexcept {
        if (s) { cudaStreamSynchronize(s); clear_cuda_sticky_error(); }
        return false;
    };
    if (!copy_2d_sync_stream(A_dev.data(), a_r, A_fp16, lda, a_r, a_c, cudaMemcpyHostToDevice, s) ||
        !copy_2d_sync_stream(B_dev.data(), b_r, B_fp16, ldb, b_r, b_c, cudaMemcpyHostToDevice, s)) {
        return sync_fail();
    }
    if (beta != 0.0f && !copy_2d_sync_stream(C_dev.data(), m, C_f32, ldc, m, n, cudaMemcpyHostToDevice, s)) return sync_fail();

    if (!gemm_fp16_colmajor_dev_impl(transA, transB, m, n, k, alpha, A_dev.data(), a_r, B_dev.data(), b_r, beta, C_dev.data(), m, s) ||
        !copy_2d_sync_stream(C_f32, ldc, C_dev.data(), m, m, n, cudaMemcpyDeviceToHost, s)) {
        return sync_fail();
    }
    return cuda_ok(cudaStreamSynchronize(s));
}

ScopedHostPin::ScopedHostPin(void* ptr, size_t bytes) noexcept {
    if (!is_active() || ptr == nullptr || bytes == 0) return;
    if (cuda_ok(cudaHostRegister(ptr, bytes, cudaHostRegisterDefault))) {
        ptr_ = ptr;
        pinned_ = true;
    }
}

ScopedHostPin::~ScopedHostPin() noexcept {
    if (pinned_ && ptr_ != nullptr) {
        (void)cudaHostUnregister(ptr_);
        clear_cuda_sticky_error();
        ptr_ = nullptr;
        pinned_ = false;
    }
}

// ===========================================================================
// Stage 1: GrmInt8GpuSession
// ===========================================================================
struct GrmInt8GpuSession::Impl {
    DeviceBuffer<int32_t> c_dev, i32_tile_dev;
    DeviceBuffer<int8_t>  kmajor_dev[2];
    StreamEventPair       sync;  // stream_a=compute, stream_b=xfer, ev_a=kmajor_ready, ev_b=kmajor_consumed
    int cur_slot = 0;
    bool resident_c = false;
    bool h2d_inflight[2]{false, false};
    std::string last_err;

    void release_all() noexcept {
        if (sync.stream_a) cudaStreamSynchronize(sync.stream_a);
        if (sync.stream_b) cudaStreamSynchronize(sync.stream_b);
        c_dev.reset();
        kmajor_dev[0].reset();
        kmajor_dev[1].reset();
        i32_tile_dev.reset();
        sync.destroy();
        resident_c = false;
        h2d_inflight[0] = h2d_inflight[1] = false;
        cur_slot = 0;
        last_err.clear();
        clear_cuda_sticky_error();
    }

    ~Impl() { release_all(); }
};

GrmInt8GpuSession::GrmInt8GpuSession() : impl_(std::make_unique<Impl>()) {}
GrmInt8GpuSession::~GrmInt8GpuSession() = default;
GrmInt8GpuSession::GrmInt8GpuSession(GrmInt8GpuSession&&) noexcept = default;
GrmInt8GpuSession& GrmInt8GpuSession::operator=(GrmInt8GpuSession&&) noexcept = default;

void GrmInt8GpuSession::release() noexcept {
    if (impl_) impl_->release_all();
}

bool GrmInt8GpuSession::begin_tile(size_t c_i32_elems, int decode_rows, int max_ldK) {
    if (!impl_) return false;
    impl_->last_err.clear();
    if (!has_int8_imma() || c_i32_elems == 0 || decode_rows <= 0 || max_ldK <= 0 || !impl_->sync.ensure()) {
        impl_->resident_c = false;
        return false;
    }
    if (impl_->sync.stream_a) cudaStreamSynchronize(impl_->sync.stream_a);
    if (impl_->sync.stream_b) cudaStreamSynchronize(impl_->sync.stream_b);
    impl_->i32_tile_dev.reset();
    if (impl_->c_dev.size() > c_i32_elems &&
        (impl_->c_dev.size() - c_i32_elems) > (c_i32_elems / 4ULL)) {
        impl_->c_dev.reset();
    }
    const int km_rows = round_up_i(decode_rows, 16);
    const size_t km_elems = static_cast<size_t>(km_rows) * max_ldK;
    const size_t need_bytes = c_i32_elems * sizeof(int32_t) + 2ULL * km_elems;
    if (need_bytes > usable_vram_bytes() ||
        !impl_->c_dev.try_allocate(c_i32_elems) ||
        !impl_->kmajor_dev[0].try_allocate(km_elems) ||
        !impl_->kmajor_dev[1].try_allocate(km_elems)) {
        impl_->c_dev.reset();
        impl_->kmajor_dev[0].reset();
        impl_->kmajor_dev[1].reset();
        impl_->resident_c = false;
        return false;
    }
    if (km_rows > decode_rows) {
        const size_t tail_off = static_cast<size_t>(decode_rows) * max_ldK;
        const size_t tail_bytes = (km_elems - tail_off) * sizeof(int8_t);
        if (!cuda_ok(cudaMemsetAsync(impl_->kmajor_dev[0].data() + tail_off, 0, tail_bytes, impl_->sync.stream_b)) ||
            !cuda_ok(cudaMemsetAsync(impl_->kmajor_dev[1].data() + tail_off, 0, tail_bytes, impl_->sync.stream_b)) ||
            !cuda_ok(cudaStreamSynchronize(impl_->sync.stream_b))) {
            impl_->c_dev.reset();
            impl_->kmajor_dev[0].reset();
            impl_->kmajor_dev[1].reset();
            impl_->resident_c = false;
            return false;
        }
    }
    impl_->resident_c = true;
    impl_->h2d_inflight[0] = impl_->h2d_inflight[1] = false;
    impl_->cur_slot = 0;
    return true;
}

bool GrmInt8GpuSession::ensure_block_mode(size_t max_tile_elems, size_t max_kmajor_elems, size_t max_strip_elems) {
    (void)max_strip_elems;
    if (!impl_ || !has_int8_imma() || max_tile_elems == 0 || max_kmajor_elems == 0 || !impl_->sync.ensure()) {
        if (impl_) impl_->resident_c = false;
        return false;
    }
    if (impl_->sync.stream_a) cudaStreamSynchronize(impl_->sync.stream_a);
    if (impl_->sync.stream_b) cudaStreamSynchronize(impl_->sync.stream_b);
    impl_->c_dev.reset();
    impl_->kmajor_dev[1].reset();
    impl_->resident_c = false;
    impl_->h2d_inflight[0] = impl_->h2d_inflight[1] = false;
    impl_->cur_slot = 0;
    const size_t need_bytes = max_kmajor_elems + max_tile_elems * sizeof(int32_t);
    if (need_bytes > usable_vram_bytes() ||
        !impl_->kmajor_dev[0].try_allocate(max_kmajor_elems) ||
        !impl_->i32_tile_dev.try_allocate(max_tile_elems)) {
        impl_->kmajor_dev[0].reset();
        impl_->i32_tile_dev.reset();
        return false;
    }
    return true;
}

bool GrmInt8GpuSession::has_resident_c() const noexcept { return impl_ && impl_->resident_c; }

std::string GrmInt8GpuSession::last_error() const {
    return impl_ ? impl_->last_err : std::string{};
}

bool GrmInt8GpuSession::wait_next_host_slot() noexcept {
    if (!has_resident_c()) return true;
    const int slot = impl_->cur_slot;
    if (!impl_->h2d_inflight[slot]) return true;
    const bool ok = cuda_ok(cudaEventSynchronize(impl_->sync.ev_a[slot]));
    impl_->h2d_inflight[slot] = false;
    return ok;
}

bool GrmInt8GpuSession::accumulate_block_i32(
    int K, int decode_rows, int ldK, const int8_t* kmajor_base,
    int tile_rs, int tile_rows, int strip_rows, bool is_rowmajor,
    bool fused_diag, int diag_block, int32_t beta,
    const std::vector<size_t>& strip_elem_offsets, const std::vector<int>& strip_lds,
    bool async_host_return)
{
    if (impl_) impl_->last_err.clear();
    auto set_err = [&](const char* stage, int s_idx, int r, int c, int kp16, int ld) noexcept {
        if (!impl_) return false;
        const cudaError_t cerr = cudaGetLastError();
        size_t free_b = 0, total_b = 0;
        (void)cudaMemGetInfo(&free_b, &total_b);
        clear_cuda_sticky_error();
        impl_->last_err = std::format(
            "{} (strip={}, rows={}, cols={}, K_pad16={}, s_ld={}, free_vram_mib={}, cuda={})",
            stage, s_idx, r, c, kp16, ld, free_b >> 20, cuda_err_str(cerr));
        return false;
    };

    if (!has_resident_c() || K <= 0 || decode_rows <= 0 || tile_rows <= 0 ||
        strip_rows <= 0 || tile_rs < 0 || !kmajor_base ||
        strip_elem_offsets.size() != strip_lds.size() ||
        static_cast<size_t>(tile_rs + tile_rows) > static_cast<size_t>(decode_rows)) {
        return set_err("invalid arguments", -1, tile_rows, decode_rows, K, ldK);
    }
    const int K_pad16 = round_up_i(K, 16);
    if (K_pad16 > ldK) {
        return set_err("K_pad16 exceeds ldK", -1, tile_rows, decode_rows, K_pad16, ldK);
    }

    const int slot = impl_->cur_slot;
    auto& sy = impl_->sync;
    if (impl_->h2d_inflight[slot]) {
        if (!cuda_ok(cudaEventSynchronize(sy.ev_a[slot]))) {
            return set_err("wait inflight H2D slot", -1, tile_rows, decode_rows, K_pad16, ldK);
        }
        impl_->h2d_inflight[slot] = false;
    }
    impl_->cur_slot ^= 1;
    const size_t km_bytes = static_cast<size_t>(decode_rows) * ldK;
    if (impl_->kmajor_dev[slot].size() < km_bytes) {
        return set_err("kmajor_dev buffer too small", -1, tile_rows, decode_rows, K_pad16, ldK);
    }

    if (!cuda_ok(cudaStreamWaitEvent(sy.stream_b, sy.ev_b[slot], 0)) ||
        !cuda_ok(cudaMemcpyAsync(impl_->kmajor_dev[slot].data(), kmajor_base, km_bytes, cudaMemcpyHostToDevice, sy.stream_b)) ||
        !cuda_ok(cudaEventRecord(sy.ev_a[slot], sy.stream_b)) ||
        !cuda_ok(cudaStreamWaitEvent(sy.stream_a, sy.ev_a[slot], 0))) {
        return set_err("H2D async copy/event sync", -1, tile_rows, decode_rows, K_pad16, ldK);
    }

    const int8_t* const km_dev = impl_->kmajor_dev[slot].data();
    int32_t* const c_base_dev = impl_->c_dev.data();
    const int num_strips = static_cast<int>(strip_elem_offsets.size());

    for (int s = 0; s < num_strips; ++s) {
        const int r0 = s * strip_rows;
        const int rows = std::min(strip_rows, tile_rows - r0);
        const int global_r0 = tile_rs + r0;
        const int8_t* const A_strip = km_dev + static_cast<size_t>(global_r0) * ldK;
        int32_t* const strip_dev = c_base_dev + strip_elem_offsets[static_cast<size_t>(s)];
        const int s_ld = strip_lds[static_cast<size_t>(s)];

        if (fused_diag) {
            const int cols = global_r0 + rows;
            const int rows_p16 = round_up_i(rows, 16);
            const int cols_p16 = round_up_i(cols, 16);
            const size_t next_strip_off = (s + 1 < num_strips)
                ? strip_elem_offsets[static_cast<size_t>(s + 1)]
                : impl_->c_dev.size();
            const size_t avail_strip_elems = (next_strip_off > strip_elem_offsets[static_cast<size_t>(s)])
                ? (next_strip_off - strip_elem_offsets[static_cast<size_t>(s)])
                : 0ULL;
            const size_t need_km_elems =
                static_cast<size_t>(std::max(global_r0 + rows_p16, cols_p16)) * static_cast<size_t>(ldK);
            const bool fits_c_pad16 = is_rowmajor
                ? (cols_p16 <= s_ld && static_cast<size_t>(rows_p16) * static_cast<size_t>(s_ld) <= avail_strip_elems)
                : (rows_p16 <= s_ld && static_cast<size_t>(cols_p16) * static_cast<size_t>(s_ld) <= avail_strip_elems);
            const bool use_inplace_pad16 =
                fits_c_pad16 && need_km_elems <= impl_->kmajor_dev[slot].size();
            const int gemm_rows = use_inplace_pad16 ? rows_p16 : rows;
            const int gemm_cols = use_inplace_pad16 ? cols_p16 : cols;
            if (!gemm_strip_tn(is_rowmajor, gemm_rows, gemm_cols, K_pad16,
                               A_strip, km_dev, ldK, beta, strip_dev, s_ld, sy.stream_a)) {
                return set_err("fused gemm_strip_tn", s, gemm_rows, gemm_cols, K_pad16, s_ld);
            }
        } else {
            if (global_r0 > 0 &&
                !gemm_strip_tn(is_rowmajor, rows, global_r0, K_pad16,
                               A_strip, km_dev, ldK, beta, strip_dev, s_ld, sy.stream_a)) {
                return set_err("offdiag gemm_strip_tn", s, rows, global_r0, K_pad16, s_ld);
            }
            const size_t diag_origin = is_rowmajor
                ? static_cast<size_t>(global_r0)
                : static_cast<size_t>(global_r0) * s_ld;
            if (!syrk_lower_tn(is_rowmajor, rows, K_pad16, A_strip, ldK, beta,
                               strip_dev + diag_origin, s_ld, diag_block, sy.stream_a)) {
                return set_err("diag syrk_lower_tn", s, rows, rows, K_pad16, s_ld);
            }
        }
    }
    if (!cuda_ok(cudaEventRecord(sy.ev_b[slot], sy.stream_a))) {
        return set_err("record ev_b", num_strips - 1, tile_rows, decode_rows, K_pad16, ldK);
    }
    if (async_host_return) {
        impl_->h2d_inflight[slot] = true;
        return true;
    }
    if (!cuda_ok(cudaEventSynchronize(sy.ev_a[slot]))) {
        return set_err("sync ev_a", num_strips - 1, tile_rows, decode_rows, K_pad16, ldK);
    }
    return true;
}

bool GrmInt8GpuSession::upload_block_kmajor(int K, int decode_rows, int ldK, const int8_t* kmajor_base) {
    if (!impl_ || !has_int8_imma() || K <= 0 || decode_rows <= 0 || ldK <= 0 ||
        !kmajor_base || round_up_i(K, 16) > ldK || !impl_->sync.ensure()) {
        return false;
    }
    const size_t km_bytes = static_cast<size_t>(decode_rows) * ldK;
    return impl_->kmajor_dev[0].size() >= km_bytes &&
           cuda_ok(cudaMemcpyAsync(impl_->kmajor_dev[0].data(), kmajor_base, km_bytes,
                                   cudaMemcpyHostToDevice, impl_->sync.stream_a));
}

bool GrmInt8GpuSession::compute_f64_strip_gemm(
    int global_r0, int c0, int rows, int cols, int K, int ldK,
    int32_t* host_c, int ldc, bool row_major)
{
    if (!impl_ || !has_int8_imma() || global_r0 < 0 || c0 < 0 ||
        rows <= 0 || cols <= 0 || K <= 0 || !host_c) {
        return false;
    }
    const int K_pad16 = round_up_i(K, 16);
    const int m_lt = row_major ? cols : rows, n_lt = row_major ? rows : cols;
    if (K_pad16 > ldK || ldc < m_lt) return false;
    const size_t max_row_need = static_cast<size_t>(std::max(global_r0 + rows, c0 + cols)) * ldK;
    if (impl_->kmajor_dev[0].size() < max_row_need) return false;

    const int ldc_dev = round_up_i(m_lt, 16);
    if (!impl_->i32_tile_dev.try_allocate(static_cast<size_t>(ldc_dev) * n_lt)) return false;

    const int8_t* const A_dev = impl_->kmajor_dev[0].data() + static_cast<size_t>(global_r0) * ldK;
    const int8_t* const B_dev = impl_->kmajor_dev[0].data() + static_cast<size_t>(c0) * ldK;
    cudaStream_t s = impl_->sync.stream_a;
    if (!gemm_strip_tn(row_major, rows, cols, K_pad16, A_dev, B_dev, ldK, 0, impl_->i32_tile_dev.data(), ldc_dev, s) ||
        !copy_2d_sync_stream(host_c, ldc, impl_->i32_tile_dev.data(), ldc_dev, m_lt, n_lt, cudaMemcpyDeviceToHost, s)) {
        if (s) { cudaStreamSynchronize(s); clear_cuda_sticky_error(); }
        return false;
    }
    return cuda_ok(cudaStreamSynchronize(s));
}

bool GrmInt8GpuSession::compute_f64_diag_syrk_lower(
    int global_r0, int rows, int K, int ldK,
    int32_t* host_c, int ldc, int diag_block, bool row_major)
{
    if (!impl_ || !has_int8_imma() || global_r0 < 0 || rows <= 0 || K <= 0 || !host_c || ldc < rows) {
        return false;
    }
    const int K_pad16 = round_up_i(K, 16);
    if (K_pad16 > ldK || impl_->kmajor_dev[0].size() < static_cast<size_t>(global_r0 + rows) * ldK) {
        return false;
    }
    const int ldc_dev = round_up_i(rows, 16);
    if (!impl_->i32_tile_dev.try_allocate(static_cast<size_t>(ldc_dev) * rows)) return false;

    const int8_t* const A_strip = impl_->kmajor_dev[0].data() + static_cast<size_t>(global_r0) * ldK;
    cudaStream_t s = impl_->sync.stream_a;
    if (!syrk_lower_tn(row_major, rows, K_pad16, A_strip, ldK, 0, impl_->i32_tile_dev.data(), ldc_dev, diag_block, s) ||
        !copy_2d_sync_stream(host_c, ldc, impl_->i32_tile_dev.data(), ldc_dev, rows, rows, cudaMemcpyDeviceToHost, s)) {
        if (s) { cudaStreamSynchronize(s); clear_cuda_sticky_error(); }
        return false;
    }
    return cuda_ok(cudaStreamSynchronize(s));
}

bool GrmInt8GpuSession::download_c_i32(int32_t* host_slab, size_t elems) {
    if (!has_resident_c() || elems == 0 || !host_slab || elems > impl_->c_dev.size()) return false;
    impl_->h2d_inflight[0] = impl_->h2d_inflight[1] = false;
    return cuda_ok(cudaStreamSynchronize(impl_->sync.stream_a)) &&
           cuda_ok(cudaMemcpy(host_slab, impl_->c_dev.data(), elems * sizeof(int32_t), cudaMemcpyDeviceToHost));
}

// ===========================================================================
// Stages 2 & 3: SymmTileExecutor
// ===========================================================================
struct SymmTileExecutor::Impl {
    ElemMode mode = ElemMode::Fp16;
    size_t elem_b = 2;
    int n = 0, ld_xy = 0, cols = 0, panel_cols = 0, cur_panel_cols = 0;
    size_t max_tile_elems = 0;

    DeviceBuffer<uint8_t>      x_dev, t_dev[2];
    DeviceBuffer<float>        y_dev;
    HostStagingBuffer<uint16_t> x_fp16_host;
    HostStagingBuffer<uint8_t>  t_host[2];
    StreamEventPair sync;  // stream_a=xfer, stream_b=compute, ev_a=h2d_done, ev_b=gemm_done
    bool slot_inflight[2]{false, false};
    bool initialized = false;

    void release_all() noexcept {
        if (sync.stream_b) cudaStreamSynchronize(sync.stream_b);
        if (sync.stream_a) cudaStreamSynchronize(sync.stream_a);
        sync.destroy();
        x_dev.reset();
        y_dev.reset();
        for (int i = 0; i < 2; ++i) {
            t_dev[i].reset();
            t_host[i].reset();
            slot_inflight[i] = false;
        }
        x_fp16_host.reset();
        initialized = false;
        panel_cols = cur_panel_cols = 0;
    }

    ~Impl() { release_all(); }

    bool stage_tile_slot(int s, size_t elems) noexcept {
        const size_t bytes = elems * elem_b;
        return cuda_ok(cudaStreamWaitEvent(sync.stream_a, sync.ev_b[s], 0)) &&
               cuda_ok(cudaMemcpyAsync(t_dev[s].data(), t_host[s].data(), bytes, cudaMemcpyHostToDevice, sync.stream_a)) &&
               cuda_ok(cudaEventRecord(sync.ev_a[s], sync.stream_a)) &&
               cuda_ok(cudaStreamWaitEvent(sync.stream_b, sync.ev_a[s], 0)) &&
               ((slot_inflight[s] = true), true);
    }

    bool gemm_symm(char transA, int m, int n_c, int k, const void* T_dev, int ldT,
                   const void* X_sub, float* Y_sub) noexcept {
        return (mode == ElemMode::Fp16)
            ? gemm_fp16_colmajor_dev_impl(transA, 'N', m, n_c, k, 1.0f,
                  static_cast<const uint16_t*>(T_dev), ldT,
                  static_cast<const uint16_t*>(X_sub), ld_xy, 1.0f, Y_sub, ld_xy, sync.stream_b)
            : gemm_fp32_colmajor_dev_impl(transA, 'N', m, n_c, k, 1.0f,
                  static_cast<const float*>(T_dev), ldT,
                  static_cast<const float*>(X_sub), ld_xy, 1.0f, Y_sub, ld_xy, sync.stream_b);
    }
};

SymmTileExecutor::SymmTileExecutor() : impl_(std::make_unique<Impl>()) {}
SymmTileExecutor::~SymmTileExecutor() { release(); }
SymmTileExecutor::SymmTileExecutor(SymmTileExecutor&&) noexcept = default;
SymmTileExecutor& SymmTileExecutor::operator=(SymmTileExecutor&&) noexcept = default;

int SymmTileExecutor::init(ElemMode mode, int n, int cols, size_t max_tile_elems) {
    release();
    if (!impl_ || !has_fp16_hmma() || n <= 0 || cols <= 0 || max_tile_elems == 0) return 0;

    impl_->mode = mode;
    impl_->elem_b = (mode == ElemMode::Fp16) ? sizeof(uint16_t) : sizeof(float);
    impl_->n = n;
    impl_->ld_xy = round_up_i(n, 16);
    impl_->cols = cols;
    impl_->max_tile_elems = max_tile_elems;

    const size_t tile_bytes = max_tile_elems * impl_->elem_b;
    const size_t usable = current_avail_vram_bytes();
    const size_t xy_per_col_bytes = static_cast<size_t>(impl_->ld_xy) * (impl_->elem_b + sizeof(float));
    const size_t min_cols = std::min<size_t>(64ULL, static_cast<size_t>(cols));
    if (2ULL * tile_bytes + xy_per_col_bytes * min_cols > usable || !impl_->sync.ensure()) return 0;

    const size_t avail_for_xy = usable - 2ULL * tile_bytes;
    int max_p_cols = static_cast<int>(std::min<size_t>(cols, std::max<size_t>(1, avail_for_xy / xy_per_col_bytes)));
    if (max_p_cols < cols) max_p_cols = std::min(cols, std::max(64, (max_p_cols / 64) * 64));

    int n_panels = (max_p_cols > 0) ? ((cols + max_p_cols - 1) / max_p_cols) : 1;
    int p_cols = max_p_cols;
    if (n_panels > 1) {
        const int bal = round_up_i((cols + n_panels - 1) / n_panels, 64);
        p_cols = std::clamp(bal, 64, max_p_cols);
    }

    while (p_cols >= 64 || p_cols == cols) {
        const size_t xy_elems = static_cast<size_t>(impl_->ld_xy) * p_cols;
        if (impl_->y_dev.try_allocate(xy_elems) &&
            impl_->x_dev.try_allocate(xy_elems * impl_->elem_b) &&
            impl_->t_dev[0].try_allocate(tile_bytes) &&
            impl_->t_dev[1].try_allocate(tile_bytes)) {
            break;
        }
        impl_->y_dev.reset();
        impl_->x_dev.reset();
        impl_->t_dev[0].reset();
        impl_->t_dev[1].reset();
        if (p_cols <= 64) { release(); return 0; }
        ++n_panels;
        const int next_p = round_up_i((cols + n_panels - 1) / n_panels, 64);
        p_cols = (next_p < p_cols) ? std::max(64, next_p) : std::max(64, (p_cols - 64) & ~63);
    }
    if (!impl_->t_host[0].ensure(tile_bytes) || !impl_->t_host[1].ensure(tile_bytes)) {
        release();
        return 0;
    }
    impl_->panel_cols = p_cols;
    impl_->initialized = true;
    return p_cols;
}

int SymmTileExecutor::panel_cols() const noexcept { return impl_ ? impl_->panel_cols : 0; }

bool SymmTileExecutor::begin_panel(int c0, int cur_cols, const float* X_f32, int ldX, const uint16_t* X_fp16_pre) {
    if (!impl_ || !impl_->initialized || c0 < 0 || cur_cols <= 0 || cur_cols > impl_->panel_cols) return false;
    const bool use_pre_fp16 = (impl_->mode == ElemMode::Fp16 && X_fp16_pre != nullptr);
    if (!use_pre_fp16 && (!X_f32 || ldX < impl_->n)) return false;

    auto& sy = impl_->sync;
    if (sy.stream_a && !cuda_ok(cudaStreamSynchronize(sy.stream_a))) return false;
    impl_->cur_panel_cols = cur_cols;
    const int n = impl_->n, ld_xy = impl_->ld_xy;
    const size_t xy_elems = static_cast<size_t>(ld_xy) * cur_cols;

    if (!cuda_ok(cudaMemsetAsync(impl_->y_dev.data(), 0, xy_elems * sizeof(float), sy.stream_b))) return false;
    if (ld_xy > n && !cuda_ok(cudaMemsetAsync(impl_->x_dev.data(), 0, xy_elems * impl_->elem_b, sy.stream_a))) return false;

    if (impl_->mode == ElemMode::Fp16) {
        if (X_fp16_pre != nullptr) {
            if (!copy_2d_sync_stream(reinterpret_cast<uint16_t*>(impl_->x_dev.data()), ld_xy,
                                     X_fp16_pre + static_cast<size_t>(c0) * n, n, n, cur_cols,
                                     cudaMemcpyHostToDevice, sy.stream_a)) {
                return false;
            }
        } else {
            if (!impl_->x_fp16_host.ensure(xy_elems)) return false;
            uint16_t* const dst_base = impl_->x_fp16_host.data();
            const size_t tail = static_cast<size_t>(ld_xy - n);
            #pragma omp parallel for schedule(static) if (xy_elems >= 32768)
            for (int j = 0; j < cur_cols; ++j) {
                uint16_t* col_dst = dst_base + static_cast<size_t>(j) * ld_xy;
                gcta_f32_to_fp16_rne(X_f32 + static_cast<size_t>(c0 + j) * ldX, col_dst, n);
                if (tail > 0) std::memset(col_dst + n, 0, tail * sizeof(uint16_t));
            }
            if (!cuda_ok(cudaMemcpyAsync(impl_->x_dev.data(), dst_base, xy_elems * sizeof(uint16_t),
                                         cudaMemcpyHostToDevice, sy.stream_a))) {
                return false;
            }
        }
    } else {
        if (!copy_2d_sync_stream(reinterpret_cast<float*>(impl_->x_dev.data()), ld_xy,
                                 X_f32 + static_cast<size_t>(c0) * ldX, ldX, n, cur_cols,
                                 cudaMemcpyHostToDevice, sy.stream_a)) {
            return false;
        }
    }
    impl_->slot_inflight[0] = impl_->slot_inflight[1] = false;
    return cuda_ok(cudaEventRecord(sy.ev_a[0], sy.stream_a)) &&
           cuda_ok(cudaStreamWaitEvent(sy.stream_b, sy.ev_a[0], 0));
}

void* SymmTileExecutor::acquire_tile_host_slot(int slot) {
    if (!impl_ || !impl_->initialized) return nullptr;
    const int s = slot & 1;
    if (impl_->slot_inflight[s]) {
        if (!cuda_ok(cudaEventSynchronize(impl_->sync.ev_a[s]))) return nullptr;
        impl_->slot_inflight[s] = false;
    }
    return impl_->t_host[s].data();
}

bool SymmTileExecutor::submit_offdiag_tile(
    int slot, int t_rows, int t_cols, int ldT, int rs, int cs, bool t_is_transposed_for_rs)
{
    if (!impl_ || !impl_->initialized || t_rows <= 0 || t_cols <= 0) return false;
    const int s = slot & 1;
    const size_t elems = static_cast<size_t>(ldT) * t_cols;
    if (elems > impl_->max_tile_elems || !impl_->stage_tile_slot(s, elems)) return false;

    const int cur_cols = impl_->cur_panel_cols;
    const int rows_i = t_is_transposed_for_rs ? t_cols : t_rows;
    const int cols_j = t_is_transposed_for_rs ? t_rows : t_cols;
    const char* const X_bytes = reinterpret_cast<const char*>(impl_->x_dev.data());
    float* const Y_dev = impl_->y_dev.data();
    const void* const T_dev = impl_->t_dev[s].data();
    const size_t eb = impl_->elem_b;

    return impl_->gemm_symm(t_is_transposed_for_rs ? 'T' : 'N', rows_i, cur_cols, cols_j,
                            T_dev, ldT, X_bytes + static_cast<size_t>(cs) * eb, Y_dev + rs) &&
           impl_->gemm_symm(t_is_transposed_for_rs ? 'N' : 'T', cols_j, cur_cols, rows_i,
                            T_dev, ldT, X_bytes + static_cast<size_t>(rs) * eb, Y_dev + cs) &&
           cuda_ok(cudaEventRecord(impl_->sync.ev_b[s], impl_->sync.stream_b));
}

bool SymmTileExecutor::submit_diag_tile(int slot, int dim, int ldD, int rs) {
    if (!impl_ || !impl_->initialized || dim <= 0) return false;
    const int s = slot & 1;
    const size_t elems = static_cast<size_t>(ldD) * dim;
    if (elems > impl_->max_tile_elems || !impl_->stage_tile_slot(s, elems)) return false;

    const char* const X_bytes = reinterpret_cast<const char*>(impl_->x_dev.data());
    return impl_->gemm_symm('N', dim, impl_->cur_panel_cols, dim,
                            impl_->t_dev[s].data(), ldD,
                            X_bytes + static_cast<size_t>(rs) * impl_->elem_b,
                            impl_->y_dev.data() + rs) &&
           cuda_ok(cudaEventRecord(impl_->sync.ev_b[s], impl_->sync.stream_b));
}

bool SymmTileExecutor::finish_panel(int c0, int cur_cols, float* Y_host, int ldY) {
    if (!impl_ || !impl_->initialized || c0 < 0 || !Y_host || ldY < impl_->n ||
        cur_cols <= 0 || cur_cols != impl_->cur_panel_cols) {
        return false;
    }
    if (!cuda_ok(cudaStreamSynchronize(impl_->sync.stream_b))) return false;
    impl_->slot_inflight[0] = impl_->slot_inflight[1] = false;
    return cuda_ok(cudaMemcpy2D(
        Y_host + static_cast<size_t>(c0) * ldY, static_cast<size_t>(ldY) * sizeof(float),
        impl_->y_dev.data(), static_cast<size_t>(impl_->ld_xy) * sizeof(float),
        static_cast<size_t>(impl_->n) * sizeof(float), cur_cols, cudaMemcpyDeviceToHost));
}

void SymmTileExecutor::release() noexcept {
    if (impl_) impl_->release_all();
}

// ===========================================================================
// Stage 4: WoodburyGpuCache
// ===========================================================================
namespace {

void transpose_q_to_kn_pad64(
    const int8_t* src_col, int q_ld, int qr, int n, int n_pad64, int qr_pad4, int8_t* dst_kn)
{
    if (qr > 0 && n > 0) {
        constexpr int kBlk = 64;
        const int n_rb = (qr + kBlk - 1) / kBlk;
        const int n_sb = (n + kBlk - 1) / kBlk;
        const size_t work_elems = static_cast<size_t>(n) * static_cast<size_t>(qr);
        #pragma omp parallel for collapse(2) schedule(static) if (work_elems >= 65536)
        for (int rb_i = 0; rb_i < n_rb; ++rb_i) {
            for (int sb_i = 0; sb_i < n_sb; ++sb_i) {
                const int r0 = rb_i * kBlk;
                const int s0 = sb_i * kBlk;
                const int rb = std::min(kBlk, qr - r0);
                const int sb = std::min(kBlk, n - s0);
                alignas(64) int8_t blk[kBlk][kBlk];
                for (int ds = 0; ds < sb; ++ds) {
                    const int8_t* __restrict__ scol = src_col + r0 + static_cast<size_t>(s0 + ds) * q_ld;
                    for (int dr = 0; dr < rb; ++dr) {
                        blk[dr][ds] = scol[dr];
                    }
                }
                for (int dr = 0; dr < rb; ++dr) {
                    std::memcpy(dst_kn + s0 + static_cast<size_t>(r0 + dr) * n_pad64,
                                blk[dr], static_cast<size_t>(sb));
                }
            }
        }
    }
    if (n_pad64 > n && qr > 0) {
        const size_t tail = static_cast<size_t>(n_pad64 - n);
        #pragma omp parallel for schedule(static) if (static_cast<size_t>(qr) * tail >= 16384)
        for (int r = 0; r < qr; ++r) {
            std::memset(dst_kn + n + static_cast<size_t>(r) * n_pad64, 0, tail);
        }
    }
    if (qr_pad4 > qr && n_pad64 > 0) {
        std::memset(dst_kn + static_cast<size_t>(qr) * n_pad64, 0,
                    static_cast<size_t>(qr_pad4 - qr) * static_cast<size_t>(n_pad64));
    }
}

inline int calc_wb_ldp(int rows) noexcept {
    int ld = round_up_i(rows, 16);
    if ((static_cast<size_t>(ld) * sizeof(int32_t)) % 4096 == 0) ld += 16;
    return std::max(rows, ld);
}

struct GpuWbTile {
    int q_rows = 0, r_count = 0, qr_pad4 = 0, rc_pad4 = 0;
    bool has_lo_refine = false;
    DeviceBuffer<int8_t> Q_kn_dev, Q_lo_kn_dev;
    AlignedRawBuffer<int8_t, 64> Q_kn_host, Q_lo_kn_host;
};

}  // namespace

struct WoodburyGpuCache::Impl {
    std::mutex exec_mu;
    int n = 0, n_pad64 = 0;
    size_t max_q_rows = 0, max_r_count = 0, max_q_kn_elems = 0;
    size_t vram_q_bytes = 0, host_q_bytes = 0;
    bool valid = false, has_lo = false;
    std::vector<GpuWbTile> tiles;

    DeviceBuffer<int8_t>       g_dev, overflow_q_dev;
    DeviceBuffer<int32_t>      p_dev[2], p_lo_dev[2];
    HostStagingBuffer<int32_t> p_host[2], p_lo_host[2];
    StreamEventPair            sync;  // stream_a=compute, stream_b=d2h, ev_a=gemm_done, ev_b=d2h_done

    cudaStream_t                         async_h2d_stream = nullptr;
    cudaEvent_t                          async_ev_h2d[2]{nullptr, nullptr};
    cudaEvent_t                          async_ev_compute[2]{nullptr, nullptr};
    std::vector<cudaEvent_t>             async_ev_tile_d2h;
    DeviceBuffer<int8_t>                 async_g_dev[2];
    std::vector<HostStagingBuffer<int32_t>> async_p_host;
    int                                  async_max_cols = 0;
    int                                  async_ldG = 0;
    int                                  async_slot_cols[2]{0, 0};
    bool                                 async_h2d_inflight[2]{false, false};
    bool                                 async_compute_recorded[2]{false, false};
    bool                                 async_active = false;

    void release_async_pipeline() noexcept {
        if (async_h2d_stream) cudaStreamSynchronize(async_h2d_stream);
        if (sync.stream_a) cudaStreamSynchronize(sync.stream_a);
        if (sync.stream_b) cudaStreamSynchronize(sync.stream_b);
        for (int i = 0; i < 2; ++i) {
            if (async_ev_h2d[i]) { cudaEventDestroy(async_ev_h2d[i]); async_ev_h2d[i] = nullptr; }
            if (async_ev_compute[i]) { cudaEventDestroy(async_ev_compute[i]); async_ev_compute[i] = nullptr; }
            async_g_dev[i].reset();
            async_slot_cols[i] = 0;
            async_h2d_inflight[i] = false;
            async_compute_recorded[i] = false;
        }
        for (cudaEvent_t& ev : async_ev_tile_d2h) {
            if (ev) { cudaEventDestroy(ev); ev = nullptr; }
        }
        async_ev_tile_d2h.clear();
        async_p_host.clear();
        if (async_h2d_stream) {
            cudaStreamDestroy(async_h2d_stream);
            async_h2d_stream = nullptr;
        }
        async_max_cols = 0;
        async_ldG = 0;
        async_active = false;
        clear_cuda_sticky_error();
    }

    void release_all() noexcept {
        release_async_pipeline();
        if (sync.stream_a) cudaStreamSynchronize(sync.stream_a);
        if (sync.stream_b) cudaStreamSynchronize(sync.stream_b);
        sync.destroy();
        g_dev.reset();
        overflow_q_dev.reset();
        for (int i = 0; i < 2; ++i) {
            p_dev[i].reset();
            p_lo_dev[i].reset();
            p_host[i].reset();
            p_lo_host[i].reset();
        }
        tiles.clear();
        valid = has_lo = false;
        vram_q_bytes = host_q_bytes = max_q_rows = max_r_count = max_q_kn_elems = 0;
        clear_cuda_sticky_error();
    }

    bool upload_prepacked_kn_tile(const int8_t* src_kn, int qr_pad4, size_t budget,
                                  DeviceBuffer<int8_t>& dst_dev, AlignedRawBuffer<int8_t, 64>& dst_host) {
        const size_t kn_elems = static_cast<size_t>(n_pad64) * qr_pad4;
        max_q_kn_elems = std::max(max_q_kn_elems, kn_elems);
        if (vram_q_bytes + kn_elems <= budget && dst_dev.try_allocate(kn_elems) &&
            cuda_ok(cudaMemcpy(dst_dev.data(), src_kn, kn_elems, cudaMemcpyHostToDevice))) {
            vram_q_bytes += kn_elems;
        } else {
            clear_cuda_sticky_error();
            dst_dev.reset();
            dst_host.resize(kn_elems);
            std::memcpy(dst_host.data(), src_kn, kn_elems);
            host_q_bytes += kn_elems;
        }
        return true;
    }

    bool stage_or_upload_tile(const int8_t* src_q, int q_ld, int qr, int qr_pad4, size_t budget,
                              AlignedRawBuffer<int8_t, 64>& staging,
                              DeviceBuffer<int8_t>& dst_dev, AlignedRawBuffer<int8_t, 64>& dst_host) {
        const size_t kn_elems = static_cast<size_t>(n_pad64) * qr_pad4;
        max_q_kn_elems = std::max(max_q_kn_elems, kn_elems);
        if (staging.size() < kn_elems) staging.resize(kn_elems);
        transpose_q_to_kn_pad64(src_q, q_ld, qr, n, n_pad64, qr_pad4, staging.data());
        return upload_prepacked_kn_tile(staging.data(), qr_pad4, budget, dst_dev, dst_host);
    }

    const int8_t* resolve_q_dev(const DeviceBuffer<int8_t>& dev, const AlignedRawBuffer<int8_t, 64>& host,
                                int pad4) noexcept {
        if (dev.data() != nullptr) return dev.data();
        const size_t q_bytes = static_cast<size_t>(n_pad64) * pad4;
        if (!cuda_ok(cudaMemcpyAsync(overflow_q_dev.data(), host.data(), q_bytes,
                                     cudaMemcpyHostToDevice, sync.stream_a))) {
            return nullptr;
        }
        return overflow_q_dev.data();
    }

    bool ensure_exec_resources(int cols, int ldG, bool need_lo, bool need_overflow) noexcept {
        if (!sync.ensure() || !g_dev.try_allocate(static_cast<size_t>(ldG) * cols)) return false;
        if (need_overflow && !overflow_q_dev.try_allocate(max_q_kn_elems)) return false;
        const int ldP = std::max(calc_wb_ldp(static_cast<int>(max_q_rows)),
                                 calc_wb_ldp(static_cast<int>(max_r_count)));
        const size_t need_p = static_cast<size_t>(ldP) * cols;
        for (int i = 0; i < 2; ++i) {
            if (!p_dev[i].try_allocate(need_p) || !p_host[i].ensure(need_p)) return false;
            if (need_lo && (!p_lo_dev[i].try_allocate(need_p) || !p_lo_host[i].ensure(need_p))) return false;
        }
        return true;
    }

    template <typename EmitFn>
    bool run_double_buffered(int cols, const int8_t* G_sub, int ldG, bool refine, EmitFn&& on_ready) {
        if (!ensure_exec_resources(cols, ldG, refine, host_q_bytes > 0)) return false;
        auto sync_and_fail = [&]() noexcept {
            if (sync.stream_a) cudaStreamSynchronize(sync.stream_a);
            if (sync.stream_b) cudaStreamSynchronize(sync.stream_b);
            clear_cuda_sticky_error();
            return false;
        };
        if (!cuda_ok(cudaMemcpyAsync(g_dev.data(), G_sub, static_cast<size_t>(ldG) * cols,
                                     cudaMemcpyHostToDevice, sync.stream_a))) {
            return sync_and_fail();
        }
        int pending_slot = -1, pending_ldP = 0, active_idx = 0;
        size_t pending_tile = 0;

        for (size_t ti = 0; ti < tiles.size(); ++ti) {
            const auto& tile = tiles[ti];
            if (refine && !tile.has_lo_refine) continue;
            const int slot = (active_idx++) & 1;
            const int out_rows = refine ? tile.r_count : tile.q_rows;
            const int ldP = calc_wb_ldp(out_rows);
            const size_t p_bytes = static_cast<size_t>(ldP) * cols * sizeof(int32_t);

            if (!cuda_ok(cudaStreamWaitEvent(sync.stream_a, sync.ev_b[slot], 0))) return sync_and_fail();
            const int8_t* const Q_hi = resolve_q_dev(tile.Q_kn_dev, tile.Q_kn_host, tile.qr_pad4);
            if (!Q_hi || !gemm_s8s8s32_tn_dev_impl(out_rows, cols, n_pad64, Q_hi, n_pad64,
                                                  g_dev.data(), ldG, 0, p_dev[slot].data(), ldP, sync.stream_a)) {
                return sync_and_fail();
            }
            if (refine) {
                const int8_t* const Q_lo = resolve_q_dev(tile.Q_lo_kn_dev, tile.Q_lo_kn_host, tile.rc_pad4);
                if (!Q_lo || !gemm_s8s8s32_tn_dev_impl(out_rows, cols, n_pad64, Q_lo, n_pad64,
                                                      g_dev.data(), ldG, 0, p_lo_dev[slot].data(), ldP, sync.stream_a)) {
                    return sync_and_fail();
                }
            }
            if (!cuda_ok(cudaEventRecord(sync.ev_a[slot], sync.stream_a)) ||
                !cuda_ok(cudaStreamWaitEvent(sync.stream_b, sync.ev_a[slot], 0)) ||
                !cuda_ok(cudaMemcpyAsync(p_host[slot].data(), p_dev[slot].data(), p_bytes, cudaMemcpyDeviceToHost, sync.stream_b)) ||
                (refine && !cuda_ok(cudaMemcpyAsync(p_lo_host[slot].data(), p_lo_dev[slot].data(), p_bytes, cudaMemcpyDeviceToHost, sync.stream_b))) ||
                !cuda_ok(cudaEventRecord(sync.ev_b[slot], sync.stream_b))) {
                return sync_and_fail();
            }
            if (pending_slot >= 0) {
                if (!cuda_ok(cudaEventSynchronize(sync.ev_b[pending_slot]))) return sync_and_fail();
                on_ready(pending_tile, p_host[pending_slot].data(),
                         refine ? p_lo_host[pending_slot].data() : nullptr, pending_ldP);
            }
            pending_slot = slot;
            pending_tile = ti;
            pending_ldP = ldP;
        }
        if (pending_slot >= 0) {
            if (!cuda_ok(cudaEventSynchronize(sync.ev_b[pending_slot]))) return sync_and_fail();
            on_ready(pending_tile, p_host[pending_slot].data(),
                     refine ? p_lo_host[pending_slot].data() : nullptr, pending_ldP);
        } else {
            if (!cuda_ok(cudaStreamSynchronize(sync.stream_a))) return sync_and_fail();
        }
        return true;
    }

    ~Impl() { release_all(); }
};

WoodburyGpuCache::WoodburyGpuCache() : impl_(std::make_unique<Impl>()) {}
WoodburyGpuCache::~WoodburyGpuCache() = default;
bool WoodburyGpuCache::valid() const noexcept { return impl_ && impl_->valid; }
bool WoodburyGpuCache::has_lo_refine() const noexcept { return impl_ && impl_->has_lo; }
size_t WoodburyGpuCache::vram_bytes() const noexcept { return impl_ ? impl_->vram_q_bytes : 0; }
size_t WoodburyGpuCache::host_fallback_bytes() const noexcept { return impl_ ? impl_->host_q_bytes : 0; }
size_t WoodburyGpuCache::max_tile_q_rows() const noexcept { return impl_ ? impl_->max_q_rows : 0; }

bool WoodburyGpuCache::build(const QuantizedWoodburyUk& q_uk, bool include_lo_refine) {
    if (!impl_ || !has_int8_imma() || q_uk.n <= 0 || q_uk.tiles.empty()) return false;
    std::lock_guard<std::mutex> lk(impl_->exec_mu);
    impl_->release_all();
    impl_->n = q_uk.n;
    impl_->n_pad64 = round_up_i(q_uk.n, 64);

    size_t max_kn = 0, total_kn = 0;
    for (const auto& src : q_uk.tiles) {
        if (src.q_rows <= 0 || !src.Q) {
            impl_->release_all();
            return false;
        }
        const size_t kn_hi = static_cast<size_t>(impl_->n_pad64) * round_up_i(src.q_rows, 4);
        max_kn = std::max(max_kn, kn_hi);
        total_kn += kn_hi;
        if (include_lo_refine && src.has_lo_refine && src.r_count > 0 && src.Q_lo_refine) {
            const size_t kn_lo = static_cast<size_t>(impl_->n_pad64) * round_up_i(src.r_count, 4);
            max_kn = std::max(max_kn, kn_lo);
            total_kn += kn_lo;
        }
    }

    impl_->tiles.resize(q_uk.tiles.size());
    const size_t usable = usable_vram_bytes();
    const size_t reserve = std::min<size_t>(usable / 4ULL, 1536ULL << 20);
    const size_t base_budget = (usable > reserve) ? (usable - reserve) : (usable / 2ULL);
    const bool expect_overflow = (total_kn > base_budget);
    const size_t ov_reserve = expect_overflow ? max_kn : 0;
    const size_t budget = (base_budget > ov_reserve) ? (base_budget - ov_reserve) : 0;

    AlignedRawBuffer<int8_t, 64> staging;
    for (size_t ti = 0; ti < q_uk.tiles.size(); ++ti) {
        const auto& src = q_uk.tiles[ti];
        auto& dst = impl_->tiles[ti];
        dst.q_rows = src.q_rows;
        dst.r_count = src.r_count;
        dst.qr_pad4 = round_up_i(src.q_rows, 4);
        dst.rc_pad4 = round_up_i(src.r_count, 4);
        dst.has_lo_refine = include_lo_refine && src.has_lo_refine && src.r_count > 0 && src.Q_lo_refine;
        impl_->max_q_rows = std::max(impl_->max_q_rows, static_cast<size_t>(src.q_rows));
        impl_->max_r_count = std::max(impl_->max_r_count, static_cast<size_t>(src.r_count));
        if (src.q_is_kn_layout && src.q_kn_ld == impl_->n_pad64 &&
            src.q_bytes >= static_cast<size_t>(impl_->n_pad64) * static_cast<size_t>(dst.qr_pad4)) {
            impl_->upload_prepacked_kn_tile(src.Q.get(), dst.qr_pad4, budget, dst.Q_kn_dev, dst.Q_kn_host);
        } else {
            impl_->stage_or_upload_tile(src.Q.get(), src.q_ld > 0 ? src.q_ld : src.q_rows,
                                        src.q_rows, dst.qr_pad4, budget, staging, dst.Q_kn_dev, dst.Q_kn_host);
        }
    }
    if (include_lo_refine) {
        for (size_t ti = 0; ti < q_uk.tiles.size(); ++ti) {
            const auto& src = q_uk.tiles[ti];
            auto& dst = impl_->tiles[ti];
            if (!dst.has_lo_refine) continue;
            impl_->has_lo = true;
            if (src.q_is_kn_layout && src.q_kn_ld == impl_->n_pad64 &&
                src.q_lo_bytes >= static_cast<size_t>(impl_->n_pad64) * static_cast<size_t>(dst.rc_pad4)) {
                impl_->upload_prepacked_kn_tile(
                    src.Q_lo_refine.get(), dst.rc_pad4, budget, dst.Q_lo_kn_dev, dst.Q_lo_kn_host);
            } else {
                impl_->stage_or_upload_tile(src.Q_lo_refine.get(), src.q_lo_ld > 0 ? src.q_lo_ld : src.r_count,
                                            src.r_count, dst.rc_pad4, budget, staging, dst.Q_lo_kn_dev, dst.Q_lo_kn_host);
            }
        }
    }
    impl_->valid = true;
    return true;
}

bool WoodburyGpuCache::project_snp_block(int cols, const int8_t* G_sub, int ldG, const TileReadyCallback& cb) {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->exec_mu);
    if (!valid() || cols <= 0 || !G_sub || ldG < impl_->n_pad64 || (ldG % 16) != 0) return false;
    return impl_->run_double_buffered(cols, G_sub, ldG, false,
        [&](size_t ti, const int32_t* p_hi, const int32_t*, int ldP) { cb(ti, p_hi, ldP); });
}

bool WoodburyGpuCache::refine_candidates_batch(int cols, const int8_t* G_sub, int ldG, const RefineTileCallback& cb) {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->exec_mu);
    if (!valid() || !has_lo_refine() || cols <= 0 || !G_sub || ldG < impl_->n_pad64 || (ldG % 16) != 0) return false;
    return impl_->run_double_buffered(cols, G_sub, ldG, true, cb);
}

bool WoodburyGpuCache::begin_async_pipeline(int max_cols, int ldG) {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->exec_mu);
    impl_->release_async_pipeline();
    if (!impl_->valid || max_cols <= 0 || ldG < impl_->n_pad64 || (ldG % 16) != 0 ||
        impl_->tiles.empty() || impl_->tiles.size() > 16) {
        return false;
    }

    const int ldP_max = std::max(calc_wb_ldp(static_cast<int>(impl_->max_q_rows)),
                                 calc_wb_ldp(static_cast<int>(impl_->max_r_count)));
    const size_t need_g = static_cast<size_t>(ldG) * static_cast<size_t>(max_cols);
    const size_t need_p = static_cast<size_t>(ldP_max) * static_cast<size_t>(max_cols);
    if (impl_->tiles.size() * need_p * sizeof(int32_t) > (4ULL << 30)) {
        return false;
    }

    const size_t cur_p_bytes = impl_->p_dev[0].bytes() + impl_->p_dev[1].bytes();
    const size_t target_p_bytes = 2ULL * need_p * sizeof(int32_t);
    const size_t add_p_bytes = (target_p_bytes > cur_p_bytes) ? (target_p_bytes - cur_p_bytes) : 0ULL;
    const size_t target_ov_bytes = (impl_->host_q_bytes > 0) ? impl_->max_q_kn_elems : 0ULL;
    const size_t add_ov_bytes = (target_ov_bytes > impl_->overflow_q_dev.bytes())
        ? (target_ov_bytes - impl_->overflow_q_dev.bytes()) : 0ULL;
    const size_t need_vram = 2ULL * need_g + add_p_bytes + add_ov_bytes + (256ULL << 20);
    if (need_vram > current_avail_vram_bytes()) {
        return false;
    }

    auto fail_init = [&]() noexcept {
        impl_->release_async_pipeline();
        return false;
    };

    if (!impl_->sync.ensure()) return fail_init();
    if (impl_->host_q_bytes > 0 && !impl_->overflow_q_dev.try_allocate(impl_->max_q_kn_elems)) return fail_init();
    for (int i = 0; i < 2; ++i) {
        if (!impl_->p_dev[i].try_allocate(need_p) || !impl_->async_g_dev[i].try_allocate(need_g)) {
            return fail_init();
        }
    }
    if (!cuda_ok(cudaStreamCreateWithFlags(&impl_->async_h2d_stream, cudaStreamNonBlocking))) {
        return fail_init();
    }
    for (int i = 0; i < 2; ++i) {
        if (!cuda_ok(cudaEventCreateWithFlags(&impl_->async_ev_h2d[i], cudaEventDisableTiming)) ||
            !cuda_ok(cudaEventCreateWithFlags(&impl_->async_ev_compute[i], cudaEventDisableTiming))) {
            return fail_init();
        }
    }

    const size_t n_tiles = impl_->tiles.size();
    impl_->async_ev_tile_d2h.assign(n_tiles, nullptr);
    impl_->async_p_host = std::vector<HostStagingBuffer<int32_t>>(n_tiles);
    for (size_t ti = 0; ti < n_tiles; ++ti) {
        if (!cuda_ok(cudaEventCreateWithFlags(&impl_->async_ev_tile_d2h[ti], cudaEventDisableTiming)) ||
            !impl_->async_p_host[ti].ensure(need_p)) {
            return fail_init();
        }
    }

    impl_->async_max_cols = max_cols;
    impl_->async_ldG = ldG;
    impl_->async_slot_cols[0] = impl_->async_slot_cols[1] = 0;
    impl_->async_h2d_inflight[0] = impl_->async_h2d_inflight[1] = false;
    impl_->async_compute_recorded[0] = impl_->async_compute_recorded[1] = false;
    impl_->async_active = true;
    return true;
}

void WoodburyGpuCache::end_async_pipeline() noexcept {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->exec_mu);
    impl_->release_async_pipeline();
}

bool WoodburyGpuCache::wait_async_h2d_slot(int slot) noexcept {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->exec_mu);
    if (!impl_->async_active || (slot != 0 && slot != 1)) return false;
    if (impl_->async_h2d_inflight[slot]) {
        if (!cuda_ok(cudaEventSynchronize(impl_->async_ev_h2d[slot]))) {
            clear_cuda_sticky_error();
            return false;
        }
        impl_->async_h2d_inflight[slot] = false;
    }
    return true;
}

bool WoodburyGpuCache::submit_async_h2d(int slot, int cols, const int8_t* G_sub, int ldG) noexcept {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->exec_mu);
    if (!impl_->async_active || (slot != 0 && slot != 1) ||
        cols < 0 || cols > impl_->async_max_cols || ldG != impl_->async_ldG) {
        return false;
    }
    if (cols == 0) {
        impl_->async_slot_cols[slot] = 0;
        impl_->async_h2d_inflight[slot] = false;
        return true;
    }
    if (!G_sub) return false;
    if (impl_->async_compute_recorded[slot] &&
        !cuda_ok(cudaStreamWaitEvent(impl_->async_h2d_stream, impl_->async_ev_compute[slot], 0))) {
        clear_cuda_sticky_error();
        return false;
    }
    if (!cuda_ok(cudaMemcpyAsync(impl_->async_g_dev[slot].data(), G_sub,
                                 static_cast<size_t>(ldG) * static_cast<size_t>(cols),
                                 cudaMemcpyHostToDevice, impl_->async_h2d_stream)) ||
        !cuda_ok(cudaEventRecord(impl_->async_ev_h2d[slot], impl_->async_h2d_stream))) {
        clear_cuda_sticky_error();
        return false;
    }
    impl_->async_slot_cols[slot] = cols;
    impl_->async_h2d_inflight[slot] = true;
    return true;
}

bool WoodburyGpuCache::launch_async_gemms(int slot) noexcept {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->exec_mu);
    if (!impl_->async_active || (slot != 0 && slot != 1)) return false;
    const int cols = impl_->async_slot_cols[slot];
    if (cols <= 0) return true;

    auto& sy = impl_->sync;
    if (!cuda_ok(cudaStreamWaitEvent(sy.stream_a, impl_->async_ev_h2d[slot], 0))) {
        clear_cuda_sticky_error();
        return false;
    }

    const size_t n_tiles = impl_->tiles.size();
    for (size_t ti = 0; ti < n_tiles; ++ti) {
        const auto& tile = impl_->tiles[ti];
        const int p_slot = static_cast<int>(ti & 1ULL);
        const int out_rows = tile.q_rows;
        const int ldP = calc_wb_ldp(out_rows);
        const size_t p_bytes = static_cast<size_t>(ldP) * static_cast<size_t>(cols) * sizeof(int32_t);

        if (ti >= 2 && !cuda_ok(cudaStreamWaitEvent(sy.stream_a, impl_->async_ev_tile_d2h[ti - 2], 0))) {
            clear_cuda_sticky_error();
            return false;
        }
        const int8_t* const Q_hi = impl_->resolve_q_dev(tile.Q_kn_dev, tile.Q_kn_host, tile.qr_pad4);
        if (!Q_hi ||
            !gemm_s8s8s32_tn_dev_impl(out_rows, cols, impl_->n_pad64, Q_hi, impl_->n_pad64,
                                     impl_->async_g_dev[slot].data(), impl_->async_ldG,
                                     0, impl_->p_dev[p_slot].data(), ldP, sy.stream_a) ||
            !cuda_ok(cudaEventRecord(sy.ev_a[p_slot], sy.stream_a)) ||
            !cuda_ok(cudaStreamWaitEvent(sy.stream_b, sy.ev_a[p_slot], 0)) ||
            !cuda_ok(cudaMemcpyAsync(impl_->async_p_host[ti].data(), impl_->p_dev[p_slot].data(),
                                     p_bytes, cudaMemcpyDeviceToHost, sy.stream_b)) ||
            !cuda_ok(cudaEventRecord(impl_->async_ev_tile_d2h[ti], sy.stream_b))) {
            clear_cuda_sticky_error();
            return false;
        }
    }

    if (!cuda_ok(cudaEventRecord(impl_->async_ev_compute[slot], sy.stream_a))) {
        clear_cuda_sticky_error();
        return false;
    }
    impl_->async_compute_recorded[slot] = true;
    return true;
}

bool WoodburyGpuCache::finish_async_gemms(int slot, const TileReadyCallback& cb) {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->exec_mu);
    if (!impl_->async_active || (slot != 0 && slot != 1)) return false;
    const int cols = impl_->async_slot_cols[slot];
    if (cols <= 0) {
        impl_->async_h2d_inflight[slot] = false;
        return true;
    }

    const size_t n_tiles = impl_->tiles.size();
    for (size_t ti = 0; ti < n_tiles; ++ti) {
        if (!cuda_ok(cudaEventSynchronize(impl_->async_ev_tile_d2h[ti]))) {
            clear_cuda_sticky_error();
            return false;
        }
        impl_->async_h2d_inflight[slot] = false;
        const int ldP = calc_wb_ldp(impl_->tiles[ti].q_rows);
        cb(ti, impl_->async_p_host[ti].data(), ldP);
    }
    return true;
}

std::shared_ptr<WoodburyGpuCache> create_woodbury_gpu_cache(const QuantizedWoodburyUk& q_uk, bool include_lo_refine) {
    if (!has_int8_imma()) return nullptr;
    auto cache = std::make_shared<WoodburyGpuCache>();
    return cache->build(q_uk, include_lo_refine) ? cache : nullptr;
}

namespace {

constexpr int kSyrkRowBlock = 16384;

inline int compute_row_tile_size(int n, size_t bytes_per_row, size_t avail_after_fixed, int cap_rows = 0) noexcept {
    if (n <= 0 || bytes_per_row == 0) return 0;
    const size_t raw = avail_after_fixed / bytes_per_row;
    size_t rb = (n >= 512) ? (raw & ~size_t(255)) : raw;
    if (rb > static_cast<size_t>(n)) rb = static_cast<size_t>(n);
    if (cap_rows > 0 && rb > static_cast<size_t>(cap_rows)) rb = static_cast<size_t>(cap_rows);
    if (rb >= static_cast<size_t>(n)) return n;
    const size_t min_rb = std::min<size_t>(static_cast<size_t>(n), 512ULL);
    return (rb >= min_rb) ? static_cast<int>(rb) : 0;
}

inline void sync_and_clear(cudaStream_t s) noexcept {
    if (s) cudaStreamSynchronize(s);
    clear_cuda_sticky_error();
}

bool syrk_lower_tiled_dev(
    cublasHandle_t bh, cudaStream_t s,
    int m, int k, const float* Y_host, int ldY,
    DeviceBuffer<float>& Y_tile_dev, int tile_rows,
    float* G_f_dev) noexcept
{
    const float one = 1.0f;
    const float zero = 0.0f;
    const int eff_tile = std::min(tile_rows, kSyrkRowBlock);
    for (int r0 = 0; r0 < m; r0 += eff_tile) {
        const int rb = std::min(eff_tile, m - r0);
        if (!copy_2d_sync_stream(Y_tile_dev.data(), rb, Y_host + r0, ldY, rb, k, cudaMemcpyHostToDevice, s)) {
            sync_and_clear(s);
            return false;
        }
        const float beta = (r0 == 0) ? zero : one;
        if (cublasSsyrk(bh, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
                        k, rb, &one, Y_tile_dev.data(), rb, &beta, G_f_dev, k) != CUBLAS_STATUS_SUCCESS) {
            sync_and_clear(s);
            return false;
        }
    }
    return true;
}

template <typename T>
bool syevd_upper_impl(int k, T* B_in_Z_out, int ldBZ, T* w_asc_out) noexcept {
    if (!is_active() || k <= 0 || !B_in_Z_out || ldBZ < k || !w_asc_out) return false;
    GpuContext& c = ctx();
    std::lock_guard<std::mutex> lk(c.dense_mu);
    if (!ensure_solver_handle(c)) return false;

    const cudaDataType_t dt = std::is_same_v<T, float> ? CUDA_R_32F : CUDA_R_64F;
    const size_t base_bytes = (static_cast<size_t>(k) * static_cast<size_t>(k) + static_cast<size_t>(k)) * sizeof(T) +
                              sizeof(int);
    if (base_bytes >= current_avail_vram_bytes()) return false;

    DeviceBuffer<T> A_dev, W_dev;
    DeviceBuffer<uint8_t> work_dev;
    DeviceBuffer<int> info_dev;
    if (!A_dev.try_allocate(static_cast<size_t>(k) * static_cast<size_t>(k)) ||
        !W_dev.try_allocate(static_cast<size_t>(k)) ||
        !info_dev.try_allocate(1)) {
        return false;
    }

    cusolverDnParams_t params = nullptr;
    if (cusolverDnCreateParams(&params) != CUSOLVER_STATUS_SUCCESS) {
        clear_cuda_sticky_error();
        return false;
    }
    auto destroy_params = [&]() noexcept {
        if (params) {
            cusolverDnDestroyParams(params);
            params = nullptr;
        }
    };

    size_t ws_dev_bytes = 0;
    size_t ws_host_bytes = 0;
    if (cusolverDnXsyevd_bufferSize(
            c.solver_handle, params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
            static_cast<int64_t>(k), dt, A_dev.data(), static_cast<int64_t>(k),
            dt, W_dev.data(), dt, &ws_dev_bytes, &ws_host_bytes) != CUSOLVER_STATUS_SUCCESS) {
        destroy_params();
        clear_cuda_sticky_error();
        return false;
    }

    if (ws_dev_bytes > current_avail_vram_bytes() ||
        (ws_dev_bytes > 0 && !work_dev.try_allocate(ws_dev_bytes))) {
        destroy_params();
        return false;
    }

    std::vector<uint8_t> work_host;
    if (ws_host_bytes > 0) {
        try {
            work_host.resize(ws_host_bytes);
        } catch (...) {
            destroy_params();
            return false;
        }
    }

    cudaStream_t s = c.default_stream;
    if (!copy_2d_sync_stream(A_dev.data(), k, B_in_Z_out, ldBZ, k, k, cudaMemcpyHostToDevice, s)) {
        sync_and_clear(s);
        destroy_params();
        return false;
    }

    const cusolverStatus_t st = cusolverDnXsyevd(
        c.solver_handle, params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
        static_cast<int64_t>(k), dt, A_dev.data(), static_cast<int64_t>(k),
        dt, W_dev.data(), dt,
        work_dev.data(), ws_dev_bytes,
        ws_host_bytes > 0 ? work_host.data() : nullptr, ws_host_bytes,
        info_dev.data());
    destroy_params();

    int h_info = -1;
    if (st != CUSOLVER_STATUS_SUCCESS ||
        !cuda_ok(cudaMemcpyAsync(&h_info, info_dev.data(), sizeof(int), cudaMemcpyDeviceToHost, s)) ||
        !cuda_ok(cudaStreamSynchronize(s)) ||
        h_info != 0) {
        sync_and_clear(s);
        return false;
    }

    if (!copy_2d_sync_stream(B_in_Z_out, ldBZ, A_dev.data(), k, k, k, cudaMemcpyDeviceToHost, s) ||
        !cuda_ok(cudaMemcpyAsync(w_asc_out, W_dev.data(), static_cast<size_t>(k) * sizeof(T),
                                 cudaMemcpyDeviceToHost, s)) ||
        !cuda_ok(cudaStreamSynchronize(s))) {
        sync_and_clear(s);
        return false;
    }
    return true;
}

}  // namespace

struct CholeskyQrGpuSession::Impl {
    int m = 0;
    int k = 0;
    int tile_rows = 0;
    bool resident = false;
    bool active = false;
    DeviceBuffer<float> G_f_dev;
    DeviceBuffer<float> Y_dev;
    DeviceBuffer<float> spotrf_work_dev;
    DeviceBuffer<int> spotrf_info_dev;

    void release() noexcept {
        spotrf_work_dev.reset();
        spotrf_info_dev.reset();
        Y_dev.reset();
        G_f_dev.reset();
        m = 0;
        k = 0;
        tile_rows = 0;
        resident = false;
        active = false;
    }
};

CholeskyQrGpuSession::CholeskyQrGpuSession() : impl_(std::make_unique<Impl>()) {}
CholeskyQrGpuSession::~CholeskyQrGpuSession() = default;
CholeskyQrGpuSession::CholeskyQrGpuSession(CholeskyQrGpuSession&&) noexcept = default;
CholeskyQrGpuSession& CholeskyQrGpuSession::operator=(CholeskyQrGpuSession&&) noexcept = default;

bool CholeskyQrGpuSession::begin(int m, int k, const float* Y_host, int ldY) {
    if (!impl_) return false;
    impl_->release();
    if (!is_active() || m <= 0 || k <= 0 || !Y_host || ldY < m) return false;

    GpuContext& c = ctx();
    std::lock_guard<std::mutex> lk(c.dense_mu);
    if (!ensure_blas_handle(c)) return false;

    const size_t avail = current_avail_vram_bytes();
    const size_t g_elems = static_cast<size_t>(k) * static_cast<size_t>(k);
    const size_t g_bytes = g_elems * sizeof(float);
    if (avail <= g_bytes) return false;

    const size_t y_elems = static_cast<size_t>(m) * static_cast<size_t>(k);
    const size_t y_bytes = y_elems * sizeof(float);
    const size_t row_bytes = static_cast<size_t>(k) * sizeof(float);

    if (!impl_->G_f_dev.try_allocate(g_elems)) return false;

    if (y_bytes <= avail - g_bytes && impl_->Y_dev.try_allocate(y_elems)) {
        cudaStream_t s = c.default_stream;
        if (!copy_2d_sync_stream(impl_->Y_dev.data(), m, Y_host, ldY, m, k, cudaMemcpyHostToDevice, s) ||
            !cuda_ok(cudaStreamSynchronize(s))) {
            sync_and_clear(s);
            impl_->release();
            return false;
        }
        impl_->m = m;
        impl_->k = k;
        impl_->tile_rows = m;
        impl_->resident = true;
        impl_->active = true;
        return true;
    }

    const int rb = compute_row_tile_size(m, row_bytes, avail - g_bytes);
    if (rb <= 0 || !impl_->Y_dev.try_allocate(static_cast<size_t>(rb) * static_cast<size_t>(k))) {
        impl_->release();
        return false;
    }
    impl_->m = m;
    impl_->k = k;
    impl_->tile_rows = rb;
    impl_->resident = false;
    impl_->active = true;
    return true;
}

bool CholeskyQrGpuSession::is_resident() const noexcept {
    return impl_ && impl_->active && impl_->resident;
}

bool CholeskyQrGpuSession::compute_gram_lower(const float* Y_host, int ldY, float* G_f_host, int ldG) {
    if (!impl_ || !impl_->active || !G_f_host || ldG < impl_->k) return false;
    if (!impl_->resident && (!Y_host || ldY < impl_->m)) return false;

    GpuContext& c = ctx();
    std::lock_guard<std::mutex> lk(c.dense_mu);
    if (!ensure_blas_handle(c)) return false;

    cudaStream_t s = c.default_stream;
    const float one = 1.0f;
    const float zero = 0.0f;
    if (impl_->resident) {
        for (int r0 = 0; r0 < impl_->m; r0 += kSyrkRowBlock) {
            const int rb = std::min(kSyrkRowBlock, impl_->m - r0);
            const float beta = (r0 == 0) ? zero : one;
            if (cublasSsyrk(c.blas_handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
                            impl_->k, rb, &one, impl_->Y_dev.data() + r0, impl_->m,
                            &beta, impl_->G_f_dev.data(), impl_->k) != CUBLAS_STATUS_SUCCESS) {
                sync_and_clear(s);
                return false;
            }
        }
    } else {
        if (!syrk_lower_tiled_dev(c.blas_handle, s, impl_->m, impl_->k, Y_host, ldY,
                                  impl_->Y_dev, impl_->tile_rows, impl_->G_f_dev.data())) {
            return false;
        }
    }

    if (!copy_2d_sync_stream(G_f_host, ldG, impl_->G_f_dev.data(), impl_->k,
                             impl_->k, impl_->k, cudaMemcpyDeviceToHost, s) ||
        !cuda_ok(cudaStreamSynchronize(s))) {
        sync_and_clear(s);
        return false;
    }
    return true;
}

int CholeskyQrGpuSession::try_spotrf_and_apply_resident(int* spotrf_info) {
    if (spotrf_info) *spotrf_info = -1;
    if (!impl_ || !impl_->active || !impl_->resident || !spotrf_info) return -1;

    GpuContext& c = ctx();
    std::lock_guard<std::mutex> lk(c.dense_mu);
    if (!ensure_blas_handle(c) || !ensure_solver_handle(c)) return -1;

    int lwork = 0;
    if (cusolverDnSpotrf_bufferSize(c.solver_handle, CUBLAS_FILL_MODE_LOWER,
                                    impl_->k, impl_->G_f_dev.data(), impl_->k, &lwork) != CUSOLVER_STATUS_SUCCESS) {
        clear_cuda_sticky_error();
        return -1;
    }
    const size_t work_elems = static_cast<size_t>(std::max(1, lwork));
    if (work_elems > impl_->spotrf_work_dev.size()) {
        const size_t extra = work_elems * sizeof(float) +
                             (impl_->spotrf_info_dev.size() == 0 ? sizeof(int) : 0);
        if (extra > current_avail_vram_bytes() || !impl_->spotrf_work_dev.try_allocate(work_elems)) {
            return -1;
        }
    }
    if (impl_->spotrf_info_dev.size() == 0 && !impl_->spotrf_info_dev.try_allocate(1)) {
        return -1;
    }

    cudaStream_t s = c.default_stream;
    const cusolverStatus_t st = cusolverDnSpotrf(
        c.solver_handle, CUBLAS_FILL_MODE_LOWER, impl_->k,
        impl_->G_f_dev.data(), impl_->k,
        impl_->spotrf_work_dev.data(), lwork, impl_->spotrf_info_dev.data());
    int h_info = -1;
    if (st != CUSOLVER_STATUS_SUCCESS ||
        !cuda_ok(cudaMemcpyAsync(&h_info, impl_->spotrf_info_dev.data(), sizeof(int), cudaMemcpyDeviceToHost, s)) ||
        !cuda_ok(cudaStreamSynchronize(s)) ||
        h_info < 0) {
        sync_and_clear(s);
        return -1;
    }
    *spotrf_info = h_info;
    if (h_info > 0) return 1;

    const float one = 1.0f;
    if (cublasStrsm(c.blas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER,
                    CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                    impl_->m, impl_->k, &one,
                    impl_->G_f_dev.data(), impl_->k,
                    impl_->Y_dev.data(), impl_->m) != CUBLAS_STATUS_SUCCESS ||
        !cuda_ok(cudaStreamSynchronize(s))) {
        sync_and_clear(s);
        return -1;
    }
    return 0;
}

bool CholeskyQrGpuSession::apply_inv_chol_right(
    const float* L_f_host, int ldL, float* Y_host, int ldY, int* completed_rows)
{
    if (completed_rows) *completed_rows = 0;
    if (!impl_ || !impl_->active || !L_f_host || ldL < impl_->k) return false;
    if (!impl_->resident && (!Y_host || ldY < impl_->m)) return false;

    GpuContext& c = ctx();
    std::lock_guard<std::mutex> lk(c.dense_mu);
    if (!ensure_blas_handle(c)) return false;

    cudaStream_t s = c.default_stream;
    if (!copy_2d_sync_stream(impl_->G_f_dev.data(), impl_->k, L_f_host, ldL,
                             impl_->k, impl_->k, cudaMemcpyHostToDevice, s)) {
        sync_and_clear(s);
        return false;
    }

    const float one = 1.0f;
    if (impl_->resident) {
        if (cublasStrsm(c.blas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER,
                        CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                        impl_->m, impl_->k, &one,
                        impl_->G_f_dev.data(), impl_->k,
                        impl_->Y_dev.data(), impl_->m) != CUBLAS_STATUS_SUCCESS ||
            !cuda_ok(cudaStreamSynchronize(s))) {
            sync_and_clear(s);
            return false;
        }
        if (completed_rows) *completed_rows = impl_->m;
        return true;
    }

    for (int r0 = 0; r0 < impl_->m; r0 += impl_->tile_rows) {
        const int rb = std::min(impl_->tile_rows, impl_->m - r0);
        if (!copy_2d_sync_stream(impl_->Y_dev.data(), rb, Y_host + r0, ldY, rb, impl_->k,
                                 cudaMemcpyHostToDevice, s) ||
            cublasStrsm(c.blas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER,
                        CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                        rb, impl_->k, &one,
                        impl_->G_f_dev.data(), impl_->k,
                        impl_->Y_dev.data(), rb) != CUBLAS_STATUS_SUCCESS ||
            !copy_2d_sync_stream(Y_host + r0, ldY, impl_->Y_dev.data(), rb, rb, impl_->k,
                                 cudaMemcpyDeviceToHost, s) ||
            !cuda_ok(cudaStreamSynchronize(s))) {
            sync_and_clear(s);
            return false;
        }
        if (completed_rows) *completed_rows = r0 + rb;
    }
    return true;
}

bool CholeskyQrGpuSession::finish(float* Y_host, int ldY) {
    if (!impl_ || !impl_->active) return false;
    if (!impl_->resident) {
        impl_->release();
        return true;
    }
    if (!Y_host || ldY < impl_->m) return false;
    GpuContext& c = ctx();
    std::lock_guard<std::mutex> lk(c.dense_mu);
    cudaStream_t s = c.default_stream;
    const bool ok =
        copy_2d_sync_stream(Y_host, ldY, impl_->Y_dev.data(), impl_->m,
                            impl_->m, impl_->k, cudaMemcpyDeviceToHost, s) &&
        cuda_ok(cudaStreamSynchronize(s));
    if (!ok) sync_and_clear(s);
    impl_->release();
    return ok;
}

void CholeskyQrGpuSession::release() noexcept {
    if (impl_) impl_->release();
}

bool syrk_lower_tn_f32_host(int k, int m, const float* A, int ldA, float* G_lower, int ldG) {
    if (!is_active() || k <= 0 || m <= 0 || !A || !G_lower || ldA < m || ldG < k) return false;
    GpuContext& c = ctx();
    std::lock_guard<std::mutex> lk(c.dense_mu);
    if (!ensure_blas_handle(c)) return false;

    const size_t avail = current_avail_vram_bytes();
    const size_t g_elems = static_cast<size_t>(k) * static_cast<size_t>(k);
    const size_t g_bytes = g_elems * sizeof(float);
    if (avail <= g_bytes) return false;

    const int rb = compute_row_tile_size(m, static_cast<size_t>(k) * sizeof(float), avail - g_bytes, kSyrkRowBlock);
    if (rb <= 0) return false;

    DeviceBuffer<float> G_dev, A_dev;
    if (!G_dev.try_allocate(g_elems) || !A_dev.try_allocate(static_cast<size_t>(rb) * static_cast<size_t>(k))) {
        return false;
    }
    cudaStream_t s = c.default_stream;
    if (!syrk_lower_tiled_dev(c.blas_handle, s, m, k, A, ldA, A_dev, rb, G_dev.data())) {
        return false;
    }
    if (!copy_2d_sync_stream(G_lower, ldG, G_dev.data(), k, k, k, cudaMemcpyDeviceToHost, s) ||
        !cuda_ok(cudaStreamSynchronize(s))) {
        sync_and_clear(s);
        return false;
    }
    return true;
}

bool dpotrf_lower_f64_host(int k, double* G_lower, int ldG, int* lapack_info) {
    if (!is_active() || k <= 0 || !G_lower || ldG < k || !lapack_info) return false;
    GpuContext& c = ctx();
    std::lock_guard<std::mutex> lk(c.dense_mu);
    if (!ensure_solver_handle(c)) return false;

    const size_t g_elems = static_cast<size_t>(k) * static_cast<size_t>(k);
    const size_t base_bytes = g_elems * sizeof(double) + sizeof(int);
    if (base_bytes >= current_avail_vram_bytes()) return false;

    DeviceBuffer<double> G_dev, work_dev;
    DeviceBuffer<int> info_dev;
    if (!G_dev.try_allocate(g_elems) || !info_dev.try_allocate(1)) return false;

    int lwork = 0;
    if (cusolverDnDpotrf_bufferSize(c.solver_handle, CUBLAS_FILL_MODE_LOWER,
                                    k, G_dev.data(), k, &lwork) != CUSOLVER_STATUS_SUCCESS) {
        clear_cuda_sticky_error();
        return false;
    }
    const size_t work_elems = static_cast<size_t>(std::max(1, lwork));
    if (work_elems * sizeof(double) > current_avail_vram_bytes() ||
        !work_dev.try_allocate(work_elems)) {
        return false;
    }

    cudaStream_t s = c.default_stream;
    if (!copy_2d_sync_stream(G_dev.data(), k, G_lower, ldG, k, k, cudaMemcpyHostToDevice, s)) {
        sync_and_clear(s);
        return false;
    }

    const cusolverStatus_t st = cusolverDnDpotrf(
        c.solver_handle, CUBLAS_FILL_MODE_LOWER, k, G_dev.data(), k,
        work_dev.data(), lwork, info_dev.data());
    int h_info = -1;
    if (st != CUSOLVER_STATUS_SUCCESS ||
        !cuda_ok(cudaMemcpyAsync(&h_info, info_dev.data(), sizeof(int), cudaMemcpyDeviceToHost, s)) ||
        !cuda_ok(cudaStreamSynchronize(s)) ||
        h_info < 0) {
        sync_and_clear(s);
        return false;
    }
    *lapack_info = h_info;
    if (h_info == 0) {
        if (!copy_2d_sync_stream(G_lower, ldG, G_dev.data(), k, k, k, cudaMemcpyDeviceToHost, s) ||
            !cuda_ok(cudaStreamSynchronize(s))) {
            sync_and_clear(s);
            return false;
        }
    }
    return true;
}

bool qr_thin_q_f32_host(int m, int k, float* A, int ldA) {
    if (!is_active() || m < k || k <= 0 || !A || ldA < m) return false;
    GpuContext& c = ctx();
    std::lock_guard<std::mutex> lk(c.dense_mu);
    if (!ensure_solver_handle(c)) return false;

    const size_t a_elems = static_cast<size_t>(m) * static_cast<size_t>(k);
    const size_t base_bytes = (a_elems + static_cast<size_t>(k)) * sizeof(float) + sizeof(int);
    if (base_bytes >= current_avail_vram_bytes()) return false;

    DeviceBuffer<float> A_dev, tau_dev, work_dev;
    DeviceBuffer<int> info_dev;
    if (!A_dev.try_allocate(a_elems) ||
        !tau_dev.try_allocate(static_cast<size_t>(k)) ||
        !info_dev.try_allocate(1)) {
        return false;
    }

    int lwork_geqrf = 0, lwork_orgqr = 0;
    if (cusolverDnSgeqrf_bufferSize(c.solver_handle, m, k, A_dev.data(), m, &lwork_geqrf) != CUSOLVER_STATUS_SUCCESS ||
        cusolverDnSorgqr_bufferSize(c.solver_handle, m, k, k, A_dev.data(), m, tau_dev.data(), &lwork_orgqr) != CUSOLVER_STATUS_SUCCESS) {
        clear_cuda_sticky_error();
        return false;
    }
    const int lwork = std::max({1, lwork_geqrf, lwork_orgqr});
    const size_t work_bytes = static_cast<size_t>(lwork) * sizeof(float);
    if (work_bytes > current_avail_vram_bytes() || !work_dev.try_allocate(static_cast<size_t>(lwork))) {
        return false;
    }

    cudaStream_t s = c.default_stream;
    if (!copy_2d_sync_stream(A_dev.data(), m, A, ldA, m, k, cudaMemcpyHostToDevice, s)) {
        sync_and_clear(s);
        return false;
    }

    int h_info = -1;
    if (cusolverDnSgeqrf(c.solver_handle, m, k, A_dev.data(), m, tau_dev.data(),
                         work_dev.data(), lwork, info_dev.data()) != CUSOLVER_STATUS_SUCCESS ||
        !cuda_ok(cudaMemcpyAsync(&h_info, info_dev.data(), sizeof(int), cudaMemcpyDeviceToHost, s)) ||
        !cuda_ok(cudaStreamSynchronize(s)) ||
        h_info != 0) {
        sync_and_clear(s);
        return false;
    }

    h_info = -1;
    if (cusolverDnSorgqr(c.solver_handle, m, k, k, A_dev.data(), m, tau_dev.data(),
                         work_dev.data(), lwork, info_dev.data()) != CUSOLVER_STATUS_SUCCESS ||
        !cuda_ok(cudaMemcpyAsync(&h_info, info_dev.data(), sizeof(int), cudaMemcpyDeviceToHost, s)) ||
        !cuda_ok(cudaStreamSynchronize(s)) ||
        h_info != 0) {
        sync_and_clear(s);
        return false;
    }

    if (!copy_2d_sync_stream(A, ldA, A_dev.data(), m, m, k, cudaMemcpyDeviceToHost, s) ||
        !cuda_ok(cudaStreamSynchronize(s))) {
        sync_and_clear(s);
        return false;
    }
    return true;
}

bool gram_upper_f32_host(
    int n, int k, const float* A, int ldA, const float* C, int ldC, float* B_out, int ldB)
{
    if (!is_active() || n <= 0 || k <= 0 || !A || !C || !B_out || ldA < n || ldC < n || ldB < k) {
        return false;
    }
    GpuContext& c = ctx();
    std::lock_guard<std::mutex> lk(c.dense_mu);
    if (!ensure_blas_handle(c)) return false;

    const size_t avail = current_avail_vram_bytes();
    const size_t b_elems = static_cast<size_t>(k) * static_cast<size_t>(k);
    const size_t b_bytes = b_elems * sizeof(float);
    if (avail <= b_bytes) return false;

    const size_t row_bytes = static_cast<size_t>(k) * 2ULL * sizeof(float);
    const int rb = compute_row_tile_size(n, row_bytes, avail - b_bytes, /*cap_rows=*/32768);
    if (rb <= 0) return false;

    DeviceBuffer<float> B_dev, A_dev, C_dev;
    const size_t tile_elems = static_cast<size_t>(rb) * static_cast<size_t>(k);
    if (!B_dev.try_allocate(b_elems) || !A_dev.try_allocate(tile_elems) || !C_dev.try_allocate(tile_elems)) {
        return false;
    }

    cudaStream_t s = c.default_stream;
    const float one = 1.0f;
    const float zero = 0.0f;
    for (int r0 = 0; r0 < n; r0 += rb) {
        const int cur_rb = std::min(rb, n - r0);
        if (!copy_2d_sync_stream(A_dev.data(), cur_rb, A + r0, ldA, cur_rb, k, cudaMemcpyHostToDevice, s) ||
            !copy_2d_sync_stream(C_dev.data(), cur_rb, C + r0, ldC, cur_rb, k, cudaMemcpyHostToDevice, s)) {
            sync_and_clear(s);
            return false;
        }
        const float beta = (r0 == 0) ? zero : one;
        if (cublasSgemm(c.blas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                        k, k, cur_rb, &one,
                        A_dev.data(), cur_rb, C_dev.data(), cur_rb,
                        &beta, B_dev.data(), k) != CUBLAS_STATUS_SUCCESS) {
            sync_and_clear(s);
            return false;
        }
    }

    if (!copy_2d_sync_stream(B_out, ldB, B_dev.data(), k, k, k, cudaMemcpyDeviceToHost, s) ||
        !cuda_ok(cudaStreamSynchronize(s))) {
        sync_and_clear(s);
        return false;
    }
    return true;
}

bool syevd_upper_f32_host(int k, float* B_in_Z_out, int ldBZ, float* w_asc_out) {
    return syevd_upper_impl<float>(k, B_in_Z_out, ldBZ, w_asc_out);
}

bool syevd_upper_f64_host(int k, double* B_in_Z_out, int ldBZ, double* w_asc_out) {
    return syevd_upper_impl<double>(k, B_in_Z_out, ldBZ, w_asc_out);
}

bool rotate_basis_f32_host(
    int n, int k_ext, int k_target,
    float* Q, int ldQ, const float* Z, int ldZ,
    int* completed_rows)
{
    if (completed_rows) *completed_rows = 0;
    if (!is_active() || n <= 0 || k_ext <= 0 || k_target <= 0 ||
        !Q || !Z || ldQ < n || ldZ < k_ext) {
        return false;
    }

    GpuContext& c = ctx();
    std::lock_guard<std::mutex> lk(c.dense_mu);
    if (!ensure_blas_handle(c)) return false;

    const size_t avail = current_avail_vram_bytes();
    const size_t z_elems = static_cast<size_t>(k_ext) * static_cast<size_t>(k_target);
    const size_t z_bytes = z_elems * sizeof(float);
    if (avail <= z_bytes) return false;

    const size_t row_bytes = (static_cast<size_t>(k_ext) + static_cast<size_t>(k_target)) * sizeof(float);
    const int rb = compute_row_tile_size(n, row_bytes, avail - z_bytes, /*cap_rows=*/32768);
    if (rb <= 0) return false;

    DeviceBuffer<float> Z_dev, Q_in_dev, Q_out_dev;
    if (!Z_dev.try_allocate(z_elems) ||
        !Q_in_dev.try_allocate(static_cast<size_t>(rb) * static_cast<size_t>(k_ext)) ||
        !Q_out_dev.try_allocate(static_cast<size_t>(rb) * static_cast<size_t>(k_target))) {
        return false;
    }

    cudaStream_t s = c.default_stream;
    if (!copy_2d_sync_stream(Z_dev.data(), k_ext, Z, ldZ, k_ext, k_target, cudaMemcpyHostToDevice, s)) {
        sync_and_clear(s);
        return false;
    }

    const float one = 1.0f;
    const float zero = 0.0f;
    for (int r0 = 0; r0 < n; r0 += rb) {
        const int cur_rb = std::min(rb, n - r0);
        if (!copy_2d_sync_stream(Q_in_dev.data(), cur_rb, Q + r0, ldQ, cur_rb, k_ext, cudaMemcpyHostToDevice, s) ||
            cublasSgemm(c.blas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        cur_rb, k_target, k_ext, &one,
                        Q_in_dev.data(), cur_rb, Z_dev.data(), k_ext,
                        &zero, Q_out_dev.data(), cur_rb) != CUBLAS_STATUS_SUCCESS ||
            !cuda_ok(cudaStreamSynchronize(s))) {
            sync_and_clear(s);
            return false;
        }
        if (!copy_2d_sync_stream(Q + r0, ldQ, Q_out_dev.data(), cur_rb, cur_rb, k_target, cudaMemcpyDeviceToHost, s) ||
            !cuda_ok(cudaStreamSynchronize(s))) {
            sync_and_clear(s);
            return false;
        }
        if (completed_rows) *completed_rows = r0 + cur_rb;
    }
    return true;
}

bool gemm_f32_colmajor_host(
    char transA, char transB,
    int m, int n, int k,
    float alpha,
    const float* A, int ldA,
    const float* B, int ldB,
    float beta,
    float* C, int ldC)
{
    if (m <= 0 || n <= 0 || k <= 0) return true;
    const bool tA = (transA == 'T' || transA == 't');
    const bool tB = (transB == 'T' || transB == 't');
    if (tB || !is_active() || !A || !B || !C || ldC < m) return false;

    const int a_min_ld = tA ? k : m;
    if (ldA < a_min_ld || ldB < k) return false;

    GpuContext& c = ctx();
    std::lock_guard<std::mutex> lk(c.dense_mu);
    if (!ensure_blas_handle(c)) return false;

    const size_t avail = current_avail_vram_bytes();
    cudaStream_t s = c.default_stream;

    if (tA) {
        // C(m x n) = alpha * A(k x m)^T * B(k x n) + beta * C(m x n), k-tiled.
        const size_t c_elems = static_cast<size_t>(m) * static_cast<size_t>(n);
        const size_t c_bytes = c_elems * sizeof(float);
        if (avail <= c_bytes) return false;

        const size_t k_row_bytes = (static_cast<size_t>(m) + static_cast<size_t>(n)) * sizeof(float);
        const int kb = compute_row_tile_size(k, k_row_bytes, avail - c_bytes, /*cap_rows=*/32768);
        if (kb <= 0) return false;

        DeviceBuffer<float> C_dev, A_dev, B_dev;
        if (!C_dev.try_allocate(c_elems) ||
            !A_dev.try_allocate(static_cast<size_t>(kb) * static_cast<size_t>(m)) ||
            !B_dev.try_allocate(static_cast<size_t>(kb) * static_cast<size_t>(n))) {
            return false;
        }
        if (beta != 0.0f &&
            !copy_2d_sync_stream(C_dev.data(), m, C, ldC, m, n, cudaMemcpyHostToDevice, s)) {
            sync_and_clear(s);
            return false;
        }
        const float one = 1.0f;
        for (int k0 = 0; k0 < k; k0 += kb) {
            const int cur_kb = std::min(kb, k - k0);
            if (!copy_2d_sync_stream(A_dev.data(), cur_kb, A + k0, ldA, cur_kb, m, cudaMemcpyHostToDevice, s) ||
                !copy_2d_sync_stream(B_dev.data(), cur_kb, B + k0, ldB, cur_kb, n, cudaMemcpyHostToDevice, s)) {
                sync_and_clear(s);
                return false;
            }
            const float cur_beta = (k0 == 0) ? beta : one;
            if (cublasSgemm(c.blas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                            m, n, cur_kb, &alpha,
                            A_dev.data(), cur_kb, B_dev.data(), cur_kb,
                            &cur_beta, C_dev.data(), m) != CUBLAS_STATUS_SUCCESS) {
                sync_and_clear(s);
                return false;
            }
        }
        if (!copy_2d_sync_stream(C, ldC, C_dev.data(), m, m, n, cudaMemcpyDeviceToHost, s) ||
            !cuda_ok(cudaStreamSynchronize(s))) {
            sync_and_clear(s);
            return false;
        }
        return true;
    }

    // NN: C(m x n) = alpha * A(m x k) * B(k x n) + beta * C(m x n), m-tiled.
    const size_t b_elems = static_cast<size_t>(k) * static_cast<size_t>(n);
    const size_t b_bytes = b_elems * sizeof(float);
    if (avail <= b_bytes) return false;

    const size_t m_row_bytes = (static_cast<size_t>(k) + static_cast<size_t>(n)) * sizeof(float);
    const int mb = compute_row_tile_size(m, m_row_bytes, avail - b_bytes, /*cap_rows=*/32768);
    if (mb <= 0) return false;

    DeviceBuffer<float> B_dev, A_dev, C_dev;
    if (!B_dev.try_allocate(b_elems) ||
        !A_dev.try_allocate(static_cast<size_t>(mb) * static_cast<size_t>(k)) ||
        !C_dev.try_allocate(static_cast<size_t>(mb) * static_cast<size_t>(n))) {
        return false;
    }
    if (!copy_2d_sync_stream(B_dev.data(), k, B, ldB, k, n, cudaMemcpyHostToDevice, s)) {
        sync_and_clear(s);
        return false;
    }
    for (int r0 = 0; r0 < m; r0 += mb) {
        const int cur_mb = std::min(mb, m - r0);
        if (!copy_2d_sync_stream(A_dev.data(), cur_mb, A + r0, ldA, cur_mb, k, cudaMemcpyHostToDevice, s)) {
            sync_and_clear(s);
            return false;
        }
        if (beta != 0.0f &&
            !copy_2d_sync_stream(C_dev.data(), cur_mb, C + r0, ldC, cur_mb, n, cudaMemcpyHostToDevice, s)) {
            sync_and_clear(s);
            return false;
        }
        if (cublasSgemm(c.blas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        cur_mb, n, k, &alpha,
                        A_dev.data(), cur_mb, B_dev.data(), k,
                        &beta, C_dev.data(), cur_mb) != CUBLAS_STATUS_SUCCESS ||
            !copy_2d_sync_stream(C + r0, ldC, C_dev.data(), cur_mb, cur_mb, n, cudaMemcpyDeviceToHost, s) ||
            !cuda_ok(cudaStreamSynchronize(s))) {
            sync_and_clear(s);
            return false;
        }
    }
    return true;
}

void bench_int8_heuristics() {
    GpuContext& c = ctx();
    if (!c.info.active || !c.info.int8_imma || !c.lt_handle) {
        std::cout << "[SKIP] bench_int8_heuristics: GPU INT8 IMMA is not active.\n";
        return;
    }

    struct ShapeSpec {
        const char* label;
        int M;
        int N;
        int K;
    };
    const ShapeSpec shapes[] = {
        {"Stage1_H4096_K4096",  75008,  4096,   4096},
        {"Stage1_H4096_K16384", 75008,  4096,  16384},
        {"Stage1_H8192_K8192",  75008,  8192,   8192},
        {"Stage1_H8192_K16304", 75008,  8192,  16304},
        {"Stage1_H8192_K16320", 75008,  8192,  16320},
        {"Stage1_H8192_K16384", 75008,  8192,  16384},
        {"Stage4_B17408",        6672, 17408, 150000},
        {"Stage4_B17408_pad64",  6672, 17408, 150016},
        {"Stage4_B34816",        6672, 34816, 150000},
    };
    const size_t ws_caps[] = {32ULL << 20, 128ULL << 20};

    DeviceBuffer<uint8_t> ws_dev;
    if (!ws_dev.try_allocate(128ULL << 20)) {
        std::cout << "[WARN] bench_int8_heuristics: failed to allocate 128 MiB workspace.\n";
    }
    DeviceBuffer<int8_t> a_dev, b_dev;
    DeviceBuffer<int32_t> c_dev;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (!cuda_ok(cudaEventCreate(&ev0)) || !cuda_ok(cudaEventCreate(&ev1))) {
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        std::cout << "[FAIL] bench_int8_heuristics: cudaEventCreate failed.\n";
        return;
    }
    cudaStream_t s = c.default_stream;

    std::cout << "=== INT8 cuBLASLt Heuristic Benchmark (" << c.info.name << ") ===\n";
    for (const auto& sp : shapes) {
        const size_t need_a = static_cast<size_t>(sp.K) * sp.M;
        const size_t need_b = static_cast<size_t>(sp.K) * sp.N;
        const size_t need_c = static_cast<size_t>(sp.M) * sp.N;
        if (need_a + need_b + need_c * sizeof(int32_t) > current_avail_vram_bytes() ||
            !a_dev.try_allocate(need_a) || !b_dev.try_allocate(need_b) || !c_dev.try_allocate(need_c)) {
            std::cout << "  " << sp.label << ": skipped (insufficient VRAM)\n";
            continue;
        }
        cudaMemsetAsync(a_dev.data(), 0, need_a, s);
        cudaMemsetAsync(b_dev.data(), 0, need_b, s);
        cudaMemsetAsync(c_dev.data(), 0, need_c * sizeof(int32_t), s);
        cudaStreamSynchronize(s);

        cublasLtMatmulDesc_t op_desc = nullptr;
        cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
        const cublasOperation_t op_a = CUBLAS_OP_T;
        const cublasOperation_t op_b = CUBLAS_OP_N;
        if (cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32I, CUDA_R_32I) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&la, CUDA_R_8I, sp.K, sp.M, sp.K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&lb, CUDA_R_8I, sp.K, sp.N, sp.K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&lc, CUDA_R_32I, sp.M, sp.N, sp.M) != CUBLAS_STATUS_SUCCESS) {
            if (lc) cublasLtMatrixLayoutDestroy(lc);
            if (lb) cublasLtMatrixLayoutDestroy(lb);
            if (la) cublasLtMatrixLayoutDestroy(la);
            if (op_desc) cublasLtMatmulDescDestroy(op_desc);
            std::cout << "  " << sp.label << ": descriptor creation failed\n";
            continue;
        }

        const int32_t alpha = 1, beta = 1;
        const double ops = 2.0 * static_cast<double>(sp.M) * static_cast<double>(sp.N) * static_cast<double>(sp.K);

        for (const size_t ws_cap : ws_caps) {
            const size_t eff_cap = std::min(ws_cap, ws_dev.size());
            cublasLtMatmulPreference_t pref = nullptr;
            if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) continue;
            cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &eff_cap, sizeof(eff_cap));
            constexpr int kMaxCand = 16;
            cublasLtMatmulHeuristicResult_t results[kMaxCand]{};
            int returned = 0;
            const cublasStatus_t h_st = cublasLtMatmulAlgoGetHeuristic(
                c.lt_handle, op_desc, la, lb, lc, lc, pref, kMaxCand, results, &returned);
            cublasLtMatmulPreferenceDestroy(pref);
            if (h_st != CUBLAS_STATUS_SUCCESS || returned <= 0) {
                std::cout << "  " << sp.label << " (ws=" << (eff_cap >> 20) << "MiB): 0 algorithms\n";
                continue;
            }

            double r0_tops = 0.0;
            double best_tops = 0.0;
            int best_idx = -1;
            size_t best_ws = 0;
            const int n_eval = std::min(returned, 8);
            for (int idx = 0; idx < n_eval; ++idx) {
                if (results[idx].state != CUBLAS_STATUS_SUCCESS || results[idx].workspaceSize > eff_cap) continue;
                void* wp = (results[idx].workspaceSize > 0) ? ws_dev.data() : nullptr;
                const cublasStatus_t w_st = cublasLtMatmul(
                    c.lt_handle, op_desc, &alpha, a_dev.data(), la, b_dev.data(), lb,
                    &beta, c_dev.data(), lc, c_dev.data(), lc, &results[idx].algo,
                    wp, results[idx].workspaceSize, s);
                if (w_st != CUBLAS_STATUS_SUCCESS || !cuda_ok(cudaStreamSynchronize(s))) continue;

                constexpr int kIters = 5;
                cudaEventRecord(ev0, s);
                bool run_ok = true;
                for (int it = 0; it < kIters; ++it) {
                    if (cublasLtMatmul(
                            c.lt_handle, op_desc, &alpha, a_dev.data(), la, b_dev.data(), lb,
                            &beta, c_dev.data(), lc, c_dev.data(), lc, &results[idx].algo,
                            wp, results[idx].workspaceSize, s) != CUBLAS_STATUS_SUCCESS) {
                        run_ok = false;
                        break;
                    }
                }
                cudaEventRecord(ev1, s);
                cudaEventSynchronize(ev1);
                float ms_total = 0.0f;
                if (!run_ok || cudaEventElapsedTime(&ms_total, ev0, ev1) != cudaSuccess || ms_total <= 0.0f) {
                    clear_cuda_sticky_error();
                    continue;
                }
                const double ms_avg = static_cast<double>(ms_total) / kIters;
                const double tops = ops / (ms_avg * 1e9);
                if (idx == 0) r0_tops = tops;
                if (tops > best_tops) {
                    best_tops = tops;
                    best_idx = idx;
                    best_ws = results[idx].workspaceSize;
                }
            }
            const double speedup = (r0_tops > 0.0) ? (best_tops / r0_tops) : 1.0;
            std::cout << std::format(
                "  {:<20s} ws={:3}MiB returned={:2d}: r0={:6.1f} TOPS, best[{}]={:6.1f} TOPS (ws={:5.1f}MiB, {:.2f}x)\n",
                sp.label, eff_cap >> 20, returned, r0_tops, best_idx, best_tops,
                static_cast<double>(best_ws) / (1024.0 * 1024.0), speedup);
        }

        cublasLtMatrixLayoutDestroy(lc);
        cublasLtMatrixLayoutDestroy(lb);
        cublasLtMatrixLayoutDestroy(la);
        cublasLtMatmulDescDestroy(op_desc);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
}

#else  // !GCTA_USE_CUDA

bool gemm_s8s8s32_tn_dev(int, int, int, const int8_t*, int, const int8_t*, int, int32_t, int32_t*, int, void*) { return false; }
bool gemm_u8s8s32_kmajor_nt_host(int, int, int, const int8_t*, int, const int8_t*, int32_t*, int, int32_t) { return false; }
bool gemm_u8s8s32_kmajor_nt_rowmajor_host(int, int, int, const int8_t*, int, const int8_t*, int32_t*, int, int32_t) { return false; }
bool gemm_s8s8s32_colmajor_nn_host(int, int, int, const int8_t*, int, const int8_t*, int, int32_t*, int, int32_t) { return false; }
bool gemm_fp16_colmajor_host(char, char, int, int, int, float, const uint16_t*, int, const uint16_t*, int, float, float*, int) { return false; }
bool gemm_f32_colmajor_host(char, char, int, int, int, float, const float*, int, const float*, int, float, float*, int) { return false; }
ScopedHostPin::ScopedHostPin(void*, size_t) noexcept {}
ScopedHostPin::~ScopedHostPin() noexcept = default;

struct GrmInt8GpuSession::Impl {};
GrmInt8GpuSession::GrmInt8GpuSession() = default;
GrmInt8GpuSession::~GrmInt8GpuSession() = default;
GrmInt8GpuSession::GrmInt8GpuSession(GrmInt8GpuSession&&) noexcept = default;
GrmInt8GpuSession& GrmInt8GpuSession::operator=(GrmInt8GpuSession&&) noexcept = default;
void GrmInt8GpuSession::release() noexcept {}
bool GrmInt8GpuSession::begin_tile(size_t, int, int) { return false; }
bool GrmInt8GpuSession::ensure_block_mode(size_t, size_t, size_t) { return false; }
bool GrmInt8GpuSession::has_resident_c() const noexcept { return false; }
bool GrmInt8GpuSession::wait_next_host_slot() noexcept { return true; }
std::string GrmInt8GpuSession::last_error() const { return {}; }
bool GrmInt8GpuSession::accumulate_block_i32(int, int, int, const int8_t*, int, int, int, bool, bool, int, int32_t, const std::vector<size_t>&, const std::vector<int>&, bool) { return false; }
bool GrmInt8GpuSession::upload_block_kmajor(int, int, int, const int8_t*) { return false; }
bool GrmInt8GpuSession::compute_f64_strip_gemm(int, int, int, int, int, int, int32_t*, int, bool) { return false; }
bool GrmInt8GpuSession::compute_f64_diag_syrk_lower(int, int, int, int, int32_t*, int, int, bool) { return false; }
bool GrmInt8GpuSession::download_c_i32(int32_t*, size_t) { return false; }

struct SymmTileExecutor::Impl {};
SymmTileExecutor::SymmTileExecutor() = default;
SymmTileExecutor::~SymmTileExecutor() = default;
SymmTileExecutor::SymmTileExecutor(SymmTileExecutor&&) noexcept = default;
SymmTileExecutor& SymmTileExecutor::operator=(SymmTileExecutor&&) noexcept = default;
int SymmTileExecutor::init(ElemMode, int, int, size_t) { return 0; }
int SymmTileExecutor::panel_cols() const noexcept { return 0; }
bool SymmTileExecutor::begin_panel(int, int, const float*, int, const uint16_t*) { return false; }
void* SymmTileExecutor::acquire_tile_host_slot(int) { return nullptr; }
bool SymmTileExecutor::submit_offdiag_tile(int, int, int, int, int, int, bool) { return false; }
bool SymmTileExecutor::submit_diag_tile(int, int, int, int) { return false; }
bool SymmTileExecutor::finish_panel(int, int, float*, int) { return false; }
void SymmTileExecutor::release() noexcept {}

struct WoodburyGpuCache::Impl {};
WoodburyGpuCache::WoodburyGpuCache() = default;
WoodburyGpuCache::~WoodburyGpuCache() = default;
bool WoodburyGpuCache::valid() const noexcept { return false; }
bool WoodburyGpuCache::has_lo_refine() const noexcept { return false; }
size_t WoodburyGpuCache::vram_bytes() const noexcept { return 0; }
size_t WoodburyGpuCache::host_fallback_bytes() const noexcept { return 0; }
size_t WoodburyGpuCache::max_tile_q_rows() const noexcept { return 0; }
bool WoodburyGpuCache::build(const QuantizedWoodburyUk&, bool) { return false; }
bool WoodburyGpuCache::project_snp_block(int, const int8_t*, int, const TileReadyCallback&) { return false; }
bool WoodburyGpuCache::refine_candidates_batch(int, const int8_t*, int, const RefineTileCallback&) { return false; }
bool WoodburyGpuCache::begin_async_pipeline(int, int) { return false; }
void WoodburyGpuCache::end_async_pipeline() noexcept {}
bool WoodburyGpuCache::wait_async_h2d_slot(int) noexcept { return false; }
bool WoodburyGpuCache::submit_async_h2d(int, int, const int8_t*, int) noexcept { return false; }
bool WoodburyGpuCache::launch_async_gemms(int) noexcept { return false; }
bool WoodburyGpuCache::finish_async_gemms(int, const TileReadyCallback&) { return false; }
std::shared_ptr<WoodburyGpuCache> create_woodbury_gpu_cache(const QuantizedWoodburyUk&, bool) { return nullptr; }

struct CholeskyQrGpuSession::Impl {};
CholeskyQrGpuSession::CholeskyQrGpuSession() = default;
CholeskyQrGpuSession::~CholeskyQrGpuSession() = default;
CholeskyQrGpuSession::CholeskyQrGpuSession(CholeskyQrGpuSession&&) noexcept = default;
CholeskyQrGpuSession& CholeskyQrGpuSession::operator=(CholeskyQrGpuSession&&) noexcept = default;
bool CholeskyQrGpuSession::begin(int, int, const float*, int) { return false; }
bool CholeskyQrGpuSession::is_resident() const noexcept { return false; }
bool CholeskyQrGpuSession::compute_gram_lower(const float*, int, float*, int) { return false; }
int CholeskyQrGpuSession::try_spotrf_and_apply_resident(int*) { return -1; }
bool CholeskyQrGpuSession::apply_inv_chol_right(const float*, int, float*, int, int* completed_rows) {
    if (completed_rows) *completed_rows = 0;
    return false;
}
bool CholeskyQrGpuSession::finish(float*, int) { return false; }
void CholeskyQrGpuSession::release() noexcept {}

bool syrk_lower_tn_f32_host(int, int, const float*, int, float*, int) { return false; }
bool dpotrf_lower_f64_host(int, double*, int, int*) { return false; }
bool qr_thin_q_f32_host(int, int, float*, int) { return false; }
bool gram_upper_f32_host(int, int, const float*, int, const float*, int, float*, int) { return false; }
bool syevd_upper_f32_host(int, float*, int, float*) { return false; }
bool syevd_upper_f64_host(int, double*, int, double*) { return false; }
bool rotate_basis_f32_host(int, int, int, float*, int, const float*, int, int* completed_rows) {
    if (completed_rows) *completed_rows = 0;
    return false;
}

void bench_int8_heuristics() {
    std::cout << "[SKIP] bench_int8_heuristics requires a CUDA build.\n";
}

#endif  // GCTA_USE_CUDA

}  // namespace gcta_gpu
