#ifndef GCTA_GPU_CUBLASLT_HPP
#define GCTA_GPU_CUBLASLT_HPP

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct QuantizedWoodburyUk;

namespace gcta_gpu {

enum class GpuMode : uint8_t { Auto = 0, ForceOn = 1, Off = 2 };

struct GpuInitOptions {
    GpuMode mode = GpuMode::Auto;
    int device_id = 0;
    double vram_limit_gb = 0.0;  // 0 = auto from cudaMemGetInfo
};

struct GpuDeviceInfo {
    bool compiled_with_cuda = false;
    bool active = false;
    bool int8_imma = false;
    bool fp16_hmma = false;
    bool fast_fp64 = false;
    int device_id = -1;
    int sm_major = 0;
    int sm_minor = 0;
    int multi_processor_count = 0;
    size_t total_vram_bytes = 0;
    size_t free_vram_bytes = 0;
    size_t usable_vram_bytes = 0;
    std::string name;
};

#ifdef GCTA_USE_CUDA
namespace detail {
inline bool g_gpu_active = false;
inline bool g_gpu_int8_imma = false;
inline bool g_gpu_fp16_hmma = false;
inline bool g_gpu_fast_fp64 = false;
inline size_t g_usable_vram_bytes = 0;
}  // namespace detail

void init(const GpuInitOptions& opts);
void shutdown() noexcept;
const GpuDeviceInfo& device_info() noexcept;
std::string device_summary_string();

inline bool is_active() noexcept { return detail::g_gpu_active; }
inline bool has_int8_imma() noexcept { return detail::g_gpu_int8_imma; }
inline bool has_fp16_hmma() noexcept { return detail::g_gpu_fp16_hmma; }
inline bool has_fast_fp64() noexcept { return detail::g_gpu_fast_fp64; }
inline size_t usable_vram_bytes() noexcept { return detail::g_usable_vram_bytes; }
#else
inline void init(const GpuInitOptions& opts) {
    if (opts.mode == GpuMode::ForceOn) {
        throw std::runtime_error(
            "--gpu requested, but this GCTAg binary was built without CUDA support "
            "(reconfigure CMake with -DGCTA_USE_CUDA=ON).");
    }
}
inline void shutdown() noexcept {}
inline const GpuDeviceInfo& device_info() noexcept {
    static const GpuDeviceInfo empty{};
    return empty;
}
inline std::string device_summary_string() { return "disabled (CPU build)"; }
inline bool is_active() noexcept { return false; }
inline bool has_int8_imma() noexcept { return false; }
inline bool has_fp16_hmma() noexcept { return false; }
inline bool has_fast_fp64() noexcept { return false; }
inline size_t usable_vram_bytes() noexcept { return 0; }
#endif

// C(M x N, ldc, col-major int32) = A_kn^T * B_kn + beta * C
bool gemm_s8s8s32_tn_dev(
    int M, int N, int K,
    const int8_t* A_kn_dev, int lda,
    const int8_t* B_kn_dev, int ldb,
    int32_t beta,
    int32_t* C_col_dev, int ldc,
    void* cuda_stream = nullptr);

bool gemm_u8s8s32_kmajor_nt_host(
    int rows, int cols, int K,
    const int8_t* A_kmajor, int ldK,
    const int8_t* B_kmajor,
    int32_t* C_col, int ldc,
    int32_t beta);

bool gemm_u8s8s32_kmajor_nt_rowmajor_host(
    int rows, int cols, int K,
    const int8_t* A_kmajor, int ldK,
    const int8_t* B_kmajor,
    int32_t* C_row, int ldc,
    int32_t beta);

bool gemm_s8s8s32_colmajor_nn_host(
    int rows, int cols, int K,
    const int8_t* A_col, int lda,
    const int8_t* B_col, int ldb,
    int32_t* C_col, int ldc,
    int32_t beta);

bool gemm_fp16_colmajor_host(
    char transA, char transB,
    int m, int n, int k,
    float alpha,
    const uint16_t* A_fp16, int lda,
    const uint16_t* B_fp16, int ldb,
    float beta,
    float* C_f32, int ldc);

bool gemm_f32_colmajor_host(
    char transA, char transB,
    int m, int n, int k,
    float alpha,
    const float* A, int ldA,
    const float* B, int ldB,
    float beta,
    float* C, int ldC);

class ScopedHostPin {
public:
    ScopedHostPin(void* ptr, size_t bytes) noexcept;
    ~ScopedHostPin() noexcept;
    ScopedHostPin(const ScopedHostPin&) = delete;
    ScopedHostPin& operator=(const ScopedHostPin&) = delete;
    bool pinned() const noexcept { return pinned_; }

private:
    void* ptr_ = nullptr;
    bool pinned_ = false;
};

// Stage 1: VRAM-resident GRM INT8 session (used by GrmBedInt8.cpp)
class GrmInt8GpuSession {
public:
    GrmInt8GpuSession();
    ~GrmInt8GpuSession();
    GrmInt8GpuSession(const GrmInt8GpuSession&) = delete;
    GrmInt8GpuSession& operator=(const GrmInt8GpuSession&) = delete;
    GrmInt8GpuSession(GrmInt8GpuSession&&) noexcept;
    GrmInt8GpuSession& operator=(GrmInt8GpuSession&&) noexcept;

    void release() noexcept;
    bool begin_tile(size_t c_i32_elems, int decode_rows, int max_ldK);
    bool ensure_block_mode(size_t max_tile_elems, size_t max_kmajor_elems, size_t max_strip_elems);
    bool has_resident_c() const noexcept;
    bool wait_next_host_slot() noexcept;
    std::string last_error() const;

    bool accumulate_block_i32(
        int K, int decode_rows, int ldK, const int8_t* kmajor_base,
        int tile_rs, int tile_rows, int strip_rows, bool is_rowmajor,
        bool fused_diag, int diag_block, int32_t beta,
        const std::vector<size_t>& strip_elem_offsets, const std::vector<int>& strip_lds,
        bool async_host_return = false);

    bool upload_block_kmajor(int K, int decode_rows, int ldK, const int8_t* kmajor_base);
    bool compute_f64_strip_gemm(
        int global_r0, int c0, int rows, int cols, int K, int ldK,
        int32_t* host_c, int ldc, bool row_major = false);
    bool compute_f64_diag_syrk_lower(
        int global_r0, int rows, int K, int ldK,
        int32_t* host_c, int ldc, int diag_block, bool row_major = false);
    bool download_c_i32(int32_t* host_slab, size_t elems);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Stages 2 & 3: Double-buffered FP16 / FP32 symmetric matvec executor
class SymmTileExecutor {
public:
    enum class ElemMode : uint8_t { Fp16 = 0, Fp32 = 1 };

    SymmTileExecutor();
    ~SymmTileExecutor();
    SymmTileExecutor(const SymmTileExecutor&) = delete;
    SymmTileExecutor& operator=(const SymmTileExecutor&) = delete;
    SymmTileExecutor(SymmTileExecutor&&) noexcept;
    SymmTileExecutor& operator=(SymmTileExecutor&&) noexcept;

    int init(ElemMode mode, int n, int cols, size_t max_tile_elems);
    int panel_cols() const noexcept;
    bool begin_panel(int c0, int cur_cols, const float* X_f32, int ldX, const uint16_t* X_fp16_pre);
    void* acquire_tile_host_slot(int slot);
    bool submit_offdiag_tile(int slot, int t_rows, int t_cols, int ldT,
                             int rs, int cs, bool t_is_transposed_for_rs);
    bool submit_diag_tile(int slot, int dim, int ldD, int rs);
    bool finish_panel(int c0, int cur_cols, float* Y_host, int ldY);
    void release() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Stage 4: Woodbury INT8 MLMA GPU cache (attached to QuantizedWoodburyUk)
class WoodburyGpuCache {
public:
    WoodburyGpuCache();
    ~WoodburyGpuCache();
    WoodburyGpuCache(const WoodburyGpuCache&) = delete;
    WoodburyGpuCache& operator=(const WoodburyGpuCache&) = delete;

    bool valid() const noexcept;
    bool has_lo_refine() const noexcept;
    size_t vram_bytes() const noexcept;
    size_t host_fallback_bytes() const noexcept;
    size_t max_tile_q_rows() const noexcept;

    bool build(const QuantizedWoodburyUk& q_uk, bool include_lo_refine);

    using TileReadyCallback = std::function<void(size_t tile_idx, const int32_t* P_host, int ldP)>;
    bool project_snp_block(int cols, const int8_t* G_sub, int ldG, const TileReadyCallback& on_tile_ready);

    using RefineTileCallback = std::function<void(size_t tile_idx, const int32_t* P_hi, const int32_t* P_lo, int ldP)>;
    bool refine_candidates_batch(int cols, const int8_t* G_sub, int ldG, const RefineTileCallback& on_tile_ready);

    bool begin_async_pipeline(int max_cols, int ldG);
    void end_async_pipeline() noexcept;
    bool wait_async_h2d_slot(int slot) noexcept;
    bool submit_async_h2d(int slot, int cols, const int8_t* G_sub, int ldG) noexcept;
    bool launch_async_gemms(int slot) noexcept;
    bool finish_async_gemms(int slot, const TileReadyCallback& on_tile_ready);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::shared_ptr<WoodburyGpuCache> create_woodbury_gpu_cache(
    const QuantizedWoodburyUk& q_uk, bool include_lo_refine);

// Stage 3: Dense FP32 / FP64 linear algebra offload for rSVD (Cholesky-QR, Gram, syevd, rotate).
class CholeskyQrGpuSession {
public:
    CholeskyQrGpuSession();
    ~CholeskyQrGpuSession();
    CholeskyQrGpuSession(const CholeskyQrGpuSession&) = delete;
    CholeskyQrGpuSession& operator=(const CholeskyQrGpuSession&) = delete;
    CholeskyQrGpuSession(CholeskyQrGpuSession&&) noexcept;
    CholeskyQrGpuSession& operator=(CholeskyQrGpuSession&&) noexcept;

    bool begin(int m, int k, const float* Y_host, int ldY);
    bool is_resident() const noexcept;
    bool compute_gram_lower(const float* Y_host, int ldY, float* G_f_host, int ldG);
    int try_spotrf_and_apply_resident(int* spotrf_info);
    bool apply_inv_chol_right(const float* L_f_host, int ldL, float* Y_host, int ldY,
                              int* completed_rows = nullptr);
    bool finish(float* Y_host, int ldY);
    void release() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

bool syrk_lower_tn_f32_host(int k, int m, const float* A, int ldA, float* G_lower, int ldG);
bool dpotrf_lower_f64_host(int k, double* G_lower, int ldG, int* lapack_info);
bool qr_thin_q_f32_host(int m, int k, float* A, int ldA);
bool gram_upper_f32_host(
    int n, int k, const float* A, int ldA, const float* C, int ldC, float* B_out, int ldB);
bool syevd_upper_f32_host(int k, float* B_in_Z_out, int ldBZ, float* w_asc_out);
bool syevd_upper_f64_host(int k, double* B_in_Z_out, int ldBZ, double* w_asc_out);
bool rotate_basis_f32_host(
    int n, int k_ext, int k_target,
    float* Q, int ldQ, const float* Z, int ldZ,
    int* completed_rows = nullptr);

void bench_int8_heuristics();

}  // namespace gcta_gpu

#endif  // GCTA_GPU_CUBLASLT_HPP
