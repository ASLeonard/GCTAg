/*
 * chunked_grm_matvec.hpp
 *
 * K @ X for a symmetric n x n matrix K, computed from lower-triangular tiles
 * read on demand, without ever materializing a dense n x n K in memory.
 * Companion to symmetric_eigendecomp.hpp: this produces the same `apply`
 * signature (X -> K@X) that build_randomized_sketch / power_iterate_and_project
 * / SpectraMatVecOp already consume.
 *
 * Also provides upper-triangular tiled dense symmetric matvec (`dense_upper_symm_f32`)
 * with optional AOCL-DLP BF16 GEMM acceleration for rSVD sketch/power passes while
 * keeping Rayleigh-Ritz passes in exact FP32.
 *
 * Layout & Tiling:
 *   - Row bands [rs, re) are decoupled from column tiles [cs, ce) (width <= col_tile)
 *     so disk-backed ChunkedGrmReader bounds its row-band cache strictly within its
 *     byte budget even at the bottom of an N = 500k-1M GRM.
 *   - Preferred fast-path tile layout is transposed column-major `tile_T` of shape
 *     (ce-cs) x (re-rs), so each GRM row is unpacked contiguously (eliminating
 *     16 KiB power-of-2 L1D/STLB stride scatter). On diagonal tiles (rs == cs),
 *     `tile_T` has its UPPER triangle populated.
 *   - For each row band [rs, re):
 *       * Off-diagonal column tiles cs = 0, col_tile, ... with ce = min(cs + col_tile, rs)
 *         lie strictly below the diagonal; one tile updates both Y[rs:re] and Y[cs:ce].
 *       * The square diagonal tile [rs, re) x [rs, re) covers all (r, c) with rs <= c <= r < re.
 */
#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>
#include <omp.h>

#include "cpu.h"
#include "gpu_cublaslt.hpp"
#include "mem.hpp"

namespace gcta_chunked {

inline constexpr int kDefaultColTile = 4096;

// Whether rSVD sketch/power passes should use 16-bit Tensor/VNNI GEMM by default.
// Enabled automatically when AOCL-DLP BF16 or CUDA FP16 Tensor Cores are active.
inline bool default_bf16_sketch() noexcept {
    return gcta_cpu_has_aocl_bf16_gemm() || gcta_gpu::has_fp16_hmma();
}

struct MatvecStats {
    double unpack_s = 0.0;
    double gemm_s = 0.0;
    uint64_t tiles = 0;
    uint64_t gemm_calls = 0;
};

// Optional RAII band-prefetch handle for double-buffered streaming sweeps.
class TileSweep {
public:
    virtual ~TileSweep() = default;
    virtual void acquire(int band_idx) = 0;
    virtual void release(int band_idx) = 0;
};

// Backward-compatible callable tile-reader descriptor.
// Supports legacy invocation `read_tile(rs, re, cs, ce)` (lower-triangle ColMajor),
// nullptr assignment, boolean test, and implicit construction from any matching
// callable, while also carrying fast-path hooks for contiguous transposed tiles
// (`read_T`), direct diagonal pread (`read_diagonal_fn`), bounded-byte row-band
// partitioning (`row_bands_fn`), double-buffered async band prefetch (`begin_sweep_fn`),
// and explicit cache release (`release_fn`).
template <typename MatrixT>
struct TileReaderBase {
    using LegacyFn = std::function<Eigen::Ref<const MatrixT>(int rs, int re, int cs, int ce)>;

    LegacyFn read_fn;
    LegacyFn read_T_fn;
    std::function<Eigen::VectorXd()> read_diagonal_fn;
    std::function<std::vector<int>(int max_rows_per_band)> row_bands_fn;
    std::function<std::unique_ptr<TileSweep>(const std::vector<int>& bands)> begin_sweep_fn;
    std::function<void()> release_fn;
    std::function<void(const Eigen::Ref<const MatrixT>& X,
                       MatrixT& Y,
                       double* trace_K_out,
                       double* trace_K2_out)> fused_symm_fn;
    std::function<void(const float* X_ptr, gcta_blas_int ldX,
                       const uint16_t* X_bf16_pre,
                       int cols,
                       float* Y_ptr, gcta_blas_int ldY,
                       bool use_bf16,
                       int band_rows, int col_chunk,
                       double* trace_K_out, double* trace_K2_out,
                       MatvecStats* stats)> large_k_symm_fn;
    int small_k_block_size = 0;
    int fused_max_k = 128;

    TileReaderBase() = default;
    TileReaderBase(std::nullptr_t) noexcept {}
    TileReaderBase(const TileReaderBase&) = default;
    TileReaderBase(TileReaderBase&&) noexcept = default;
    TileReaderBase& operator=(const TileReaderBase&) = default;
    TileReaderBase& operator=(TileReaderBase&&) noexcept = default;

    TileReaderBase& operator=(std::nullptr_t) noexcept {
        read_fn = nullptr;
        read_T_fn = nullptr;
        read_diagonal_fn = nullptr;
        row_bands_fn = nullptr;
        begin_sweep_fn = nullptr;
        release_fn = nullptr;
        fused_symm_fn = nullptr;
        large_k_symm_fn = nullptr;
        small_k_block_size = 0;
        fused_max_k = 128;
        return *this;
    }

    template <typename Fn,
              typename Decay = std::decay_t<Fn>,
              std::enable_if_t<!std::is_same_v<Decay, TileReaderBase> &&
                               !std::is_same_v<Decay, std::nullptr_t> &&
                               std::is_invocable_r_v<Eigen::Ref<const MatrixT>, Fn&, int, int, int, int>,
                               int> = 0>
    TileReaderBase(Fn&& fn) : read_fn(std::forward<Fn>(fn)) {}

    template <typename Fn,
              typename Decay = std::decay_t<Fn>,
              std::enable_if_t<!std::is_same_v<Decay, TileReaderBase> &&
                               !std::is_same_v<Decay, std::nullptr_t> &&
                               std::is_invocable_r_v<Eigen::Ref<const MatrixT>, Fn&, int, int, int, int>,
                               int> = 0>
    TileReaderBase& operator=(Fn&& fn) {
        *this = nullptr;
        read_fn = std::forward<Fn>(fn);
        return *this;
    }

    explicit operator bool() const noexcept {
        return static_cast<bool>(read_fn) || static_cast<bool>(read_T_fn);
    }

    Eigen::Ref<const MatrixT> operator()(int rs, int re, int cs, int ce) const {
        return read_fn(rs, re, cs, ce);
    }

    bool has_transposed() const noexcept {
        return static_cast<bool>(read_T_fn);
    }

    Eigen::Ref<const MatrixT> read_T(int rs, int re, int cs, int ce) const {
        return read_T_fn(rs, re, cs, ce);
    }

    std::vector<int> compute_row_bands(int n, int max_rows_per_band) const {
        const int step = std::max(1, max_rows_per_band);
        if (row_bands_fn) {
            return row_bands_fn(step);
        }
        std::vector<int> bands;
        bands.reserve(static_cast<size_t>((n + step - 1) / step) + 1);
        for (int s = 0; s < n; s += step) bands.push_back(s);
        bands.push_back(n);
        return bands;
    }

    std::unique_ptr<TileSweep> begin_sweep(const std::vector<int>& bands) const {
        if (begin_sweep_fn && bands.size() > 2) {
            return begin_sweep_fn(bands);
        }
        return nullptr;
    }

    void release() const {
        if (release_fn) release_fn();
    }
};

using TileReader    = TileReaderBase<Eigen::MatrixXd>;
using TileReaderF32 = TileReaderBase<Eigen::MatrixXf>;

struct BlockPartition {
    std::vector<int> starts;  // starts[i]..starts[i+1) is block i; starts.back() == n

    explicit BlockPartition(int n, int block_size) {
        const int step = std::max(1, block_size);
        for (int s = 0; s < n; s += step) starts.push_back(s);
        starts.push_back(n);
    }
    int num_blocks() const { return static_cast<int>(starts.size()) - 1; }
    int block_start(int i) const { return starts[i]; }
    int block_end(int i) const { return starts[i + 1]; }
};

// Solve for the column-tile / max-block width that fits a given memory budget.
// Preserves the dense-fallback trigger (returning `n` when the entire n x n matrix
// fits in budget_gb - reserved_gb - Y), while capping chunked tile width at
// kDefaultColTile (4096) so tile scratch stays L3-resident (~32-128 MB) and
// disk-backed row bands remain bounded by ChunkedGrmReader's byte budget.
inline int solve_chunk_rows(int n, double budget_gb, int k_ext, double reserved_gb = 0.0) {
    const double y_bytes = 8.0 * static_cast<double>(n) * static_cast<double>(k_ext);
    const double budget_bytes = std::max(0.0, budget_gb * 1e9 - reserved_gb * 1e9 - y_bytes);
    const double block_size_d = std::sqrt(budget_bytes / (2.0 * 8.0));
    const int raw_chunk = static_cast<int>(block_size_d);
    if (raw_chunk >= n) return n;
    return std::min({std::max(raw_chunk, 0), n, kDefaultColTile});
}

namespace detail {

template <typename Scalar>
inline void parallel_zero_colmajor(Scalar* ptr, gcta_blas_int ld, int rows, int cols) noexcept {
    if (rows <= 0 || cols <= 0 || ptr == nullptr) return;
    if (ld == rows) {
        const size_t total_bytes = static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(Scalar);
        char* const cptr = reinterpret_cast<char*>(ptr);
        if (total_bytes < (256ULL << 10)) {
            std::memset(cptr, 0, total_bytes);
            return;
        }
        #pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            const int nt  = omp_get_num_threads();
            const size_t lo = ((total_bytes * static_cast<size_t>(tid)) / static_cast<size_t>(nt)) & ~size_t(63);
            const size_t hi = (tid + 1 == nt)
                ? total_bytes
                : (((total_bytes * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt)) & ~size_t(63));
            if (hi > lo) {
                std::memset(cptr + lo, 0, hi - lo);
            }
        }
        return;
    }
    const size_t col_bytes = static_cast<size_t>(rows) * sizeof(Scalar);
    #pragma omp parallel for schedule(static) if (static_cast<size_t>(cols) * col_bytes >= (256ULL << 10))
    for (int j = 0; j < cols; ++j) {
        std::memset(ptr + static_cast<size_t>(j) * static_cast<size_t>(ld), 0, col_bytes);
    }
}

template <typename Scalar>
inline void parallel_zero_matrix(Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>& M) noexcept {
    parallel_zero_colmajor(M.data(), static_cast<gcta_blas_int>(M.outerStride()),
                           static_cast<int>(M.rows()), static_cast<int>(M.cols()));
}

// Cache-blocked 64x64 mirror of upper triangle (r <= c) into strict lower triangle (r > c)
// of a column-major dim x dim BF16 tile (parallelized over all nblk*(nblk+1)/2 upper blocks
// so high core counts >= 192 stay saturated without triangular load skew).
template <bool UseFp16>
inline void convert_colmajor_f32_to_16(
    const float* src, gcta_blas_int ld_src,
    uint16_t* dst, gcta_blas_int ld_dst,
    gcta_blas_int rows, gcta_blas_int cols) noexcept
{
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (rows <= 0 || cols <= 0) return;
    auto conv = [](const float* s, uint16_t* d, size_t count) noexcept {
        if constexpr (UseFp16) { gcta_f32_to_fp16_rne(s, d, count); }
        else                   { gcta_f32_to_bf16_rne(s, d, count); }
    };
    if (ld_src == rows && ld_dst == rows && total >= 32768) {
        #pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            const int nt  = omp_get_num_threads();
            const size_t lo = (total * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
            const size_t hi = (total * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
            if (hi > lo) conv(src + lo, dst + lo, hi - lo);
        }
        return;
    }
    #pragma omp parallel for schedule(static) if (total >= 32768)
    for (gcta_blas_int c = 0; c < cols; ++c) {
        conv(src + static_cast<size_t>(c) * static_cast<size_t>(ld_src),
             dst + static_cast<size_t>(c) * static_cast<size_t>(ld_dst),
             static_cast<size_t>(rows));
    }
}

inline void convert_colmajor_f32_to_bf16(
    const float* src, gcta_blas_int ld_src,
    uint16_t* dst, gcta_blas_int rows, gcta_blas_int cols) noexcept
{
    convert_colmajor_f32_to_16<false>(src, ld_src, dst, rows, rows, cols);
}

template <typename Elem, bool UseFp16 = true>
inline void copy_colmajor_f32_to_elem(
    const float* src, gcta_blas_int ld_src,
    Elem* dst, gcta_blas_int ld_dst,
    gcta_blas_int rows, gcta_blas_int cols) noexcept
{
    if constexpr (std::is_same_v<Elem, uint16_t>) {
        convert_colmajor_f32_to_16<UseFp16>(src, ld_src, dst, ld_dst, rows, cols);
    } else {
        const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        #pragma omp parallel for schedule(static) if (total >= 32768)
        for (gcta_blas_int c = 0; c < cols; ++c) {
            std::memcpy(dst + static_cast<size_t>(c) * static_cast<size_t>(ld_dst),
                        src + static_cast<size_t>(c) * static_cast<size_t>(ld_src),
                        static_cast<size_t>(rows) * sizeof(float));
        }
    }
}

template <typename Elem, bool UseFp16 = true>
inline void unpack_upper_diag_to_elem_symm(
    const float* K_jj, gcta_blas_int ldK,
    Elem* dst, gcta_blas_int ldD, int dim) noexcept
{
    #pragma omp parallel for schedule(guided) if (dim >= 256)
    for (int c = 0; c < dim; ++c) {
        const float* src_col = K_jj + static_cast<size_t>(c) * static_cast<size_t>(ldK);
        Elem* dst_col = dst + static_cast<size_t>(c) * static_cast<size_t>(ldD);
        if constexpr (std::is_same_v<Elem, uint16_t>) {
            if constexpr (UseFp16) gcta_f32_to_fp16_rne(src_col, dst_col, static_cast<size_t>(c + 1));
            else                   gcta_f32_to_bf16_rne(src_col, dst_col, static_cast<size_t>(c + 1));
        } else {
            std::memcpy(dst_col, src_col, static_cast<size_t>(c + 1) * sizeof(float));
        }
    }
    constexpr int kBlk = 64;
    const int nblk = (dim + kBlk - 1) / kBlk;
    #pragma omp parallel for schedule(dynamic, 1) if (dim >= 256)
    for (int bj = 0; bj < nblk; ++bj) {
        const int c0 = bj * kBlk, c1 = std::min(dim, c0 + kBlk);
        for (int bi = 0; bi < bj; ++bi) {
            const int r0 = bi * kBlk, r1 = std::min(dim, r0 + kBlk);
            for (int dc = c0; dc < c1; ++dc) {
                const Elem* src_col = dst + static_cast<size_t>(dc) * static_cast<size_t>(ldD);
                for (int dr = r0; dr < r1; ++dr) {
                    dst[dc + static_cast<size_t>(dr) * static_cast<size_t>(ldD)] = src_col[dr];
                }
            }
        }
        for (int c = c0; c < c1; ++c) {
            const Elem* src_col = dst + static_cast<size_t>(c) * static_cast<size_t>(ldD);
            for (int r = c0; r < c; ++r) {
                dst[c + static_cast<size_t>(r) * static_cast<size_t>(ldD)] = src_col[r];
            }
        }
    }
}

template <typename Elem, bool UseFp16 = true>
inline void unpack_lower_diag_to_elem_symm(
    const float* K_jj, gcta_blas_int ldK,
    Elem* dst, gcta_blas_int ldD, int dim) noexcept
{
    #pragma omp parallel for schedule(guided) if (dim >= 256)
    for (int c = 0; c < dim; ++c) {
        const float* src_col = K_jj + static_cast<size_t>(c) * static_cast<size_t>(ldK) + c;
        Elem* dst_col = dst + static_cast<size_t>(c) * static_cast<size_t>(ldD) + c;
        const size_t len = static_cast<size_t>(dim - c);
        if constexpr (std::is_same_v<Elem, uint16_t>) {
            if constexpr (UseFp16) gcta_f32_to_fp16_rne(src_col, dst_col, len);
            else                   gcta_f32_to_bf16_rne(src_col, dst_col, len);
        } else {
            std::memcpy(dst_col, src_col, len * sizeof(float));
        }
    }
    constexpr int kBlk = 64;
    const int nblk = (dim + kBlk - 1) / kBlk;
    #pragma omp parallel for schedule(dynamic, 1) if (dim >= 256)
    for (int bj = 0; bj < nblk; ++bj) {
        const int c0 = bj * kBlk, c1 = std::min(dim, c0 + kBlk);
        for (int c = c0; c < c1; ++c) {
            const Elem* src_col = dst + static_cast<size_t>(c) * static_cast<size_t>(ldD);
            for (int r = c + 1; r < c1; ++r) {
                dst[c + static_cast<size_t>(r) * static_cast<size_t>(ldD)] = src_col[r];
            }
        }
        for (int bi = bj + 1; bi < nblk; ++bi) {
            const int r0 = bi * kBlk, r1 = std::min(dim, r0 + kBlk);
            for (int dc = c0; dc < c1; ++dc) {
                const Elem* src_col = dst + static_cast<size_t>(dc) * static_cast<size_t>(ldD);
                for (int dr = r0; dr < r1; ++dr) {
                    dst[dc + static_cast<size_t>(dr) * static_cast<size_t>(ldD)] = src_col[dr];
                }
            }
        }
    }
}

template <bool Fp16ToBf16>
inline void convert_16_to_16_contiguous(
    const uint16_t* src, uint16_t* dst, size_t total) noexcept
{
    if (total == 0) return;
    #pragma omp parallel if (total >= 32768)
    {
        const int tid = omp_get_thread_num();
        const int nt  = omp_get_num_threads();
        const size_t lo = (total * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
        const size_t hi = (total * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
        constexpr size_t kBuf = 1024;
        float fbuf[kBuf];
        for (size_t pos = lo; pos < hi; pos += kBuf) {
            const size_t cnt = std::min(kBuf, hi - pos);
            if constexpr (Fp16ToBf16) {
                gcta_fp16_to_f32(src + pos, fbuf, cnt);
                gcta_f32_to_bf16_rne(fbuf, dst + pos, cnt);
            } else {
                gcta_bf16_to_f32(src + pos, fbuf, cnt);
                gcta_f32_to_fp16_rne(fbuf, dst + pos, cnt);
            }
        }
    }
}

} // namespace detail

// Guardrail for disk-streamed GPU matvec (ChunkedGrmReader): cap multi-panel
// passes per sweep so 80-96 GiB GPUs can process N=800k in P<=2..4 disk passes
// while small-VRAM GPUs avoid --reml-pcg-style disk thrashing.
inline constexpr int kMaxDiskStreamGpuPanels = 4;

// Unified CPU/GPU tiled symmetric matvec executor shared by dense_upper_symm_f32,
// chunked_symmetric_matvec_f32, PackedGrmFp16::symm_large_k, and ChunkedGrmReader.
class SymmTileBackend {
public:
    enum class Mode : uint8_t { Fp32Cpu, Bf16Cpu, Fp32Gpu, Fp16Gpu };

    int init(bool want_16bit, int n, int cols, size_t max_tile_elems,
             bool allow_gpu, int max_gpu_panels,
             AlignedRawBuffer<uint16_t, 64>* ext16 = nullptr,
             AlignedRawBuffer<float, 64>* ext32 = nullptr)
    {
        release();
        n_ = n;
        cols_ = cols;
        panel_cols_ = cols;
        if (allow_gpu && gcta_gpu::has_fp16_hmma()) {
            const auto gpu_mode = want_16bit
                ? gcta_gpu::SymmTileExecutor::ElemMode::Fp16
                : gcta_gpu::SymmTileExecutor::ElemMode::Fp32;
            const int p = gpu_exec_.init(gpu_mode, n, cols, max_tile_elems);
            const int n_panels = (p > 0) ? ((cols + p - 1) / p) : 0;
            if (p > 0 && (max_gpu_panels <= 0 || n_panels <= max_gpu_panels)) {
                mode_ = want_16bit ? Mode::Fp16Gpu : Mode::Fp32Gpu;
                panel_cols_ = p;
                return p;
            }
            gpu_exec_.release();
        }
        mode_ = want_16bit ? Mode::Bf16Cpu : Mode::Fp32Cpu;
        ext16_ = ext16;
        ext32_ = ext32;
        if (want_16bit) {
            if (ext16_) { if (ext16_->size() < max_tile_elems) ext16_->resize(max_tile_elems); }
            else if (local_t16_.size() < max_tile_elems) local_t16_.resize(max_tile_elems);
        } else if (max_tile_elems > 0 && ext32_ && ext32_->size() < max_tile_elems) {
            ext32_->resize(max_tile_elems);
        }
        return cols;
    }

    Mode mode() const noexcept { return mode_; }
    bool is_gpu() const noexcept { return mode_ == Mode::Fp16Gpu || mode_ == Mode::Fp32Gpu; }
    bool is_16bit() const noexcept { return mode_ == Mode::Bf16Cpu || mode_ == Mode::Fp16Gpu; }
    bool is_fp16() const noexcept { return mode_ == Mode::Fp16Gpu; }
    int panel_cols() const noexcept { return panel_cols_; }

    bool begin_panel(int c0, int cur_cols, const float* X_f32, gcta_blas_int ldX,
                     const uint16_t* X_16_pre, float* Y_f32, gcta_blas_int ldY,
                     bool x_16_is_fp16 = false)
    {
        cur_cols_ = cur_cols;
        if (is_gpu()) {
            const uint16_t* x16_gpu = nullptr;
            if (is_16bit() && X_16_pre != nullptr) {
                if (x_16_is_fp16) {
                    x16_gpu = X_16_pre;
                } else {
                    const size_t full_elems = static_cast<size_t>(n_) * static_cast<size_t>(std::max(cols_, c0 + cur_cols));
                    if (x_16_local_.size() < full_elems) x_16_local_.resize(full_elems);
                    const size_t off = static_cast<size_t>(c0) * static_cast<size_t>(n_);
                    const size_t cnt = static_cast<size_t>(cur_cols) * static_cast<size_t>(n_);
                    detail::convert_16_to_16_contiguous<false>(X_16_pre + off, x_16_local_.data() + off, cnt);
                    x16_gpu = x_16_local_.data();
                }
            }
            return gpu_exec_.begin_panel(c0, cur_cols, X_f32, static_cast<int>(ldX), x16_gpu);
        }
        X_f32_ = X_f32 ? (X_f32 + static_cast<size_t>(c0) * static_cast<size_t>(ldX)) : nullptr;
        ldX_ = ldX;
        Y_f32_ = Y_f32 + static_cast<size_t>(c0) * static_cast<size_t>(ldY);
        ldY_ = ldY;
        if (mode_ == Mode::Bf16Cpu) {
            ldX_16_ = static_cast<gcta_blas_int>(n_);
            if (X_16_pre != nullptr) {
                const uint16_t* panel_src = X_16_pre + static_cast<size_t>(c0) * static_cast<size_t>(n_);
                if (!x_16_is_fp16) {
                    X_16_ = panel_src;
                } else {
                    const size_t need_x = static_cast<size_t>(n_) * static_cast<size_t>(cur_cols);
                    if (x_16_local_.size() < need_x) x_16_local_.resize(need_x);
                    detail::convert_16_to_16_contiguous<true>(panel_src, x_16_local_.data(), need_x);
                    X_16_ = x_16_local_.data();
                }
            } else {
                const size_t need_x = static_cast<size_t>(n_) * static_cast<size_t>(cur_cols);
                if (x_16_local_.size() < need_x) x_16_local_.resize(need_x);
                detail::convert_colmajor_f32_to_16<false>(
                    X_f32_, ldX_, x_16_local_.data(), ldX_16_,
                    static_cast<gcta_blas_int>(n_), static_cast<gcta_blas_int>(cur_cols));
                X_16_ = x_16_local_.data();
            }
        }
        return true;
    }

    void* acquire_slot(int slot) {
        if (is_gpu()) return gpu_exec_.acquire_tile_host_slot(slot);
        if (mode_ == Mode::Bf16Cpu) return ext16_ ? ext16_->data() : local_t16_.data();
        return ext32_ ? ext32_->data() : nullptr;
    }

    void copy_offdiag(void* dst, int ld_dst, const float* src, gcta_blas_int ld_src, int rows, int cols) noexcept {
        if (is_fp16())         detail::copy_colmajor_f32_to_elem<uint16_t, true>(src, ld_src, static_cast<uint16_t*>(dst), ld_dst, rows, cols);
        else if (is_16bit())   detail::copy_colmajor_f32_to_elem<uint16_t, false>(src, ld_src, static_cast<uint16_t*>(dst), ld_dst, rows, cols);
        else                   detail::copy_colmajor_f32_to_elem<float>(src, ld_src, static_cast<float*>(dst), ld_dst, rows, cols);
    }

    void unpack_diag(void* dst, int ldD, const float* src, gcta_blas_int ld_src, int dim, bool upper) noexcept {
        if (upper) {
            if (is_fp16())       detail::unpack_upper_diag_to_elem_symm<uint16_t, true>(src, ld_src, static_cast<uint16_t*>(dst), ldD, dim);
            else if (is_16bit()) detail::unpack_upper_diag_to_elem_symm<uint16_t, false>(src, ld_src, static_cast<uint16_t*>(dst), ldD, dim);
            else                 detail::unpack_upper_diag_to_elem_symm<float>(src, ld_src, static_cast<float*>(dst), ldD, dim);
        } else {
            if (is_fp16())       detail::unpack_lower_diag_to_elem_symm<uint16_t, true>(src, ld_src, static_cast<uint16_t*>(dst), ldD, dim);
            else if (is_16bit()) detail::unpack_lower_diag_to_elem_symm<uint16_t, false>(src, ld_src, static_cast<uint16_t*>(dst), ldD, dim);
            else                 detail::unpack_lower_diag_to_elem_symm<float>(src, ld_src, static_cast<float*>(dst), ldD, dim);
        }
    }

    bool submit_offdiag(int slot, int t_rows, int t_cols, int ldT, int rs, int cs,
                        bool t_is_transposed_for_rs, const void* direct_ptr = nullptr)
    {
        if (is_gpu()) {
            return gpu_exec_.submit_offdiag_tile(slot, t_rows, t_cols, ldT, rs, cs, t_is_transposed_for_rs);
        }
        const int rows_i = t_is_transposed_for_rs ? t_cols : t_rows;
        const int cols_j = t_is_transposed_for_rs ? t_rows : t_cols;
        const char t_rs = t_is_transposed_for_rs ? 'T' : 'N';
        const char t_cs = t_is_transposed_for_rs ? 'N' : 'T';
        if (mode_ == Mode::Bf16Cpu) {
            const uint16_t* T = static_cast<const uint16_t*>(direct_ptr ? direct_ptr : acquire_slot(slot));
            gcta_gemm_bf16bf16f32_colmajor(t_rs, 'N', rows_i, cur_cols_, cols_j, 1.0f, T, ldT, X_16_ + cs, ldX_16_, 1.0f, Y_f32_ + rs, ldY_);
            gcta_gemm_bf16bf16f32_colmajor(t_cs, 'N', cols_j, cur_cols_, rows_i, 1.0f, T, ldT, X_16_ + rs, ldX_16_, 1.0f, Y_f32_ + cs, ldY_);
        } else {
            const float* T = static_cast<const float*>(direct_ptr ? direct_ptr : acquire_slot(slot));
            cblas_sgemm(CblasColMajor, t_rs == 'T' ? CblasTrans : CblasNoTrans, CblasNoTrans,
                        rows_i, cur_cols_, cols_j, 1.0f, T, ldT, X_f32_ + cs, ldX_, 1.0f, Y_f32_ + rs, ldY_);
            cblas_sgemm(CblasColMajor, t_cs == 'T' ? CblasTrans : CblasNoTrans, CblasNoTrans,
                        cols_j, cur_cols_, rows_i, 1.0f, T, ldT, X_f32_ + rs, ldX_, 1.0f, Y_f32_ + cs, ldY_);
        }
        return true;
    }

    bool submit_diag(int slot, int dim, int ldD, int rs, char tri = 'F', const void* direct_ptr = nullptr) {
        if (is_gpu()) return gpu_exec_.submit_diag_tile(slot, dim, ldD, rs);
        if (mode_ == Mode::Bf16Cpu) {
            const uint16_t* D = static_cast<const uint16_t*>(direct_ptr ? direct_ptr : acquire_slot(slot));
            gcta_gemm_bf16bf16f32_colmajor('N', 'N', dim, cur_cols_, dim, 1.0f, D, ldD, X_16_ + rs, ldX_16_, 1.0f, Y_f32_ + rs, ldY_);
        } else {
            const float* D = static_cast<const float*>(direct_ptr ? direct_ptr : acquire_slot(slot));
            if (tri == 'F') {
                cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                            dim, cur_cols_, dim, 1.0f, D, ldD, X_f32_ + rs, ldX_, 1.0f, Y_f32_ + rs, ldY_);
            } else {
                cblas_ssymm(CblasColMajor, CblasLeft, (tri == 'U') ? CblasUpper : CblasLower,
                            dim, cur_cols_, 1.0f, D, ldD, X_f32_ + rs, ldX_, 1.0f, Y_f32_ + rs, ldY_);
            }
        }
        return true;
    }

    bool finish_panel(int c0, int cur_cols, float* Y_f32, gcta_blas_int ldY) {
        return !is_gpu() || gpu_exec_.finish_panel(c0, cur_cols, Y_f32, static_cast<int>(ldY));
    }

    void release() noexcept { gpu_exec_.release(); }

private:
    gcta_gpu::SymmTileExecutor gpu_exec_;
    Mode mode_ = Mode::Fp32Cpu;
    int n_ = 0, cols_ = 0, panel_cols_ = 0, cur_cols_ = 0;
    const float* X_f32_ = nullptr;
    const uint16_t* X_16_ = nullptr;
    float* Y_f32_ = nullptr;
    gcta_blas_int ldX_ = 0, ldY_ = 0, ldX_16_ = 0;
    AlignedRawBuffer<uint16_t, 64>* ext16_ = nullptr;
    AlignedRawBuffer<float, 64>*    ext32_ = nullptr;
    AlignedRawBuffer<uint16_t, 64>  local_t16_, x_16_local_;
};

// Upper-triangular tiled dense symmetric matvec: Y = K * X
inline Eigen::MatrixXf dense_upper_symm_f32(
    const Eigen::MatrixXf& K,
    const Eigen::Ref<const Eigen::MatrixXf>& X,
    bool use_bf16 = false)
{
    const int n = static_cast<int>(K.rows());
    const int cols = static_cast<int>(X.cols());
    use_bf16 = use_bf16 && (cols >= 128);
    Eigen::MatrixXf Y(n, cols);
    if (n == 0 || cols == 0) return Y;

    const float* K_ptr = K.data();
    const float* X_ptr = X.data();
    float* Y_ptr = Y.data();
    const gcta_blas_int ldK = static_cast<gcta_blas_int>(K.outerStride());
    const gcta_blas_int ldX = static_cast<gcta_blas_int>(X.outerStride());
    const gcta_blas_int ldY = static_cast<gcta_blas_int>(n);
    constexpr int kTile = kDefaultColTile;

    if (use_bf16 || (gcta_gpu::has_fp16_hmma() && cols >= 128)) {
        const int tile_cap_pad = ((std::min(n, kTile) + 15) / 16) * 16;
        const size_t max_tile_elems = static_cast<size_t>(tile_cap_pad) * tile_cap_pad;
        for (bool allow_gpu : {gcta_gpu::has_fp16_hmma() && cols >= 128, false}) {
            if (!allow_gpu && !use_bf16) break;
            SymmTileBackend exec;
            const int panel_cols = exec.init(use_bf16, n, cols, max_tile_elems, allow_gpu, /*max_gpu_panels=*/0);
            if (!use_bf16 && !exec.is_gpu()) break;
            if (!exec.is_gpu()) detail::parallel_zero_matrix(Y);

            const int m = (n + kTile - 1) / kTile;
            bool ok = (panel_cols > 0);
            for (int c0 = 0; c0 < cols && ok; c0 += panel_cols) {
                const int cur_cols = std::min(panel_cols, cols - c0);
                if (!exec.begin_panel(c0, cur_cols, X_ptr, ldX, nullptr, Y_ptr, ldY)) { ok = false; break; }
                int slot = 0;
                for (int j = 0; j < m && ok; ++j) {
                    const int cs = j * kTile, cols_j = std::min(n, cs + kTile) - cs;
                    for (int i = 0; i < j && ok; ++i) {
                        const int rs = i * kTile, rows_i = kTile, ldT = ((rows_i + 15) / 16) * 16;
                        slot ^= 1;
                        void* host_t = exec.acquire_slot(slot);
                        if (!host_t) { ok = false; break; }
                        exec.copy_offdiag(host_t, ldT, K_ptr + rs + static_cast<size_t>(cs) * ldK, ldK, rows_i, cols_j);
                        ok = exec.submit_offdiag(slot, rows_i, cols_j, ldT, rs, cs, false);
                    }
                    if (!ok) break;
                    const int ldD = ((cols_j + 15) / 16) * 16;
                    slot ^= 1;
                    void* host_d = exec.acquire_slot(slot);
                    if (!host_d) { ok = false; break; }
                    exec.unpack_diag(host_d, ldD, K_ptr + cs + static_cast<size_t>(cs) * ldK, ldK, cols_j, true);
                    ok = exec.submit_diag(slot, cols_j, ldD, cs);
                }
                if (ok && !exec.finish_panel(c0, cur_cols, Y_ptr, ldY)) ok = false;
            }
            if (ok) return Y;
            if (!allow_gpu) break;
        }
    }

    if (cols == 1) {
        cblas_ssymv(CblasColMajor, CblasUpper, n, 1.0f, K_ptr, ldK, X_ptr, 1, 0.0f, Y_ptr, 1);
        return Y;
    }
    if (n <= kTile || cols < 128) {
        cblas_ssymm(CblasColMajor, CblasLeft, CblasUpper, n, cols, 1.0f, K_ptr, ldK, X_ptr, ldX, 0.0f, Y_ptr, ldY);
        return Y;
    }
    detail::parallel_zero_matrix(Y);
    const int m = (n + kTile - 1) / kTile;
    for (int j = 0; j < m; ++j) {
        const int cs = j * kTile, cols_j = std::min(n, cs + kTile) - cs;
        for (int i = 0; i < j; ++i) {
            const int rs = i * kTile;
            const float* K_ij = K_ptr + rs + static_cast<size_t>(cs) * ldK;
            cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, kTile, cols, cols_j, 1.0f, K_ij, ldK, X_ptr + cs, ldX, 1.0f, Y_ptr + rs, ldY);
            cblas_sgemm(CblasColMajor, CblasTrans,   CblasNoTrans, cols_j, cols, kTile, 1.0f, K_ij, ldK, X_ptr + rs, ldX, 1.0f, Y_ptr + cs, ldY);
        }
        cblas_ssymm(CblasColMajor, CblasLeft, CblasUpper, cols_j, cols, 1.0f,
                    K_ptr + cs + static_cast<size_t>(cs) * ldK, ldK, X_ptr + cs, ldX, 1.0f, Y_ptr + cs, ldY);
    }
    return Y;
}

// K @ X without ever holding a dense n x n K. Uses decoupled bounded-byte row bands
// and optional double-buffered async band prefetch + contiguous transposed tiles.
inline Eigen::MatrixXd chunked_symmetric_matvec(
    const TileReader& read_tile,
    int n,
    int block_size,
    const Eigen::MatrixXd& X)
{
    const int cols = static_cast<int>(X.cols());
    Eigen::MatrixXd Y(n, cols);
    if (n == 0 || cols == 0) return Y;
    detail::parallel_zero_matrix(Y);

    const int eff_block = std::min(n, std::max(1, block_size));
    const std::vector<int> bands = read_tile.compute_row_bands(n, eff_block);
    const int num_bands = static_cast<int>(bands.size()) - 1;
    auto sweep = read_tile.begin_sweep(bands);

    const bool use_T = read_tile.has_transposed();
    const double* X_ptr = X.data();
    double* Y_ptr = Y.data();
    const gcta_blas_int ldX = static_cast<gcta_blas_int>(X.outerStride());
    const gcta_blas_int ldY = static_cast<gcta_blas_int>(n);

    for (int b = 0; b < num_bands; ++b) {
        if (sweep) sweep->acquire(b);
        const int rs = bands[b];
        const int re = bands[b + 1];
        const int rows_i = re - rs;

        // Strictly off-diagonal column tiles [cs, ce) with ce <= rs
        for (int cs = 0; cs < rs; cs += eff_block) {
            const int ce = std::min(cs + eff_block, rs);
            const int cols_j = ce - cs;
            if (use_T) {
                auto tile_T = read_tile.read_T(rs, re, cs, ce);  // cols_j x rows_i
                const gcta_blas_int ldT = static_cast<gcta_blas_int>(tile_T.outerStride());
                cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                            static_cast<gcta_blas_int>(rows_i), static_cast<gcta_blas_int>(cols),
                            static_cast<gcta_blas_int>(cols_j),
                            1.0, tile_T.data(), ldT,
                            X_ptr + cs, ldX,
                            1.0, Y_ptr + rs, ldY);
                cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                            static_cast<gcta_blas_int>(cols_j), static_cast<gcta_blas_int>(cols),
                            static_cast<gcta_blas_int>(rows_i),
                            1.0, tile_T.data(), ldT,
                            X_ptr + rs, ldX,
                            1.0, Y_ptr + cs, ldY);
            } else {
                auto tile = read_tile(rs, re, cs, ce);
                Y.middleRows(rs, rows_i).noalias() += tile * X.middleRows(cs, cols_j);
                Y.middleRows(cs, cols_j).noalias() += tile.transpose() * X.middleRows(rs, rows_i);
            }
        }

        // Square diagonal tile [rs, re) x [rs, re)
        if (use_T) {
            auto tile_T = read_tile.read_T(rs, re, rs, re);  // rows_i x rows_i, UPPER valid
            const gcta_blas_int ldT = static_cast<gcta_blas_int>(tile_T.outerStride());
            cblas_dsymm(CblasColMajor, CblasLeft, CblasUpper,
                        static_cast<gcta_blas_int>(rows_i), static_cast<gcta_blas_int>(cols),
                        1.0, tile_T.data(), ldT,
                        X_ptr + rs, ldX,
                        1.0, Y_ptr + rs, ldY);
        } else {
            auto tile = read_tile(rs, re, rs, re);
            Y.middleRows(rs, rows_i).noalias() +=
                tile.selfadjointView<Eigen::Lower>() * X.middleRows(rs, rows_i);
        }

        if (sweep) sweep->release(b);
    }
    return Y;
}

// Single-precision counterpart to chunked_symmetric_matvec: keeps tiles and output
// accumulator Y in native float32, with optional BF16 GEMM acceleration for rSVD
// sketch/power passes and optional fused trace(K)/trace(K^2) accumulation.
// For in-memory PackedGrmFp16 with small X.cols() (< 256, e.g. PCA), automatically
// upgrades tile size to small_k_block_size (8192) to avoid small-k tile starvation.
inline Eigen::MatrixXf chunked_symmetric_matvec_f32(
    const TileReaderF32& read_tile,
    int n,
    int block_size,
    const Eigen::Ref<const Eigen::MatrixXf>& X,
    double* trace_K_out = nullptr,
    double* trace_K2_out = nullptr,
    bool use_bf16 = false,
    int band_rows = 0,
    int col_chunk = 0,
    MatvecStats* stats = nullptr)
{
    const int cols = static_cast<int>(X.cols());
    Eigen::MatrixXf Y(n, cols);
    if (n == 0 || cols == 0) {
        if (trace_K_out) *trace_K_out = 0.0;
        if (trace_K2_out) *trace_K2_out = 0.0;
        return Y;
    }
    if (read_tile.fused_symm_fn && read_tile.fused_max_k > 0 && cols <= read_tile.fused_max_k) {
        const auto t_fg0 = stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        read_tile.fused_symm_fn(X, Y, trace_K_out, trace_K2_out);
        if (stats) {
            stats->gemm_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_fg0).count();
            stats->tiles += 1;
            stats->gemm_calls += 1;
        }
        return Y;
    }
    if (read_tile.large_k_symm_fn && (use_bf16 || cols >= 128 || band_rows > 0 || col_chunk > 0)) {
        read_tile.large_k_symm_fn(
            X.data(), static_cast<gcta_blas_int>(X.outerStride()),
            nullptr, cols,
            Y.data(), static_cast<gcta_blas_int>(n),
            use_bf16, band_rows, col_chunk,
            trace_K_out, trace_K2_out, stats);
        return Y;
    }
    detail::parallel_zero_matrix(Y);

    int eff_block = std::min(n, std::max(1, block_size));
    if (cols < 256 && read_tile.small_k_block_size > eff_block) {
        eff_block = std::min(n, read_tile.small_k_block_size);
    }

    const std::vector<int> bands = read_tile.compute_row_bands(n, eff_block);
    const int num_bands = static_cast<int>(bands.size()) - 1;
    const bool has_sweep = static_cast<bool>(read_tile.begin_sweep_fn) && bands.size() > 2;

    const bool use_T    = read_tile.has_transposed();
    const bool want_tr  = (trace_K_out != nullptr);
    const bool want_tr2 = (trace_K2_out != nullptr);
    double tr_K  = 0.0;
    double tr_K2 = 0.0;

    const float* X_ptr = X.data();
    float* Y_ptr = Y.data();
    const gcta_blas_int ldX = static_cast<gcta_blas_int>(X.outerStride());
    const gcta_blas_int ldY = static_cast<gcta_blas_int>(n);

    int max_band_rows = 1;
    for (int b = 0; b < num_bands; ++b) {
        max_band_rows = std::max(max_band_rows, bands[b + 1] - bands[b]);
    }
    const int eff_pad = ((eff_block + 15) / 16) * 16;
    const int band_pad = ((max_band_rows + 15) / 16) * 16;
    const size_t max_tile_elems = std::max(
        static_cast<size_t>(eff_pad) * band_pad,
        static_cast<size_t>(band_pad) * band_pad);
    const MatvecStats stats_init = stats ? *stats : MatvecStats{};

    for (bool allow_gpu : {gcta_gpu::has_fp16_hmma() && cols >= 128, false}) {
        SymmTileBackend exec;
        const int panel_cols = exec.init(
            use_bf16, n, cols,
            (allow_gpu || use_bf16) ? max_tile_elems : 0,
            allow_gpu, /*max_gpu_panels=*/has_sweep ? kMaxDiskStreamGpuPanels : 0);
        const bool stage_tiles = exec.is_gpu() || exec.is_16bit();

        bool ok = (panel_cols > 0);
        for (int c0 = 0; c0 < cols && ok; c0 += panel_cols) {
            const int cur_cols = std::min(panel_cols, cols - c0);
            if (!exec.begin_panel(c0, cur_cols, X_ptr, ldX, nullptr, Y_ptr, ldY)) { ok = false; break; }
            auto sweep = read_tile.begin_sweep(bands);
            int slot = 0;
            const bool collect_tr = (c0 == 0);

            for (int b = 0; b < num_bands && ok; ++b) {
                if (sweep) sweep->acquire(b);
                const int rs = bands[b], re = bands[b + 1], rows_i = re - rs;

                for (int cs = 0; cs < rs && ok; cs += eff_block) {
                    const int ce = std::min(cs + eff_block, rs), cols_j = ce - cs;
                    const auto t_u0 = stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    const auto tile = use_T ? read_tile.read_T(rs, re, cs, ce) : read_tile(rs, re, cs, ce);
                    const gcta_blas_int ldT_src = static_cast<gcta_blas_int>(tile.outerStride());
                    const int t_rows = use_T ? cols_j : rows_i;
                    const int t_cols = use_T ? rows_i : cols_j;
                    if (collect_tr && want_tr2) {
                        double off_sq = 0.0;
                        #pragma omp parallel for reduction(+:off_sq) schedule(static)
                        for (int c = 0; c < t_cols; ++c) off_sq += tile.col(c).cast<double>().squaredNorm();
                        tr_K2 += 2.0 * off_sq;
                    }
                    const int ldT = stage_tiles ? (((t_rows + 15) / 16) * 16) : static_cast<int>(ldT_src);
                    const void* direct_ptr = nullptr;
                    if (stage_tiles) {
                        slot ^= 1;
                        void* host_t = exec.acquire_slot(slot);
                        if (!host_t) { ok = false; break; }
                        exec.copy_offdiag(host_t, ldT, tile.data(), ldT_src, t_rows, t_cols);
                    } else {
                        direct_ptr = tile.data();
                    }
                    const auto t_g0 = stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (stats) stats->unpack_s += std::chrono::duration<double>(t_g0 - t_u0).count();
                    if (!exec.submit_offdiag(slot, t_rows, t_cols, ldT, rs, cs, use_T, direct_ptr)) ok = false;
                    if (stats) {
                        stats->gemm_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_g0).count();
                        stats->tiles += 1;
                        stats->gemm_calls += 2;
                    }
                }
                if (!ok) { if (sweep) sweep->release(b); break; }

                const auto t_u0 = stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                const auto tile_d = use_T ? read_tile.read_T(rs, re, rs, re) : read_tile(rs, re, rs, re);
                const gcta_blas_int ldD_src = static_cast<gcta_blas_int>(tile_d.outerStride());
                if (collect_tr && want_tr) tr_K += tile_d.diagonal().cast<double>().sum();
                if (collect_tr && want_tr2) {
                    double tri_sq = 0.0;
                    #pragma omp parallel for reduction(+:tri_sq) schedule(guided)
                    for (int c = 0; c < rows_i; ++c) {
                        tri_sq += use_T ? tile_d.col(c).head(c + 1).cast<double>().squaredNorm()
                                        : tile_d.col(c).tail(rows_i - c).cast<double>().squaredNorm();
                    }
                    tr_K2 += 2.0 * tri_sq - tile_d.diagonal().cast<double>().squaredNorm();
                }
                const int ldD = stage_tiles ? (((rows_i + 15) / 16) * 16) : static_cast<int>(ldD_src);
                const void* direct_ptr = nullptr;
                if (stage_tiles) {
                    slot ^= 1;
                    void* host_d = exec.acquire_slot(slot);
                    if (!host_d) { if (sweep) sweep->release(b); ok = false; break; }
                    exec.unpack_diag(host_d, ldD, tile_d.data(), ldD_src, rows_i, use_T);
                } else {
                    direct_ptr = tile_d.data();
                }
                const auto t_g0 = stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (stats) stats->unpack_s += std::chrono::duration<double>(t_g0 - t_u0).count();
                if (!exec.submit_diag(slot, rows_i, ldD, rs, stage_tiles ? 'F' : (use_T ? 'U' : 'L'), direct_ptr)) {
                    ok = false;
                }
                if (stats) {
                    stats->gemm_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_g0).count();
                    stats->tiles += 1;
                    stats->gemm_calls += 1;
                }
                if (sweep) sweep->release(b);
            }
            if (ok && !exec.finish_panel(c0, cur_cols, Y_ptr, ldY)) ok = false;
        }
        if (ok) {
            if (trace_K_out)  *trace_K_out  = tr_K;
            if (trace_K2_out) *trace_K2_out = tr_K2;
            return Y;
        }
        tr_K = tr_K2 = 0.0;
        if (stats) *stats = stats_init;
        detail::parallel_zero_matrix(Y);
        if (!allow_gpu) break;
    }

    if (trace_K_out)  *trace_K_out  = tr_K;
    if (trace_K2_out) *trace_K2_out = tr_K2;
    return Y;
}

// Diagonal of K without reading any off-diagonal data: uses direct diagonal pread
// (on ChunkedGrmReader) or exact cached diagonal (on PackedGrmFp16) whenever available.
inline Eigen::VectorXd chunked_diagonal(const TileReader& read_tile, int n, int block_size) {
    if (read_tile.read_diagonal_fn) {
        return read_tile.read_diagonal_fn();
    }
    const int eff_block = std::min(n, std::max(1, block_size));
    const std::vector<int> bands = read_tile.compute_row_bands(n, eff_block);
    const int num_bands = static_cast<int>(bands.size()) - 1;
    const bool use_T = read_tile.has_transposed();
    Eigen::VectorXd d(n);
    for (int b = 0; b < num_bands; ++b) {
        const int rs = bands[b], re = bands[b + 1];
        if (use_T) {
            const auto tile_T = read_tile.read_T(rs, re, rs, re);
            d.segment(rs, re - rs) = tile_T.diagonal();
        } else {
            const auto tile = read_tile(rs, re, rs, re);
            d.segment(rs, re - rs) = tile.diagonal();
        }
    }
    return d;
}

// trace(K^2) = sum of squares of every entry of K.
inline double chunked_trace_K_squared(const TileReader& read_tile, int n, int block_size) {
    const int eff_block = std::min(n, std::max(1, block_size));
    const std::vector<int> bands = read_tile.compute_row_bands(n, eff_block);
    const int num_bands = static_cast<int>(bands.size()) - 1;
    auto sweep = read_tile.begin_sweep(bands);
    const bool use_T = read_tile.has_transposed();

    double total = 0.0;
    for (int b = 0; b < num_bands; ++b) {
        if (sweep) sweep->acquire(b);
        const int rs = bands[b], re = bands[b + 1];
        const int rows_i = re - rs;

        for (int cs = 0; cs < rs; cs += eff_block) {
            const int ce = std::min(cs + eff_block, rs);
            if (use_T) {
                auto tile_T = read_tile.read_T(rs, re, cs, ce);
                double off_sq = 0.0;
                #pragma omp parallel for reduction(+:off_sq) schedule(static)
                for (int c = 0; c < rows_i; ++c)
                    off_sq += tile_T.col(c).squaredNorm();
                total += 2.0 * off_sq;
            } else {
                auto tile = read_tile(rs, re, cs, ce);
                double off_sq = 0.0;
                #pragma omp parallel for reduction(+:off_sq) schedule(static)
                for (int c = 0; c < tile.cols(); ++c)
                    off_sq += tile.col(c).squaredNorm();
                total += 2.0 * off_sq;
            }
        }

        if (use_T) {
            auto tile_T = read_tile.read_T(rs, re, rs, re);
            double upper_incl_diag_sq = 0.0;
            #pragma omp parallel for reduction(+:upper_incl_diag_sq) schedule(guided)
            for (int c = 0; c < rows_i; ++c)
                upper_incl_diag_sq += tile_T.col(c).head(c + 1).squaredNorm();
            const double diag_sq = tile_T.diagonal().squaredNorm();
            total += 2.0 * upper_incl_diag_sq - diag_sq;
        } else {
            auto tile = read_tile(rs, re, rs, re);
            double lower_incl_diag_sq = 0.0;
            #pragma omp parallel for reduction(+:lower_incl_diag_sq) schedule(guided)
            for (int c = 0; c < rows_i; ++c)
                lower_incl_diag_sq += tile.col(c).tail(rows_i - c).squaredNorm();
            const double diag_sq = tile.diagonal().squaredNorm();
            total += 2.0 * lower_incl_diag_sq - diag_sq;
        }

        if (sweep) sweep->release(b);
    }
    return total;
}

} // namespace gcta_chunked
