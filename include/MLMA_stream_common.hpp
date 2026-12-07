#pragma once

#include <Eigen/Dense>

#include "Geno.h"
#include "Marker.h"
#include "Logger.h"
#include "RemlEngine.hpp"
#include "async_seq_io.hpp"
#include "cpu.h"
#include "mem.hpp"
#include "mlma_woodbury.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <concepts>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <format>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <ranges>
#include <type_traits>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#ifdef _OPENMP
  #include <omp.h>
#endif

template <typename T, std::ranges::sized_range IndexRange>
    requires std::integral<std::ranges::range_value_t<IndexRange>>
inline std::vector<T> compact_sample_vector(const std::vector<T>& values,
                                            const IndexRange& keep)
{
    std::vector<T> compacted;
    compacted.reserve(std::ranges::size(keep));
    for (const auto index : keep) {
        compacted.push_back(values[static_cast<size_t>(index)]);
    }
    return compacted;
}

template <std::ranges::sized_range IndexRange>
    requires std::integral<std::ranges::range_value_t<IndexRange>>
inline Eigen::VectorXd compact_sample_vector(const Eigen::VectorXd& values,
                                             const IndexRange& keep)
{
    Eigen::VectorXd compacted(std::ranges::size(keep));
    Eigen::Index dst = 0;
    for (const auto index : keep) {
        compacted[dst++] = values[static_cast<Eigen::Index>(index)];
    }
    return compacted;
}

template <std::ranges::sized_range IndexRange>
    requires std::integral<std::ranges::range_value_t<IndexRange>>
inline Eigen::MatrixXd compact_sample_rows(const Eigen::MatrixXd& values,
                                           const IndexRange& keep)
{
    Eigen::MatrixXd compacted(std::ranges::size(keep), values.cols());
    Eigen::Index dst = 0;
    for (const auto index : keep) {
        compacted.row(dst++) = values.row(static_cast<Eigen::Index>(index));
    }
    return compacted;
}

// Resolve the streaming block width (SNPs per tile) from a memory budget or
// automatically from thread count and remaining available memory headroom.
// Accounts for all O(BLOCK) streaming buffers held simultaneously per tile:
//   - G_block_i8 (~n bytes, 64B-aligned column stride) vs X_block (4*n bytes)
//   - Backend double-buffered raw slots: ~0.5*raw_n (BED), ~5.0*n (PGEN dosage), ~2.0*raw_n (BGEN)
//   - Woodbury projection scratch UkX_scratch (4 * wb_k bytes when Woodbury active)
// Per-SNP scalars (Xt_Vi_y, xvx_diag, af_v, valid_v) are O(1) per column.
inline int resolve_mlma_block_size(int n, double budget_gb, bool use_int8_geno = false,
                                   int raw_n = 0, int wb_k = 0,
                                   const std::string& geno_format = "BED",
                                   int align_tile = 0,
                                   double raw_io_bytes_override = -1.0)
{
    int block = 10000;
    const char* mode_tag = "default";

    if (n > 0) {
        const int raw_eff = std::max(n, raw_n);
        size_t ldG_est = (static_cast<size_t>(n) + 63) / 64 * 64;
        if (ldG_est % 4096 == 0) ldG_est += 64;
        const double geno_bytes = use_int8_geno
            ? static_cast<double>(ldG_est) /* G_block_i8 */
            : static_cast<double>(sizeof(float)) * static_cast<double>(n); /* X_block */
        double raw_io_bytes = 0.5 * static_cast<double>(raw_eff);
        if (raw_io_bytes_override >= 0.0) {
            raw_io_bytes = raw_io_bytes_override;
        } else if (geno_format == "PGEN") {
            // 2 double-buffered slots of (2-bit geno + uint16 dosage_main + 1-bit dosage_present) ~ 5.0 * n bytes
            raw_io_bytes = 5.0 * static_cast<double>(n);
        } else if (geno_format == "BGEN") {
            raw_io_bytes = 2.0 * static_cast<double>(raw_eff);
        }
        const double scratch_bytes = (wb_k > 0)
            ? static_cast<double>(sizeof(float)) * static_cast<double>(wb_k)
            : 0.0;
        const double per_snp_bytes = geno_bytes + raw_io_bytes + scratch_bytes;

        constexpr int min_block = 256;    // floor: keep BLAS3 tiles meaningful
        constexpr int max_block = 65536;  // ceiling: cap per-column scalar creep
        auto align_block = [&](int raw_b) -> int {
            int b = std::clamp(raw_b, min_block, max_block);
            if (align_tile > 0) {
                const int step = (b >= align_tile) ? align_tile : min_block;
                b = std::clamp((b / step) * step, min_block, max_block);
            }
            return b;
        };

        if (budget_gb > 0.0) {
            mode_tag = "budget";
            LOGGER << "MLMA streaming memory budget: " << budget_gb << " GB" << std::endl;
            const double budget_bytes = budget_gb * 1e9;
            block = align_block(static_cast<int>(budget_bytes / per_snp_bytes));
        } else if (use_int8_geno) {
            mode_tag = "auto";
            const int max_t =
            #ifdef _OPENMP
                std::max(1, omp_get_max_threads());
            #else
                1;
            #endif
            const int raw_target = std::clamp(((max_t * 128 + 4095) / 4096) * 4096, 8192, 24576);
            const uint64_t avail = detect_available_memory_bytes();
            int target_cols = std::min(raw_target, 10240);
            if (avail > 0) {
                const uint64_t auto_budget = (avail > (8ULL << 30))
                    ? ((avail - (8ULL << 30)) / 3ULL)
                    : (avail / 3ULL);
                const double cap_d = static_cast<double>(auto_budget) / std::max(1.0, per_snp_bytes);
                const int mem_cap = static_cast<int>(std::min(cap_d, static_cast<double>(max_block)));
                target_cols = std::min(raw_target, mem_cap);
            }
            block = align_block(target_cols);
        }
    }

    if (std::string_view(mode_tag) == "auto") {
        LOGGER << "MLMA streaming block size (auto): " << block << " SNPs per tile" << std::endl;
    } else {
        LOGGER << "MLMA streaming block size: " << block << " SNPs per tile" << std::endl;
    }
    return block;
}

// Fast single-line TSV formatter for .mlma output using std::to_chars (general, 6) + memcpy.
inline void append_mlma_line(std::string& dst,
                             std::string_view chr,
                             std::string_view name,
                             unsigned bp,
                             std::string_view a1,
                             std::string_view a2,
                             bool stat_ok,
                             double freq,
                             double beta,
                             double se,
                             double pval)
{
    char bp_buf[20];
    const auto bp_res = std::to_chars(bp_buf, bp_buf + sizeof(bp_buf), bp);
    const size_t bp_len = static_cast<size_t>(bp_res.ptr - bp_buf);

    char stat_buf[144];
    char* sp = stat_buf;
    char* const send = stat_buf + sizeof(stat_buf);
    if (!stat_ok) {
        static constexpr char kNaTail[] = "NA\tNA\tNA\tNA\n";
        std::memcpy(sp, kNaTail, sizeof(kNaTail) - 1);
        sp += sizeof(kNaTail) - 1;
    } else {
        auto put_f6g = [&](double v) {
            auto [ptr, ec] = std::to_chars(sp, send, v, std::chars_format::general, 6);
            if (ec == std::errc()) {
                sp = ptr;
            } else {
                const int w = std::snprintf(sp, static_cast<size_t>(send - sp), "%.6g", v);
                if (w > 0) sp += w;
            }
        };
        put_f6g(freq); *sp++ = '\t';
        put_f6g(beta); *sp++ = '\t';
        put_f6g(se);   *sp++ = '\t';
        put_f6g(pval); *sp++ = '\n';
    }
    const size_t stat_len = static_cast<size_t>(sp - stat_buf);

    const size_t total_len = chr.size() + name.size() + bp_len + a1.size() + a2.size() + stat_len + 5;
    if (total_len <= 512) {
        char line[512];
        char* p = line;
        std::memcpy(p, chr.data(), chr.size());   p += chr.size();  *p++ = '\t';
        std::memcpy(p, name.data(), name.size()); p += name.size(); *p++ = '\t';
        std::memcpy(p, bp_buf, bp_len);           p += bp_len;      *p++ = '\t';
        std::memcpy(p, a1.data(), a1.size());     p += a1.size();   *p++ = '\t';
        std::memcpy(p, a2.data(), a2.size());     p += a2.size();   *p++ = '\t';
        std::memcpy(p, stat_buf, stat_len);
        dst.append(line, total_len);
    } else {
        dst.reserve(dst.size() + total_len);
        dst.append(chr.data(), chr.size());   dst.push_back('\t');
        dst.append(name.data(), name.size()); dst.push_back('\t');
        dst.append(bp_buf, bp_len);           dst.push_back('\t');
        dst.append(a1.data(), a1.size());     dst.push_back('\t');
        dst.append(a2.data(), a2.size());     dst.push_back('\t');
        dst.append(stat_buf, stat_len);
    }
}

struct MlmaAsyncOutState {
    char*  slot_ptr  = nullptr;
    size_t slot_cap  = 0;
    size_t slot_used = 0;

    void ensure_slot(gcta_io::AsyncSeqWriter& writer) {
        if (!slot_ptr) {
            slot_ptr = writer.acquire_slot(slot_cap);
            slot_used = 0;
        }
    }

    void append_bytes(gcta_io::AsyncSeqWriter& writer, const char* data, size_t len) {
        size_t off = 0;
        while (off < len) {
            ensure_slot(writer);
            const size_t room = slot_cap - slot_used;
            const size_t take = std::min(room, len - off);
            std::memcpy(slot_ptr + slot_used, data + off, take);
            slot_used += take;
            off += take;
            if (slot_used == slot_cap) {
                writer.submit_slot(slot_used);
                slot_ptr = nullptr;
                slot_used = 0;
            }
        }
    }

    void flush(gcta_io::AsyncSeqWriter& writer) {
        if (slot_ptr) {
            writer.submit_slot(slot_used);
            slot_ptr = nullptr;
            slot_used = 0;
        }
    }
};

// Parallel per-SNP stats + TSV formatting into per-thread pre-reserved buffers,
// copied in parallel via prefix-sum offsets directly into the active AsyncSeqWriter
// slot (16 MiB double-buffered, strictly 1 sequential writer thread).
inline void format_and_buffer_mlma_block(int bs,
                                         std::span<const uint32_t> exIdx,
                                         Marker* marker,
                                         const std::vector<uint8_t>& valid_v,
                                         const std::vector<float>& additive_af_v,
                                         const Eigen::VectorXf& Xt_Vi_y,
                                         const Eigen::VectorXf& xvx_diag,
                                         bool log_pval,
                                         std::vector<std::string>& thr_buf,
                                         MlmaAsyncOutState& out_state,
                                         gcta_io::AsyncSeqWriter& writer)
{
    if (bs <= 0) return;

    int n_active = 1;
    #pragma omp parallel
    {
        const int tid =
        #ifdef _OPENMP
            omp_get_thread_num();
        #else
            0;
        #endif
        const int nt =
        #ifdef _OPENMP
            omp_get_num_threads();
        #else
            1;
        #endif
        #pragma omp single
        {
            n_active = nt;
        }
        const int i_beg = static_cast<int>((static_cast<int64_t>(bs) * tid) / nt);
        const int i_end = static_cast<int>((static_cast<int64_t>(bs) * (tid + 1)) / nt);
        std::string& buf = thr_buf[static_cast<size_t>(tid)];
        buf.clear();
        for (int i = i_beg; i < i_end; ++i) {
            const uint32_t raw           = marker->getRawIndex(exIdx[static_cast<size_t>(i)]);
            const std::string_view chr   = marker->getRawChr(raw);
            const std::string_view name  = marker->getRawName(raw);
            const unsigned         bp    = static_cast<unsigned>(marker->getRawBp(raw));
            const std::string_view a1    = marker->getRawA1(raw);
            const std::string_view a2    = marker->getRawA2(raw);

            float beta_val = 0.0f, se_val = 0.0f;
            double pval_val = 0.0;
            const bool stat_ok = valid_v[static_cast<size_t>(i)] &&
                mlma_snp_stat(Xt_Vi_y[i], xvx_diag[i], log_pval,
                              beta_val, se_val, pval_val);

            append_mlma_line(buf, chr, name, bp, a1, a2, stat_ok,
                             static_cast<double>(additive_af_v[static_cast<size_t>(i)]),
                             static_cast<double>(beta_val),
                             static_cast<double>(se_val),
                             pval_val);
        }
    }

    std::vector<size_t> offsets(static_cast<size_t>(n_active) + 1, 0);
    for (int t = 0; t < n_active; ++t) {
        offsets[static_cast<size_t>(t) + 1] =
            offsets[static_cast<size_t>(t)] + thr_buf[static_cast<size_t>(t)].size();
    }
    const size_t total_bytes = offsets[static_cast<size_t>(n_active)];
    if (total_bytes == 0) return;

    out_state.ensure_slot(writer);
    if (out_state.slot_used > 0 && out_state.slot_used + total_bytes > out_state.slot_cap) {
        out_state.flush(writer);
        out_state.ensure_slot(writer);
    }

    if (out_state.slot_used + total_bytes <= out_state.slot_cap) {
        char* const dst_base = out_state.slot_ptr + out_state.slot_used;
        #pragma omp parallel for schedule(static) num_threads(n_active) if (total_bytes >= 4194304 && n_active > 1)
        for (int t = 0; t < n_active; ++t) {
            const std::string& tb = thr_buf[static_cast<size_t>(t)];
            if (!tb.empty()) {
                std::memcpy(dst_base + offsets[static_cast<size_t>(t)], tb.data(), tb.size());
            }
        }
        out_state.slot_used += total_bytes;
        if (out_state.slot_used >= out_state.slot_cap) {
            out_state.flush(writer);
        }
    } else {
        for (int t = 0; t < n_active; ++t) {
            const std::string& tb = thr_buf[static_cast<size_t>(t)];
            if (!tb.empty()) {
                out_state.append_bytes(writer, tb.data(), tb.size());
            }
        }
    }
}

template <typename XVXDiagFn>
inline void run_mlma_stream_association_impl(const Eigen::VectorXf& Vi_y,
                                             XVXDiagFn&& compute_xvx_diag,
                                             const Eigen::VectorXf& w_sqrt,
                                             Geno* geno,
                                             Marker* marker,
                                             int n,
                                             int block_size,
                                             bool log_pval,
                                             gcta_io::AsyncSeqWriter& writer)
{
    const uint32_t total_m = marker->count_extract();
    LOGGER << "\nStreaming association tests for " << total_m << " SNPs..." << std::endl;

    const int BLOCK = block_size;
    Eigen::MatrixXf X_block(n, BLOCK);
    Eigen::VectorXf Xt_Vi_y(BLOCK);
    Eigen::VectorXf xvx_diag(BLOCK);

    // Unweighted analyses (the common case) skip the per-column w_sqrt multiply.
    bool unit_weights = true;
    for (int s = 0; s < n; ++s) {
        if (std::abs(w_sqrt[s] - 1.0f) > 1.0e-7f) {
            unit_weights = false;
            break;
        }
    }

    const float* const vi_y_ptr = Vi_y.data();
    const float* const w_ptr    = w_sqrt.data();

    int  snp_done = 0;
    int  last_pct = -1;

    std::vector<uint8_t> valid_v(BLOCK, 0);
    std::vector<float>   af_v(BLOCK, 0.0f);
    std::vector<float>   additive_af_v(BLOCK, 0.0f);
    std::vector<float>   x_norm_v(BLOCK, 0.0f);

    const int max_threads =
    #ifdef _OPENMP
        std::max(1, omp_get_max_threads());
    #else
        1;
    #endif
    std::vector<std::string> thr_buf(static_cast<size_t>(max_threads));
    const size_t per_thr_reserve = std::max<size_t>(
        64ULL << 10,
        (static_cast<size_t>(BLOCK) / static_cast<size_t>(max_threads) + 16) * 96);
    for (auto& tb : thr_buf) tb.reserve(per_thr_reserve);

    MlmaAsyncOutState out_state;
    const std::string_view hdr_line = log_pval
        ? std::string_view("Chr\tSNP\tbp\tA1\tA2\tFreq\tb\tse\tlog_p\n")
        : std::string_view("Chr\tSNP\tbp\tA1\tA2\tFreq\tb\tse\tp\n");
    out_state.append_bytes(writer, hdr_line.data(), hdr_line.size());

    auto callback = [&](uintptr_t* buf, std::span<const uint32_t> exIdx) {
        const int bs = static_cast<int>(exIdx.size());

        // Decode genotypes directly into X_block columns as float, fusing
        // Xt_Vi_y and ||X_block.col(i)||^2 while each decoded column is cache-hot.
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < bs; ++i) {
            bool valid = false;
            float af = 0.0f, add_af = 0.0f;
            float* const x_col = X_block.col(i).data();
            geno->getGenoFloat(buf, i, x_col, af, add_af, valid, exIdx[i]);
            if (valid) {
                double dot_vy  = 0.0;
                double norm_sq = 0.0;
                if (unit_weights) {
                    #pragma omp simd reduction(+:dot_vy, norm_sq)
                    for (int s = 0; s < n; ++s) {
                        const float xs = x_col[s];
                        dot_vy  += static_cast<double>(xs) * static_cast<double>(vi_y_ptr[s]);
                        norm_sq += static_cast<double>(xs) * static_cast<double>(xs);
                    }
                } else {
                    #pragma omp simd reduction(+:dot_vy, norm_sq)
                    for (int s = 0; s < n; ++s) {
                        const float xs = x_col[s] * w_ptr[s];
                        x_col[s] = xs;
                        dot_vy  += static_cast<double>(xs) * static_cast<double>(vi_y_ptr[s]);
                        norm_sq += static_cast<double>(xs) * static_cast<double>(xs);
                    }
                }
                Xt_Vi_y[i]  = static_cast<float>(dot_vy);
                x_norm_v[i] = static_cast<float>(norm_sq);
            } else {
                std::memset(x_col, 0, static_cast<size_t>(n) * sizeof(float));
                Xt_Vi_y[i]  = 0.0f;
                x_norm_v[i] = 0.0f;
            }
            valid_v[i]       = static_cast<uint8_t>(valid);
            af_v[i]          = af;
            additive_af_v[i] = add_af;
        }

        if constexpr (std::invocable<XVXDiagFn, Eigen::MatrixXf&, int, Eigen::VectorXf&, const float*>) {
            compute_xvx_diag(X_block, bs, xvx_diag, x_norm_v.data());
        } else {
            compute_xvx_diag(X_block, bs, xvx_diag);
        }

        format_and_buffer_mlma_block(bs, exIdx, marker, valid_v, additive_af_v,
                                     Xt_Vi_y, xvx_diag, log_pval,
                                     thr_buf, out_state, writer);

        snp_done += bs;
        const int cur_pct = (total_m > 0)
            ? static_cast<int>((uint64_t)snp_done * 100 / total_m) : 100;
        if (cur_pct != last_pct) {
            LOGGER.p(0, std::to_string(snp_done) + " / " + std::to_string(total_m)
                        + " SNPs (" + std::to_string(cur_pct) + "%)");
            last_pct = cur_pct;
        }
    };

    std::vector<uint32_t> extractIndex(total_m);
    std::iota(extractIndex.begin(), extractIndex.end(), 0u);
    geno->loopDouble(extractIndex, BLOCK,
                     /*bMakeGeno*/   true,
                     /*bGenoCenter*/ true,
                     /*bGenoStd*/    false,
                     /*bMakeMiss*/   false,
                     {callback});

    out_state.flush(writer);
}

// Int8 Woodbury streaming association path: stores raw additive BED genotypes
// in int8_t (1 byte/sample/SNP instead of 4 bytes/sample/SNP) and applies
// mean-centering and sparse missing-genotype corrections algebraically.
// When fast_mlma != FastMlmaMode::Off, uses prebuilt_q_uk if already streamed
// directly from TUN3, or quantizes Uk into K-tiled INT8 slices and computes
// U_k^T G_block_i8 directly via u8s8s32 GEMM.
inline void run_mlma_stream_association_woodbury_i8(const WoodburyMLMACache& wb,
                                                    const Eigen::VectorXf& Vi_y,
                                                    const Eigen::VectorXf& w_sqrt,
                                                    Geno* geno,
                                                    Marker* marker,
                                                    int n,
                                                    int block_size,
                                                    bool log_pval,
                                                    gcta_io::AsyncSeqWriter& writer,
                                                    FastMlmaMode fast_mlma = FastMlmaMode::Off,
                                                    std::optional<QuantizedWoodburyUk>* prebuilt_q_uk = nullptr,
                                                    const MlmaTuningOptions& tuning = {},
                                                    MlmaProfileStats* prof = nullptr)
{
    using Clock = std::chrono::steady_clock;
    const uint32_t total_m = marker->count_extract();
    const bool use_fast_i8 = (fast_mlma != FastMlmaMode::Off);
    LOGGER << "\nStreaming association tests for " << total_m << " SNPs ("
           << (use_fast_i8
               ? (std::string("fast-mlma ") + fast_mlma_mode_name(fast_mlma) + " u8s8s32 Woodbury path")
               : std::string("int8 Woodbury path"))
           << ")..." << std::endl;

    bool unit_weights = true;
    for (int s = 0; s < n; ++s) {
        if (std::abs(w_sqrt[s] - 1.0f) > 1.0e-7f) {
            unit_weights = false;
            break;
        }
    }

    const Eigen::VectorXf vw = unit_weights ? Vi_y : Vi_y.cwiseProduct(w_sqrt);
    const float* vw_ptr = vw.data();
    const double S_vw   = vw.cast<double>().sum();

    Eigen::VectorXd w2;
    double S_w2 = static_cast<double>(n);
    if (!unit_weights) {
        w2   = w_sqrt.cast<double>().array().square().matrix();
        S_w2 = w2.sum();
    }
    const double* w2_ptr = unit_weights ? nullptr : w2.data();

    const int max_threads =
    #ifdef _OPENMP
        std::max(1, omp_get_max_threads());
    #else
        1;
    #endif

    Eigen::VectorXf u_sum;
    QuantizedWoodburyUk q_uk;
    if (use_fast_i8) {
        const bool from_prebuilt = (prebuilt_q_uk != nullptr && prebuilt_q_uk->has_value());
        if (from_prebuilt) {
            q_uk = std::move(**prebuilt_q_uk);
            prebuilt_q_uk->reset();
        } else {
            const auto t_qb0 = prof ? Clock::now() : Clock::time_point{};
            q_uk = build_quantized_woodbury_uk(wb, w_sqrt, unit_weights, S_w2, fast_mlma, tuning.q_rows);
            if (prof) {
                prof->q_build_s += std::chrono::duration<double>(Clock::now() - t_qb0).count();
            }
            // Free float32 Uk_f immediately after quantization to cut resident memory
            // before optional AOCL pre-reordered Q buffers.
            const_cast<WoodburyMLMACache&>(wb).Uk_f.resize(0, 0);
        }
        if (gcta_gpu::has_int8_imma()) {
            bool has_lo_tiles = false;
            for (const auto& t : q_uk.tiles) {
                if (t.has_lo_refine && t.Q_lo_refine) {
                    has_lo_tiles = true;
                    break;
                }
            }
            const auto t_qr0 = prof ? Clock::now() : Clock::time_point{};
            q_uk.gpu_cache = gcta_gpu::create_woodbury_gpu_cache(q_uk, has_lo_tiles);
            if (prof) {
                prof->q_reorder_s += std::chrono::duration<double>(Clock::now() - t_qr0).count();
            }
        }
        if (!q_uk.gpu_cache || !q_uk.gpu_cache->valid()) {
            convert_quantized_woodbury_kn_to_cpu_layout(q_uk);
            const bool do_reorder_q =
                (tuning.reorder_q == MlmaReorderPolicy::On) ||
                (tuning.reorder_q == MlmaReorderPolicy::Auto &&
                 should_auto_reorder_woodbury_uk(q_uk, total_m, block_size));
            if (do_reorder_q) {
                bool include_lo_refine = (tuning.reorder_q == MlmaReorderPolicy::On);
                const uint64_t lo_bytes = static_cast<uint64_t>(estimate_quantized_woodbury_lo_reorder_bytes(q_uk));
                if (tuning.reorder_q == MlmaReorderPolicy::Auto && lo_bytes > 0) {
                    const uint64_t hi_bytes = static_cast<uint64_t>(estimate_quantized_woodbury_reorder_bytes(q_uk));
                    const uint64_t avail = detect_available_memory_bytes();
                    constexpr uint64_t kLoHeadroomReserve = 4ULL << 30;
                    if (avail > kLoHeadroomReserve + hi_bytes + 2ULL * lo_bytes) {
                        include_lo_refine = true;
                    }
                }
                const auto t_qr0 = prof ? Clock::now() : Clock::time_point{};
                reorder_quantized_woodbury_uk(q_uk, include_lo_refine);
                if (prof) {
                    prof->q_reorder_s += std::chrono::duration<double>(Clock::now() - t_qr0).count();
                }
            }
        }
        const size_t resolved_p_mb = resolve_mlma_p_budget_bytes(tuning.p_budget_mb, max_threads) >> 20;
        if (prof) {
            prof->q_tiles = static_cast<int>(q_uk.tiles.size());
            prof->p_budget_mb = static_cast<int>(resolved_p_mb);
        }
        std::string reord_msg;
        if (q_uk.total_q_reordered_bytes() > 0) {
            reord_msg += ", Q_reordered_mem=" + std::format("{:.3f}",
                static_cast<double>(q_uk.total_q_reordered_bytes()) / (1024.0 * 1024.0 * 1024.0)) + " GiB";
        }
        if (q_uk.gpu_cache && q_uk.gpu_cache->valid()) {
            reord_msg += ", Q_gpu_vram=" + std::format("{:.3f}",
                static_cast<double>(q_uk.gpu_cache->vram_bytes()) / (1024.0 * 1024.0 * 1024.0)) + " GiB";
            if (q_uk.gpu_cache->host_fallback_bytes() > 0) {
                reord_msg += ", Q_gpu_host_overflow=" + std::format("{:.3f}",
                    static_cast<double>(q_uk.gpu_cache->host_fallback_bytes()) / (1024.0 * 1024.0 * 1024.0)) + " GiB";
            }
        }
        LOGGER << "Fast MLMA quantized Uk (" << fast_mlma_mode_name(fast_mlma)
               << (from_prebuilt ? ", direct/streamed" : "")
               << "): k=" << q_uk.k
               << ", tiles=" << q_uk.tiles.size()
               << ", Q_mem=" << std::format("{:.3f}", static_cast<double>(q_uk.total_q_bytes()) / (1024.0 * 1024.0 * 1024.0))
               << " GiB" << reord_msg
               << ", P_budget=" << resolved_p_mb << " MiB"
               << ", delta_quant=" << std::format("{:.3e}", q_uk.delta_quant)
               << "." << std::endl;
    } else {
        // Compute u_sum = Uk_f * w_sqrt in double precision without materializing
        // a 40+ GB MatrixXd temporary (which Eigen's Uk_f.cast<double>() * w_sqrt
        // risks under EIGEN_USE_BLAS).
        const int k_wb = static_cast<int>(wb.Uk_f.rows());
        u_sum.resize(k_wb);
        if (k_wb > 0) {
            const float* const uk_base = wb.Uk_f.data();
            const float* const w_ptr   = w_sqrt.data();
            const size_t k_pad64 = (static_cast<size_t>(k_wb) + 7) / 8 * 8;
            std::vector<double> thr_sum(static_cast<size_t>(max_threads) * k_pad64, 0.0);
            int n_act = 1;
            #pragma omp parallel
            {
                const int tid =
                #ifdef _OPENMP
                    omp_get_thread_num();
                #else
                    0;
                #endif
                #pragma omp single
                {
                    n_act =
                    #ifdef _OPENMP
                        omp_get_num_threads();
                    #else
                        1;
                    #endif
                }
                double* const lsum = thr_sum.data() + static_cast<size_t>(tid) * k_pad64;
                if (unit_weights) {
                    #pragma omp for schedule(static)
                    for (int s = 0; s < n; ++s) {
                        const float* const uk_col = uk_base + static_cast<size_t>(s) * static_cast<size_t>(k_wb);
                        #pragma omp simd
                        for (int r = 0; r < k_wb; ++r) {
                            lsum[r] += static_cast<double>(uk_col[r]);
                        }
                    }
                } else {
                    #pragma omp for schedule(static)
                    for (int s = 0; s < n; ++s) {
                        const float* const uk_col = uk_base + static_cast<size_t>(s) * static_cast<size_t>(k_wb);
                        const double ws = static_cast<double>(w_ptr[s]);
                        #pragma omp simd
                        for (int r = 0; r < k_wb; ++r) {
                            lsum[r] += static_cast<double>(uk_col[r]) * ws;
                        }
                    }
                }
            }
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < k_wb; ++r) {
                double acc = 0.0;
                for (int t = 0; t < n_act; ++t) {
                    acc += thr_sum[static_cast<size_t>(t) * k_pad64 + static_cast<size_t>(r)];
                }
                u_sum[r] = static_cast<float>(acc);
            }
        }
    }

    const bool use_gpu_pipe = (use_fast_i8 && q_uk.gpu_cache && q_uk.gpu_cache->valid());
    const int PIPE_BLOCK = (use_gpu_pipe && tuning.block_size == 0 && block_size >= 4096)
        ? std::max(2048, ((block_size / 2) / 64) * 64)
        : block_size;
    // Pad column stride to 64 bytes (avoiding 4096-byte multiples that cause
    // Zen 4 L1D cache-set aliasing) and allocate uninitialized without serial
    // zero-fill so parallel decode first-touches pages cleanly.
    int ldG = (n + 63) / 64 * 64;
    if (ldG % 4096 == 0) ldG += 64;
    const size_t g_block_bytes = static_cast<size_t>(ldG) * static_cast<size_t>(PIPE_BLOCK);

    struct DecodedSlot {
        HugeAlignedBuffer<int8_t> G_i8;
        std::unique_ptr<gcta_gpu::ScopedHostPin> pin;
        std::vector<uint32_t> exIdx;
        std::vector<uint8_t> valid_v;
        std::vector<float> af_v;
        std::vector<float> additive_af_v;
        std::vector<float> mu_v;
        std::vector<float> x_norm_v;
        Eigen::VectorXf Xt_Vi_y;
        std::vector<std::vector<int>> snp_miss_samples;
        int bs = 0;
        int block_has_miss = 0;
        int n_valid = 0;
        std::vector<int> compact_idx;
        std::vector<float> compact_mu;
        std::vector<float> compact_x_norm;
        Eigen::VectorXf compact_xt_vi_y;
    };
    auto init_slot = [&](DecodedSlot& sl, bool try_pin) -> bool {
        sl.G_i8 = make_huge_aligned_uninitialized<int8_t>(g_block_bytes);
        if (g_block_bytes > 0 && !sl.G_i8) return false;
        if (try_pin && g_block_bytes > 0) {
            sl.pin = std::make_unique<gcta_gpu::ScopedHostPin>(sl.G_i8.get(), g_block_bytes);
        }
        sl.valid_v.assign(static_cast<size_t>(PIPE_BLOCK), 0);
        sl.af_v.assign(static_cast<size_t>(PIPE_BLOCK), 0.0f);
        sl.additive_af_v.assign(static_cast<size_t>(PIPE_BLOCK), 0.0f);
        sl.mu_v.assign(static_cast<size_t>(PIPE_BLOCK), 0.0f);
        sl.x_norm_v.assign(static_cast<size_t>(PIPE_BLOCK), 0.0f);
        sl.Xt_Vi_y.resize(PIPE_BLOCK);
        sl.snp_miss_samples.resize(static_cast<size_t>(PIPE_BLOCK));
        sl.compact_idx.assign(static_cast<size_t>(PIPE_BLOCK), 0);
        sl.compact_mu.assign(static_cast<size_t>(PIPE_BLOCK), 0.0f);
        sl.compact_x_norm.assign(static_cast<size_t>(PIPE_BLOCK), 0.0f);
        sl.compact_xt_vi_y.resize(PIPE_BLOCK);
        return true;
    };

    std::array<DecodedSlot, 2> slots;
    if (!init_slot(slots[0], use_gpu_pipe)) {
        LOGGER.e(0, "Failed to allocate int8 genotype streaming block.");
    }
    const int n_pad64 = (n + 63) & ~63;
    bool pipe_active = use_gpu_pipe && init_slot(slots[1], true) &&
                       q_uk.gpu_cache->begin_async_pipeline(PIPE_BLOCK, ldG);
    struct AsyncPipeGuard {
        gcta_gpu::WoodburyGpuCache* cache = nullptr;
        bool active = false;
        ~AsyncPipeGuard() {
            if (active && cache) cache->end_async_pipeline();
        }
    } async_pipe_guard{use_gpu_pipe ? q_uk.gpu_cache.get() : nullptr, pipe_active};

    Eigen::VectorXf xvx_diag(PIPE_BLOCK);
    Eigen::MatrixXf UkX_scratch;
    AlignedRawBuffer<float, 64> X_panel_f32;
    HugeAlignedBuffer<int32_t> P_i32;
    AlignedRawBuffer<int32_t, 64> thr_miss_acc;
    HugeAlignedBuffer<int8_t> cand_G_buf;
    HugeAlignedBuffer<int32_t> P_hi_cand;
    HugeAlignedBuffer<int32_t> P_lo_cand;
    std::vector<float> scratch_A_f32, scratch_B_f32, scratch_C_f32;
    std::vector<double> ukx_norm_sq(static_cast<size_t>(PIPE_BLOCK), 0.0);
    std::vector<double> ukx_norm_sq_hi(static_cast<size_t>(PIPE_BLOCK), 0.0);

    std::vector<int>     compact_dst(static_cast<size_t>(PIPE_BLOCK));
    std::vector<int>     compact_src(static_cast<size_t>(PIPE_BLOCK));
    std::vector<uint8_t> compact_valid(static_cast<size_t>(PIPE_BLOCK), 1);
    Eigen::VectorXf      compact_xvx(PIPE_BLOCK);

    int snp_done = 0;
    int last_pct = -1;
    if (prof) {
        prof->block_size = PIPE_BLOCK;
    }

    std::vector<std::string> thr_buf(static_cast<size_t>(max_threads));
    const size_t per_thr_reserve = std::max<size_t>(
        64ULL << 10,
        (static_cast<size_t>(PIPE_BLOCK) / static_cast<size_t>(max_threads) + 16) * 96);
    for (auto& tb : thr_buf) tb.reserve(per_thr_reserve);

    MlmaAsyncOutState out_state;
    const std::string_view hdr_line = log_pval
        ? std::string_view("Chr\tSNP\tbp\tA1\tA2\tFreq\tb\tse\tlog_p\n")
        : std::string_view("Chr\tSNP\tbp\tA1\tA2\tFreq\tb\tse\tp\n");
    out_state.append_bytes(writer, hdr_line.data(), hdr_line.size());

    // Persistent uninitialized per-thread miss_bits scratch: bed_simd::decode_i8
    // only writes/zeroes miss_bits when a SNP has missing calls (nmiss > 0), so
    // post-Beagle 0%-missing runs never fault or memset these pages at all.
    const int num_words = (n + 63) / 64;
    const size_t miss_words_stride = (static_cast<size_t>(std::max(geno->getMissPtrSize(), num_words)) + 7) / 8 * 8;
    AlignedRawBuffer<uintptr_t, 64> thr_miss_buf(
        static_cast<size_t>(max_threads) * miss_words_stride);

    bool has_refine_tile = false;
    if (use_fast_i8 && q_uk.mode == FastMlmaMode::Adaptive) {
        for (const auto& t : q_uk.tiles) {
            if (t.has_lo_refine) {
                has_refine_tile = true;
                break;
            }
        }
    }
    const bool use_batch_adaptive = has_refine_tile;

    struct PendingMlmaBlock {
        std::vector<uint32_t> exIdx;
        std::vector<uint8_t>  valid_v;
        std::vector<float>    additive_af_v;
        Eigen::VectorXf       Xt_Vi_y;
        Eigen::VectorXf       xvx_diag;
    };
    uint64_t refine_g_cap_bytes = 2ULL << 30;
    const uint64_t avail_ref = detect_available_memory_bytes();
    if (avail_ref > (16ULL << 30)) {
        refine_g_cap_bytes = std::clamp<uint64_t>(
            (avail_ref - (8ULL << 30)) / 10ULL, 2ULL << 30, 16ULL << 30);
    }
    const int max_cands_by_mem = static_cast<int>(
        std::max<size_t>(256, static_cast<size_t>(refine_g_cap_bytes) / std::max<size_t>(1, static_cast<size_t>(ldG))));
    // Align the candidate flush threshold with ~90% of a single L3-resident refine
    // P_i32 pass so adding one block's ~3.5% candidates typically executes in 1 pass
    // inside refine_adaptive_batch_fast_i8 without splitting into smaller sub-batches.
    size_t max_ref_ldP = 64;
    for (const auto& t : q_uk.tiles) {
        if (!t.has_lo_refine) continue;
        int ldp_t = ((t.r_count + 15) / 16) * 16;
        if ((static_cast<size_t>(ldp_t) * sizeof(int32_t)) % 4096 == 0) ldp_t += 16;
        max_ref_ldP = std::max(max_ref_ldP, static_cast<size_t>(std::max(t.r_count, ldp_t)));
    }
    const size_t ref_l3_cols = resolve_mlma_p_budget_bytes(tuning.p_budget_mb, max_threads) /
                               (max_ref_ldP * sizeof(int32_t));
    const int max_cands_by_l3 = std::clamp(
        static_cast<int>(((ref_l3_cols * 9ULL / 10ULL) / 64ULL) * 64ULL), 256, 16384);
    const int refine_batch_target = std::clamp(
        std::min(std::max(2048, 64 * max_threads), max_cands_by_l3),
        256, std::min(16384, max_cands_by_mem));

    std::vector<PendingMlmaBlock> pending_blocks;
    int cand_count = 0;
    int cand_cap = 0;
    bool batch_has_miss = false;
    std::vector<int> cand_blk_idx;
    std::vector<int> cand_local_j;
    std::vector<float> cand_mu;
    std::vector<float> cand_x_norm;
    std::vector<double> cand_ukx_hi;
    std::vector<std::vector<int>> cand_miss_samples;
    std::vector<float> cand_xvx_out;

    auto flush_pending_adaptive = [&]() {
        if (pending_blocks.empty()) return;
        if (cand_count > 0) {
            refine_adaptive_batch_fast_i8(
                wb, q_uk, cand_G_buf.data(), ldG, cand_count,
                cand_mu, cand_x_norm, cand_ukx_hi, cand_miss_samples, batch_has_miss,
                cand_xvx_out, P_hi_cand, P_lo_cand, thr_miss_acc,
                scratch_A_f32, scratch_B_f32, scratch_C_f32, prof);
            for (int c = 0; c < cand_count; ++c) {
                pending_blocks[static_cast<size_t>(cand_blk_idx[static_cast<size_t>(c)])]
                    .xvx_diag[cand_local_j[static_cast<size_t>(c)]] = cand_xvx_out[static_cast<size_t>(c)];
            }
        }
        const auto t_fmt0 = prof ? Clock::now() : Clock::time_point{};
        for (const auto& blk : pending_blocks) {
            const int blk_bs = static_cast<int>(blk.exIdx.size());
            format_and_buffer_mlma_block(blk_bs, blk.exIdx, marker, blk.valid_v, blk.additive_af_v,
                                         blk.Xt_Vi_y, blk.xvx_diag, log_pval,
                                         thr_buf, out_state, writer);
        }
        if (prof) {
            prof->format_write_s += std::chrono::duration<double>(Clock::now() - t_fmt0).count();
        }
        pending_blocks.clear();
        cand_count = 0;
        batch_has_miss = false;
        cand_blk_idx.clear();
        cand_local_j.clear();
        cand_mu.clear();
        cand_x_norm.clear();
        cand_ukx_hi.clear();
        cand_miss_samples.clear();
    };

    struct BlockCandMeta {
        int col_in_g = 0;
        int orig_j = 0;
        float mu = 0.0f;
        float x_norm = 0.0f;
        double ukx_hi = 0.0;
    };
    std::vector<BlockCandMeta> block_cands;

    auto decode_into_slot = [&](DecodedSlot& sl, uintptr_t* buf, std::span<const uint32_t> exIdx) {
        const int bs = static_cast<int>(exIdx.size());
        sl.bs = bs;
        sl.exIdx.assign(exIdx.begin(), exIdx.end());
        int block_has_miss = 0;

        const auto t_dec0 = prof ? Clock::now() : Clock::time_point{};
        #pragma omp parallel reduction(|:block_has_miss)
        {
            const int tid =
            #ifdef _OPENMP
                omp_get_thread_num();
            #else
                0;
            #endif
            uintptr_t* const miss_ptr = thr_miss_buf.data() + static_cast<size_t>(tid) * miss_words_stride;

            #pragma omp for schedule(static)
            for (int i = 0; i < bs; ++i) {
                bool valid = false;
                float af = 0.0f, add_af = 0.0f;
                double mu = 0.0;
                uint32_t nValidN = 0;
                int8_t* col_i8 = sl.G_i8.get() + static_cast<size_t>(i) * static_cast<size_t>(ldG);

                // Single fused pass over the raw .bed record: int8 column,
                // exact (c0,c1,c2,c_miss), sum g*vw (+ w2 sums when weighted)
                // and the sparse missing list -- no re-scan of col_i8, and no
                // missing-bitmask work at all when the SNP has no missing calls.
                BedI8Fused fz;
                fz.vw = vw_ptr;
                fz.w2 = unit_weights ? nullptr : w2_ptr;
                sl.snp_miss_samples[i].clear();
                fz.miss_list = &sl.snp_miss_samples[i];
                geno->getGenoInt8_bed(buf, i, col_i8, af, add_af, mu, nValidN,
                                      miss_ptr, valid, exIdx[i], &fz);
                sl.valid_v[i]       = static_cast<uint8_t>(valid);
                sl.af_v[i]          = af;
                sl.additive_af_v[i] = add_af;
                sl.mu_v[i]          = static_cast<float>(mu);

                if (!valid) {
                    sl.snp_miss_samples[i].clear();
                    sl.Xt_Vi_y[i]  = 0.0f;
                    sl.x_norm_v[i] = 0.0f;
                    continue;
                }
                if (n_pad64 > n && ldG >= n_pad64) {
                    std::memset(col_i8 + n, 0, static_cast<size_t>(n_pad64 - n));
                }

                if (fz.cmiss != 0) {
                    block_has_miss = 1;
                }

                const double miss_vw = (fz.cmiss != 0) ? fz.miss_vw : 0.0;
                sl.Xt_Vi_y[i] = static_cast<float>(fz.dot_vw - mu * (S_vw - miss_vw));
                if (unit_weights) {
                    const int64_t c2 = static_cast<int64_t>(fz.c2);
                    const int64_t c1 = static_cast<int64_t>(fz.c1);
                    const int64_t c0 = static_cast<int64_t>(nValidN) - c1 - c2;
                    const double a0 = static_cast<double>(static_cast<float>(-mu));
                    const double a1 = static_cast<double>(static_cast<float>(1.0 - mu));
                    const double a2 = static_cast<double>(static_cast<float>(2.0 - mu));
                    const double x_norm_d = static_cast<double>(c0) * a0 * a0
                                          + static_cast<double>(c1) * a1 * a1
                                          + static_cast<double>(c2) * a2 * a2;
                    sl.x_norm_v[i] = static_cast<float>(x_norm_d);
                } else {
                    const double miss_w2 = (fz.cmiss != 0) ? fz.miss_w2 : 0.0;
                    const double x_norm_d =
                        fz.dot2_w2 - 2.0 * mu * fz.dot_w2 + mu * mu * (S_w2 - miss_w2);
                    sl.x_norm_v[i] = static_cast<float>(std::max(0.0, x_norm_d));
                }
            }
        }
        sl.block_has_miss = block_has_miss;
        if (prof) {
            prof->decode_s += std::chrono::duration<double>(Clock::now() - t_dec0).count();
        }
    };

    const bool use_adaptive = use_fast_i8 && (q_uk.mode == FastMlmaMode::Adaptive);

    auto prepare_slot = [&](DecodedSlot& sl) {
        const int bs = sl.bs;
        int8_t* const G_ptr = sl.G_i8.get();
        int n_valid = 0;
        for (int i = 0; i < bs; ++i) {
            if (sl.valid_v[i]) ++n_valid;
        }
        sl.n_valid = n_valid;
        if (n_valid <= 0 || n_valid >= bs) return;

        // In-place tail-swap compaction: leave valid SNPs in [0, n_valid) untouched
        // and move only valid SNPs from [n_valid, bs) into the invalid slots of [0, n_valid).
        // Because Woodbury xvx_diag computation is column-order-independent and
        // compact_idx scatters results back, this reduces copied columns from O(n_valid)
        // to min(n_invalid, n_valid) and makes all (dst, src) moves pairwise disjoint.
        int n_moves = 0;
        int tail = n_valid;
        for (int dst = 0; dst < n_valid; ++dst) {
            if (sl.valid_v[dst]) {
                sl.compact_idx[static_cast<size_t>(dst)]    = dst;
                sl.compact_mu[static_cast<size_t>(dst)]     = sl.mu_v[dst];
                sl.compact_x_norm[static_cast<size_t>(dst)] = sl.x_norm_v[dst];
                sl.compact_xt_vi_y[dst]                     = sl.Xt_Vi_y[dst];
            } else {
                while (!sl.valid_v[tail]) ++tail;
                const int src = tail++;
                sl.compact_idx[static_cast<size_t>(dst)]     = src;
                sl.compact_mu[static_cast<size_t>(dst)]      = sl.mu_v[src];
                sl.compact_x_norm[static_cast<size_t>(dst)]  = sl.x_norm_v[src];
                sl.compact_xt_vi_y[dst]                      = sl.Xt_Vi_y[src];
                compact_dst[static_cast<size_t>(n_moves)] = dst;
                compact_src[static_cast<size_t>(n_moves)] = src;
                ++n_moves;
            }
        }
        if (n_moves > 0) {
            const size_t copy_bytes = static_cast<size_t>(std::min(ldG, n_pad64));
            #pragma omp parallel for schedule(static) if (n_moves >= 4 && n >= 4096)
            for (int m = 0; m < n_moves; ++m) {
                const int dst = compact_dst[static_cast<size_t>(m)];
                const int src = compact_src[static_cast<size_t>(m)];
                std::memcpy(G_ptr + static_cast<size_t>(dst) * static_cast<size_t>(ldG),
                            G_ptr + static_cast<size_t>(src) * static_cast<size_t>(ldG),
                            copy_bytes);
                if (sl.block_has_miss != 0) {
                    sl.snp_miss_samples[static_cast<size_t>(dst)].swap(
                        sl.snp_miss_samples[static_cast<size_t>(src)]);
                }
            }
        }
    };

    auto finalize_slot_xvx = [&](DecodedSlot& sl) {
        const int bs = sl.bs;
        const int n_valid = sl.n_valid;
        const int block_has_miss = sl.block_has_miss;
        int8_t* const G_ptr = sl.G_i8.get();
        const std::span<const uint32_t> exIdx(sl.exIdx);

        if (n_valid == 0) {
            xvx_diag.head(bs).setZero();
        } else if (n_valid == bs) {
            if (use_adaptive && !use_batch_adaptive) {
                refine_adaptive_candidates_fast_i8(
                    wb, q_uk, G_ptr, ldG, bs,
                    sl.valid_v, sl.mu_v, sl.x_norm_v, sl.Xt_Vi_y, sl.snp_miss_samples,
                    ukx_norm_sq_hi, xvx_diag, block_has_miss != 0,
                    cand_G_buf, P_hi_cand, P_lo_cand, thr_miss_acc,
                    scratch_A_f32, scratch_B_f32, scratch_C_f32, prof);
            }
        } else {
            if (use_adaptive && !use_batch_adaptive) {
                refine_adaptive_candidates_fast_i8(
                    wb, q_uk, G_ptr, ldG, n_valid,
                    compact_valid, sl.compact_mu, sl.compact_x_norm, sl.compact_xt_vi_y, sl.snp_miss_samples,
                    ukx_norm_sq_hi, compact_xvx, block_has_miss != 0,
                    cand_G_buf, P_hi_cand, P_lo_cand, thr_miss_acc,
                    scratch_A_f32, scratch_B_f32, scratch_C_f32, prof);
            }
            xvx_diag.head(bs).setZero();
            for (int c = 0; c < n_valid; ++c) {
                xvx_diag[sl.compact_idx[static_cast<size_t>(c)]] = compact_xvx[c];
            }
        }

        if (use_batch_adaptive) {
            block_cands.clear();
            if (n_valid == bs) {
                for (int j = 0; j < bs; ++j) {
                    if (!sl.valid_v[j]) continue;
                    const double num = static_cast<double>(sl.Xt_Vi_y[j]);
                    const double den = static_cast<double>(xvx_diag[j]);
                    if ((den <= 0.0 && num != 0.0) || (den > 0.0 && (num * num / den) >= 4.5)) {
                        block_cands.push_back({j, j, sl.mu_v[j], sl.x_norm_v[j], ukx_norm_sq_hi[j]});
                    }
                }
            } else if (n_valid > 0) {
                for (int c = 0; c < n_valid; ++c) {
                    const double num = static_cast<double>(sl.compact_xt_vi_y[c]);
                    const double den = static_cast<double>(compact_xvx[c]);
                    if ((den <= 0.0 && num != 0.0) || (den > 0.0 && (num * num / den) >= 4.5)) {
                        block_cands.push_back({c, sl.compact_idx[static_cast<size_t>(c)],
                                               sl.compact_mu[static_cast<size_t>(c)],
                                               sl.compact_x_norm[static_cast<size_t>(c)],
                                               ukx_norm_sq_hi[static_cast<size_t>(c)]});
                    }
                }
            }

            if (pending_blocks.empty() && block_cands.empty()) {
                const auto t_fmt0 = prof ? Clock::now() : Clock::time_point{};
                format_and_buffer_mlma_block(bs, exIdx, marker, sl.valid_v, sl.additive_af_v,
                                             sl.Xt_Vi_y, xvx_diag, log_pval,
                                             thr_buf, out_state, writer);
                if (prof) {
                    prof->format_write_s += std::chrono::duration<double>(Clock::now() - t_fmt0).count();
                }
            } else {
                const int m_new = static_cast<int>(block_cands.size());
                if (cand_count > 0 && cand_count + m_new > cand_cap) {
                    flush_pending_adaptive();
                }
                const int blk_id = static_cast<int>(pending_blocks.size());
                PendingMlmaBlock blk;
                blk.exIdx.assign(exIdx.begin(), exIdx.end());
                blk.valid_v.assign(sl.valid_v.begin(), sl.valid_v.begin() + bs);
                blk.additive_af_v.assign(sl.additive_af_v.begin(), sl.additive_af_v.begin() + bs);
                blk.Xt_Vi_y = sl.Xt_Vi_y.head(bs);
                blk.xvx_diag = xvx_diag.head(bs);
                pending_blocks.push_back(std::move(blk));

                if (m_new > 0) {
                    const int need_cap = std::max(refine_batch_target, cand_count + m_new);
                    if (need_cap > cand_cap) {
                        cand_cap = need_cap;
                        cand_G_buf.resize(static_cast<size_t>(ldG) * static_cast<size_t>(cand_cap));
                    }
                    const int base_c = cand_count;
                    cand_blk_idx.resize(static_cast<size_t>(base_c + m_new));
                    cand_local_j.resize(static_cast<size_t>(base_c + m_new));
                    cand_mu.resize(static_cast<size_t>(base_c + m_new));
                    cand_x_norm.resize(static_cast<size_t>(base_c + m_new));
                    cand_ukx_hi.resize(static_cast<size_t>(base_c + m_new));
                    cand_miss_samples.resize(static_cast<size_t>(base_c + m_new));

                    #pragma omp parallel for schedule(static) if (m_new >= 4)
                    for (int t = 0; t < m_new; ++t) {
                        const BlockCandMeta& m = block_cands[static_cast<size_t>(t)];
                        const size_t dst_c = static_cast<size_t>(base_c + t);
                        int8_t* const dst_col = cand_G_buf.data() + dst_c * static_cast<size_t>(ldG);
                        std::memcpy(dst_col,
                                    G_ptr + static_cast<size_t>(m.col_in_g) * static_cast<size_t>(ldG),
                                    static_cast<size_t>(n));
                        const int n_pad16 = (n + 15) & ~15;
                        if (n_pad16 > n && ldG >= n_pad16) {
                            std::memset(dst_col + n, 0, static_cast<size_t>(n_pad16 - n));
                        }
                        cand_blk_idx[dst_c] = blk_id;
                        cand_local_j[dst_c] = m.orig_j;
                        cand_mu[dst_c]      = m.mu;
                        cand_x_norm[dst_c]  = m.x_norm;
                        cand_ukx_hi[dst_c]  = m.ukx_hi;
                        if (block_has_miss != 0 && !sl.snp_miss_samples[static_cast<size_t>(m.col_in_g)].empty()) {
                            cand_miss_samples[dst_c] = sl.snp_miss_samples[static_cast<size_t>(m.col_in_g)];
                        } else {
                            cand_miss_samples[dst_c].clear();
                        }
                    }
                    if (block_has_miss != 0) {
                        for (int t = 0; t < m_new; ++t) {
                            if (!cand_miss_samples[static_cast<size_t>(base_c + t)].empty()) {
                                batch_has_miss = true;
                                break;
                            }
                        }
                    }
                    cand_count += m_new;
                }

                if (cand_count >= refine_batch_target || pending_blocks.size() >= 64) {
                    flush_pending_adaptive();
                }
            }
            if (prof) {
                ++prof->blocks;
                prof->valid_snps += static_cast<uint64_t>(n_valid);
                prof->total_snps += static_cast<uint64_t>(bs);
            }
        } else {
            const auto t_fmt0 = prof ? Clock::now() : Clock::time_point{};
            format_and_buffer_mlma_block(bs, exIdx, marker, sl.valid_v, sl.additive_af_v,
                                         sl.Xt_Vi_y, xvx_diag, log_pval,
                                         thr_buf, out_state, writer);
            if (prof) {
                prof->format_write_s += std::chrono::duration<double>(Clock::now() - t_fmt0).count();
                ++prof->blocks;
                prof->valid_snps += static_cast<uint64_t>(n_valid);
                prof->total_snps += static_cast<uint64_t>(bs);
            }
        }

        snp_done += bs;
        const int cur_pct = (total_m > 0)
            ? static_cast<int>((uint64_t)snp_done * 100 / total_m) : 100;
        if (cur_pct != last_pct) {
            LOGGER.p(0, std::to_string(snp_done) + " / " + std::to_string(total_m)
                        + " SNPs (" + std::to_string(cur_pct) + "%)");
            last_pct = cur_pct;
        }
    };

    auto run_sync_xvx_prepared = [&](DecodedSlot& sl) {
        const int bs = sl.bs;
        const int n_valid = sl.n_valid;
        if (n_valid > 0) {
            const bool compacted = (n_valid < bs);
            const auto& v_ref = compacted ? compact_valid : sl.valid_v;
            const auto& mu_ref = compacted ? sl.compact_mu : sl.mu_v;
            const auto& xn_ref = compacted ? sl.compact_x_norm : sl.x_norm_v;
            Eigen::VectorXf& out_xvx = compacted ? compact_xvx : xvx_diag;
            if (use_fast_i8) {
                woodbury_xvx_diag_block_fast_i8(wb, q_uk, sl.G_i8.get(), ldG, n_valid,
                                                v_ref, mu_ref, xn_ref, sl.snp_miss_samples,
                                                out_xvx, P_i32,
                                                scratch_A_f32, scratch_B_f32, scratch_C_f32,
                                                sl.block_has_miss != 0, &ukx_norm_sq, &thr_miss_acc,
                                                tuning.p_budget_mb, tuning.snp_tile, prof,
                                                use_adaptive ? &ukx_norm_sq_hi : nullptr);
            } else {
                woodbury_xvx_diag_block_i8(wb, u_sum, w_sqrt, unit_weights,
                                           sl.G_i8.get(), ldG, n_valid,
                                           v_ref, mu_ref, xn_ref, sl.snp_miss_samples,
                                           out_xvx, UkX_scratch, X_panel_f32,
                                           sl.block_has_miss != 0, &ukx_norm_sq,
                                           tuning.sample_tile, tuning.ukx_budget_mb, prof);
            }
        }
        finalize_slot_xvx(sl);
    };

    auto consume_slot = [&](DecodedSlot& sl) {
        prepare_slot(sl);
        run_sync_xvx_prepared(sl);
    };

    auto finish_async_slot = [&](int s) -> bool {
        DecodedSlot& sl = slots[static_cast<size_t>(s)];
        const int cols = sl.n_valid;
        if (cols > 0) {
            const bool compacted = (cols < sl.bs);
            const auto& v_ref = compacted ? compact_valid : sl.valid_v;
            const auto& mu_ref = compacted ? sl.compact_mu : sl.mu_v;
            const auto& xn_ref = compacted ? sl.compact_x_norm : sl.x_norm_v;
            Eigen::VectorXf& out_xvx = compacted ? compact_xvx : xvx_diag;

            std::fill_n(ukx_norm_sq.data(), cols, 0.0);
            if (use_adaptive) {
                std::fill_n(ukx_norm_sq_hi.data(), cols, 0.0);
            }
            if (sl.block_has_miss != 0) {
                woodbury_ensure_miss_buf_fast_i8(q_uk, max_threads, thr_miss_acc);
            }

            const double red_before = prof ? prof->xvx_reduce_s : 0.0;
            const auto t_gpu0 = prof ? Clock::now() : Clock::time_point{};
            const bool ok = q_uk.gpu_cache->finish_async_gemms(
                s, [&](size_t ti, const int32_t* p_host, int ldP) {
                    woodbury_reduce_projected_tile_fast_i8(
                        wb, q_uk, ti, p_host, ldP, 0, cols,
                        v_ref, mu_ref, xn_ref, sl.snp_miss_samples,
                        sl.block_has_miss != 0, ukx_norm_sq,
                        use_adaptive ? &ukx_norm_sq_hi : nullptr,
                        thr_miss_acc, out_xvx, prof);
                });
            if (prof) {
                const double dt = std::chrono::duration<double>(Clock::now() - t_gpu0).count();
                const double red_dt = prof->xvx_reduce_s - red_before;
                prof->xvx_gemm_s += std::max(0.0, dt - red_dt);
            }
            if (!ok) {
                return false;
            }
        }
        finalize_slot_xvx(sl);
        return true;
    };

    std::vector<uint32_t> extractIndex(total_m);
    std::iota(extractIndex.begin(), extractIndex.end(), 0u);

    if (pipe_active) {
        int next_slot = 0;
        int prev_slot = -1;
        bool async_fallback = false;

        auto pipe_callback = [&](uintptr_t* buf, std::span<const uint32_t> exIdx) {
            if (async_fallback) {
                decode_into_slot(slots[0], buf, exIdx);
                consume_slot(slots[0]);
                return;
            }

            const int cur_s = next_slot;
            next_slot ^= 1;

            const auto t_wait0 = prof ? Clock::now() : Clock::time_point{};
            const bool h2d_free = q_uk.gpu_cache->wait_async_h2d_slot(cur_s);
            if (prof) {
                prof->xvx_gemm_s += std::chrono::duration<double>(Clock::now() - t_wait0).count();
            }
            if (!h2d_free) {
                q_uk.gpu_cache->end_async_pipeline();
                async_pipe_guard.active = false;
                if (prev_slot >= 0) {
                    run_sync_xvx_prepared(slots[static_cast<size_t>(prev_slot)]);
                    prev_slot = -1;
                }
                decode_into_slot(slots[static_cast<size_t>(cur_s)], buf, exIdx);
                consume_slot(slots[static_cast<size_t>(cur_s)]);
                async_fallback = true;
                return;
            }

            decode_into_slot(slots[static_cast<size_t>(cur_s)], buf, exIdx);
            prepare_slot(slots[static_cast<size_t>(cur_s)]);

            const auto t_sub0 = prof ? Clock::now() : Clock::time_point{};
            const bool h2d_ok = q_uk.gpu_cache->submit_async_h2d(
                cur_s, slots[static_cast<size_t>(cur_s)].n_valid,
                slots[static_cast<size_t>(cur_s)].G_i8.get(), ldG);
            if (prof) {
                prof->xvx_gemm_s += std::chrono::duration<double>(Clock::now() - t_sub0).count();
            }
            if (!h2d_ok) {
                q_uk.gpu_cache->end_async_pipeline();
                async_pipe_guard.active = false;
                if (prev_slot >= 0) {
                    run_sync_xvx_prepared(slots[static_cast<size_t>(prev_slot)]);
                    prev_slot = -1;
                }
                run_sync_xvx_prepared(slots[static_cast<size_t>(cur_s)]);
                async_fallback = true;
                return;
            }

            if (prev_slot >= 0 && !finish_async_slot(prev_slot)) {
                q_uk.gpu_cache->end_async_pipeline();
                async_pipe_guard.active = false;
                run_sync_xvx_prepared(slots[static_cast<size_t>(prev_slot)]);
                prev_slot = -1;
                run_sync_xvx_prepared(slots[static_cast<size_t>(cur_s)]);
                async_fallback = true;
                return;
            }

            const auto t_launch0 = prof ? Clock::now() : Clock::time_point{};
            const bool launch_ok = q_uk.gpu_cache->launch_async_gemms(cur_s);
            if (prof) {
                prof->xvx_gemm_s += std::chrono::duration<double>(Clock::now() - t_launch0).count();
            }
            if (!launch_ok) {
                q_uk.gpu_cache->end_async_pipeline();
                async_pipe_guard.active = false;
                prev_slot = -1;
                run_sync_xvx_prepared(slots[static_cast<size_t>(cur_s)]);
                async_fallback = true;
                return;
            }

            prev_slot = cur_s;
        };

        geno->loopDouble(extractIndex, PIPE_BLOCK,
                         /*bMakeGeno*/   true,
                         /*bGenoCenter*/ true,
                         /*bGenoStd*/    false,
                         /*bMakeMiss*/   false,
                         {pipe_callback});

        if (prev_slot >= 0 && !async_fallback && !finish_async_slot(prev_slot)) {
            q_uk.gpu_cache->end_async_pipeline();
            async_pipe_guard.active = false;
            run_sync_xvx_prepared(slots[static_cast<size_t>(prev_slot)]);
        }
        q_uk.gpu_cache->end_async_pipeline();
        async_pipe_guard.active = false;
    } else {
        auto sync_callback = [&](uintptr_t* buf, std::span<const uint32_t> exIdx) {
            decode_into_slot(slots[0], buf, exIdx);
            consume_slot(slots[0]);
        };
        geno->loopDouble(extractIndex, PIPE_BLOCK,
                         /*bMakeGeno*/   true,
                         /*bGenoCenter*/ true,
                         /*bGenoStd*/    false,
                         /*bMakeMiss*/   false,
                         {sync_callback});
    }

    flush_pending_adaptive();
    out_state.flush(writer);
}

// The "--save-reml and --load-reml" path
inline void run_mlma_stream_association(RemlState& state,
                                        const Eigen::VectorXf& y_adj,
                                        const Eigen::VectorXf& w_sqrt,
                                        Geno* geno,
                                        Marker* marker,
                                        int n,
                                        bool log_pval,
                                        gcta_io::AsyncSeqWriter& writer,
                                        double block_mem_budget_gb = 0.0,
                                        FastMlmaMode fast_mlma = FastMlmaMode::Off,
                                        const MlmaTuningOptions& tuning = {},
                                        MlmaProfileStats* prof = nullptr)
{
    Eigen::VectorXf Vi_y(n);

    const bool use_wb  = state.is_woodbury;
    const bool use_llt = state.is_llt;  // selects TRSM (factor = L(V)) vs TRMM (factor = Li(Vi))

    if (use_wb) {
        if (state.has_cached_Vi_y && state.cached_Vi_y.size() == n) {
            LOGGER << "MLMA streaming: using precomputed exact V^{-1} y_adj from REML state." << std::endl;
            Vi_y = state.cached_Vi_y;
        } else {
            LOGGER << "MLMA streaming: applying V^{-1} via Woodbury low-rank update "
                "(V^{-1} = D^{-1} - D^{-1} U_k C U_k^T D^{-1})." << std::endl;
            Vi_y = woodbury_apply_Vi_f(state.wb, y_adj);
        }
    } else if (use_llt) {
        // V^{-1} y = U^{-1}(U^{-T} y) via two float triangular solves
        // against U, the (upper) Cholesky factor of V.
        LOGGER << "MLMA streaming: applying V^{-1} via triangular solve against U, "
            "where V = U^T U (STRSM/STRSV — forward/back substitution)." << std::endl;
        Vi_y = y_adj;
        cblas_strsv(CblasColMajor, CblasUpper, CblasTrans, CblasNonUnit,
                    n, state.Vi_L_f.data(), n, Vi_y.data(), 1);
        cblas_strsv(CblasColMajor, CblasUpper, CblasNoTrans, CblasNonUnit,
                    n, state.Vi_L_f.data(), n, Vi_y.data(), 1);
    } else {
        // V^{-1} y = Ui (Ui^T y) via two float triangular products against
        // Ui, the (upper) Cholesky factor of V^{-1} itself. Ui was already
        // computed once at REML-exit/save time (see writeRemlStateFromCtx /
        // build_reml_state) — no factorization happens here, ever.
        LOGGER << "MLMA streaming: applying V^{-1} via triangular product against U_i, "
            "where V^{-1} = U_i^T U_i (STRMM — no linear solve)." << std::endl;
        Vi_y.noalias() = state.Vi_L_f.triangularView<Eigen::Upper>() * y_adj;
        Vi_y = state.Vi_L_f.triangularView<Eigen::Upper>().transpose() * Vi_y;
    }

    Vi_y.array() *= w_sqrt.array();
    const WoodburyMLMACache& wb = state.wb;
    const bool use_int8_wb = use_wb && geno->canUseInt8Mlma() &&
                             (std::getenv("GCTA_DISABLE_INT8_MLMA") == nullptr);
    if (fast_mlma != FastMlmaMode::Off) {
        if (!use_wb) {
            LOGGER.w(0, "--fast-mlma requires a Woodbury REML basis; ignoring --fast-mlma.");
            fast_mlma = FastMlmaMode::Off;
        } else if (!use_int8_wb) {
            LOGGER.w(0, "--fast-mlma requires the additive hardcall (BED/PGEN) int8 streaming path; falling back to float32 Woodbury.");
            fast_mlma = FastMlmaMode::Off;
        }
    }
    const int raw_n = static_cast<int>(geno->getRawSampleCT());
    const int wb_k  = (use_wb && !use_int8_wb)
        ? static_cast<int>(wb.Uk_f.rows())
        : 0;
    const int align_tile = use_int8_wb ? 2048 : 0;
    const int BLOCK = (tuning.block_size > 0)
        ? tuning.block_size
        : resolve_mlma_block_size(n, block_mem_budget_gb, use_int8_wb, raw_n, wb_k,
                                  geno->getGenoFormat(), align_tile,
                                  geno->rawIoBytesPerSnpEstimate());
    if (tuning.block_size > 0) {
        LOGGER << "MLMA streaming block size (override): " << BLOCK << " SNPs per tile" << std::endl;
    }

    if (use_int8_wb) {
        run_mlma_stream_association_woodbury_i8(wb, Vi_y, w_sqrt,
                                                geno, marker, n,
                                                BLOCK, log_pval, writer, fast_mlma,
                                                state.prebuilt_q_uk.has_value() ? &state.prebuilt_q_uk : nullptr,
                                                tuning, prof);
        return;
    }

    Eigen::MatrixXf UkX_scratch = use_wb
        ? Eigen::MatrixXf(wb.Uk_f.rows(), BLOCK)
        : Eigen::MatrixXf();

    auto compute_xvx_diag = [&](Eigen::MatrixXf& X_block, int bs,
                                Eigen::VectorXf& xvx_diag,
                                const float* precomputed_x_norm) {
        if (use_wb) {
            woodbury_xvx_diag_block(wb, X_block, bs, xvx_diag, UkX_scratch, precomputed_x_norm);
        } else if (use_llt) {
            cblas_strsm(CblasColMajor, CblasLeft, CblasUpper, CblasTrans, CblasNonUnit,
                        n, bs, 1.0f,
                        state.Vi_L_f.data(), n,
                        X_block.data(), n);
            #pragma omp parallel for schedule(static)
            for (int j = 0; j < bs; ++j) {
                xvx_diag[j] = X_block.col(j).squaredNorm();
            }
        } else {
            cblas_strmm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit,
                        n, bs, 1.0f,
                        state.Vi_L_f.data(), n,
                        X_block.data(), n);
            #pragma omp parallel for schedule(static)
            for (int j = 0; j < bs; ++j) {
                xvx_diag[j] = X_block.col(j).squaredNorm();
            }
        }
    };

    run_mlma_stream_association_impl(Vi_y, compute_xvx_diag, w_sqrt,
                                     geno, marker, n,
                                     BLOCK,
                                     log_pval, writer);
}

// The "inline REML" path
inline void run_mlma_stream_association(RemlCtx& ctx,
                                        const Eigen::VectorXf& y_adj,
                                        const Eigen::VectorXf& w_sqrt,
                                        Geno* geno,
                                        Marker* marker,
                                        int n,
                                        bool log_pval,
                                        gcta_io::AsyncSeqWriter& writer,
                                        double block_mem_budget_gb = 0.0,
                                        FastMlmaMode fast_mlma = FastMlmaMode::Off,
                                        const MlmaTuningOptions& tuning = {},
                                        MlmaProfileStats* prof = nullptr)
{
    using Clock = std::chrono::steady_clock;
    const bool direct_fast_wb = ctx.Vi_use_woodbury_basis &&
                                (fast_mlma != FastMlmaMode::Off) &&
                                geno->canUseInt8Mlma() &&
                                (std::getenv("GCTA_DISABLE_INT8_MLMA") == nullptr);
    const int wb_k = ctx.woodbury_basis_rank_;
    if (direct_fast_wb && !ctx.Uk_is_transposed && wb_k > 0 && ctx.Uk.rows() == n && ctx.Uk.cols() >= wb_k) {
        // Direct inline quantization from n x k ctx.Uk without ever allocating a
        // duplicate 4*k*n Uk_f matrix (cuts peak RSS from 80 GB -> 50-60 GB at N=500k, k=20k).
        const auto Uk_view = ctx.Uk.leftCols(wb_k);
        const Eigen::VectorXf ck_f = ctx.ck.cast<float>();
        const Eigen::VectorXf sqrt_ck_f = ck_f.cwiseSqrt();
        const float sig2e_f = static_cast<float>(ctx.sigma2_eff);

        Eigen::VectorXf vi_y;
        if (ctx.has_pcg_cached_Vi_y && ctx.pcg_cached_Vi_y_f.size() == n) {
            vi_y = ctx.pcg_cached_Vi_y_f;
        } else {
            Eigen::VectorXf u_y = Uk_view.transpose() * y_adj;
            u_y.array() *= ck_f.array();
            vi_y = (y_adj - Uk_view * u_y) / sig2e_f;
        }

        bool unit_weights = true;
        double S_w2 = static_cast<double>(n);
        for (int s = 0; s < n; ++s) {
            if (std::abs(w_sqrt[s] - 1.0f) > 1.0e-7f) {
                unit_weights = false;
                break;
            }
        }
        if (!unit_weights) {
            S_w2 = w_sqrt.cast<double>().array().square().sum();
        }

        const auto t_qb0 = prof ? Clock::now() : Clock::time_point{};
        QuantizedWoodburyUk q_uk = build_quantized_woodbury_uk_from_nxk(
            Uk_view, sqrt_ck_f, w_sqrt, unit_weights, S_w2, fast_mlma, tuning.q_rows,
            /*release_src_pages=*/true, /*kn_layout=*/gcta_gpu::has_int8_imma());
        if (prof) {
            prof->q_build_s += std::chrono::duration<double>(Clock::now() - t_qb0).count();
        }
        ctx.Uk.resize(0, 0); // free n x k ctx.Uk BEFORE build_reml_state

        RemlState state = reml::build_reml_state(ctx);
        state.prebuilt_q_uk = std::move(q_uk);
        state.cached_Vi_y = std::move(vi_y);
        state.has_cached_Vi_y = true;
        run_mlma_stream_association(state, y_adj, w_sqrt, geno, marker, n, log_pval, writer,
                                    block_mem_budget_gb, fast_mlma, tuning, prof);
        return;
    }

    RemlState state = reml::build_reml_state(ctx);
    run_mlma_stream_association(state, y_adj, w_sqrt, geno, marker, n, log_pval, writer,
                                block_mem_budget_gb, fast_mlma, tuning, prof);
}
