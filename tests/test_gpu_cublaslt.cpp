#include "chunked_grm_matvec.hpp"
#include "cpu.h"
#include "gpu_cublaslt.hpp"
#include "mlma_woodbury.hpp"
#include "symmetric_eigendecomp.hpp"

#ifdef GCTA_USE_CUDA
  #include <cuda_runtime_api.h>
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

int g_failures = 0;

void fail_msg(const char* expr, int line) {
    std::cerr << "FAIL (line " << line << "): " << expr << "\n";
    ++g_failures;
}

#define CHECK_TRUE(cond) do { if (!(cond)) fail_msg(#cond, __LINE__); } while (0)
#define CHECK_EQ(a, b) do { \
    const auto _chk_a = (a); \
    const auto _chk_b = (b); \
    if (_chk_a != _chk_b) { \
        std::cerr << "FAIL (line " << __LINE__ << "): " << #a << " (" << _chk_a << ") != " << #b << " (" << _chk_b << ")\n"; \
        ++g_failures; \
    } } while (0)

// Exact software IEEE 754 binary16 round-to-nearest-even reference
uint16_t ref_f32_to_fp16_rne(float x) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        uint16_t nan_payload = static_cast<uint16_t>((abs_u >> 13) & 0x03FFu);
        return static_cast<uint16_t>(sign | 0x7E00u | nan_payload);
    }
    if (abs_u >= 0x47800000u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_u < 0x38800000u) {
        if (abs_u == 0u) return static_cast<uint16_t>(sign);
        const uint32_t exp_u = abs_u >> 23;
        const uint32_t mant_u = abs_u & 0x007FFFFFu;
        const uint32_t sig = (exp_u == 0) ? mant_u : (0x00800000u | mant_u);
        const int shift = 126 - static_cast<int>(exp_u);
        if (shift > 24) return static_cast<uint16_t>(sign);
        const uint32_t round_mask = (1u << (shift - 1));
        const uint32_t low_mask   = (1u << shift) - 1u;
        const uint32_t rem        = sig & low_mask;
        uint32_t sub              = sig >> shift;
        if (rem > round_mask || (rem == round_mask && (sub & 1u))) {
            ++sub;
        }
        return static_cast<uint16_t>(sign | sub);
    }
    const uint32_t biased_exp = (abs_u >> 23) - 127u + 15u;
    const uint32_t mant = abs_u & 0x007FFFFFu;
    const uint32_t rem  = mant & 0x1FFFu;
    uint32_t h = sign | (biased_exp << 10) | (mant >> 13);
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) {
        ++h;
    }
    return static_cast<uint16_t>(h);
}

float ref_fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        uint32_t m = mant;
        int e = -14;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        const uint32_t out_u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        return std::bit_cast<float>(out_u);
    }
    if (exp == 31u) {
        const uint32_t out_u = sign | 0x7F800000u | (mant != 0 ? ((mant << 13) | 0x00400000u) : 0u);
        return std::bit_cast<float>(out_u);
    }
    const uint32_t out_u = sign | ((exp + 112u) << 23) | (mant << 13);
    return std::bit_cast<float>(out_u);
}

void test_fp16_conversion() {
    // 1. Exhaustive verification of gcta_fp16_to_f32 across all 65,536 binary16 patterns
    std::vector<uint16_t> all_h(65536);
    std::vector<float> all_f(65536);
    for (uint32_t i = 0; i < 65536u; ++i) all_h[i] = static_cast<uint16_t>(i);
    gcta_fp16_to_f32(all_h.data(), all_f.data(), all_h.size());

    for (uint32_t i = 0; i < 65536u; ++i) {
        const float expected = ref_fp16_to_f32(all_h[i]);
        const uint32_t exp_u = std::bit_cast<uint32_t>(expected);
        const uint32_t got_u = std::bit_cast<uint32_t>(all_f[i]);
        if (std::isnan(expected)) {
            CHECK_TRUE(std::isnan(all_f[i]));
            CHECK_EQ((got_u >> 31), (exp_u >> 31));
        } else {
            if (got_u != exp_u) {
                std::cerr << "FAIL fp16->f32 h=0x" << std::hex << i
                          << " got=0x" << got_u << " expected=0x" << exp_u << std::dec << "\n";
                ++g_failures;
                break;
            }
        }
    }

    // 2. Targeted IEEE 754 binary16 RNE corner cases
    const std::vector<float> edges = {
        0.0f, -0.0f,
        1.0f, -1.0f,
        1.0f + std::ldexp(1.0f, -11),        // exact tie, LSB=0 -> rounds down to 0x3C00
        1.0f + std::ldexp(3.0f, -11),        // exact tie, LSB=1 -> rounds up to 0x3C02
        1.0f + std::ldexp(1.0f, -10) + std::ldexp(1.0f, -12),
        std::ldexp(1.0f, -14),               // smallest normal
        std::ldexp(1.0f, -14) - std::ldexp(1.0f, -25), // half-way below smallest normal -> smallest normal
        std::ldexp(1.0f, -24),               // smallest positive subnormal (0x0001)
        std::ldexp(1.0f, -25),               // exact tie above 0 (LSB=0) -> 0x0000
        std::ldexp(1.0f, -25) * 1.5f,        // above tie -> 0x0001
        -std::ldexp(1.0f, -24),
        65504.0f,                            // max finite (0x7BFF)
        65519.9f,                            // rounds to max finite (or check exact tie 65520 -> inf)
        65520.0f,                            // exact tie above max finite -> +Inf (0x7C00)
        -65520.0f,                           // -Inf (0xFC00)
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN()
    };
    std::vector<uint16_t> edge_h(edges.size(), 0);
    gcta_f32_to_fp16_rne(edges.data(), edge_h.data(), edges.size());
    for (size_t i = 0; i < edges.size(); ++i) {
        const uint16_t expected = ref_f32_to_fp16_rne(edges[i]);
        if (std::isnan(edges[i])) {
            CHECK_TRUE((edge_h[i] & 0x7C00u) == 0x7C00u && (edge_h[i] & 0x03FFu) != 0);
        } else {
            CHECK_EQ(edge_h[i], expected);
        }
    }

    // 3. Random normal + subnormal + large values (10,003 elements for odd vector tail)
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> d_norm(-250.0f, 250.0f);
    std::uniform_real_distribution<float> d_sub(-1e-4f, 1e-4f);
    std::uniform_real_distribution<float> d_big(-80000.0f, 80000.0f);
    std::vector<float> rnd(10003);
    for (size_t i = 0; i < rnd.size(); ++i) {
        if (i % 5 == 0) rnd[i] = d_sub(rng);
        else if (i % 17 == 0) rnd[i] = d_big(rng);
        else rnd[i] = d_norm(rng);
    }
    std::vector<uint16_t> got_rnd(rnd.size(), 0);
    gcta_f32_to_fp16_rne(rnd.data(), got_rnd.data(), rnd.size());
    for (size_t i = 0; i < rnd.size(); ++i) {
        const uint16_t expected = ref_f32_to_fp16_rne(rnd[i]);
        if (got_rnd[i] != expected) {
            std::cerr << "FAIL f32->fp16 rnd[" << i << "] x=" << rnd[i]
                      << " got=0x" << std::hex << got_rnd[i]
                      << " expected=0x" << expected << std::dec << "\n";
            ++g_failures;
            break;
        }
    }
    std::cout << "[PASS] IEEE 754 binary16 RNE conversion tests\n";
}

void test_gpu_lifecycle() {
    gcta_gpu::GpuInitOptions off_opts;
    off_opts.mode = gcta_gpu::GpuMode::Off;
    gcta_gpu::init(off_opts);
    CHECK_TRUE(!gcta_gpu::is_active());
    CHECK_TRUE(!gcta_gpu::has_int8_imma());
    CHECK_TRUE(!gcta_gpu::has_fp16_hmma());
    CHECK_EQ(gcta_gpu::usable_vram_bytes(), size_t{0});

    {
        gcta_gpu::WoodburyGpuCache empty_wb;
        int8_t dummy_g = 0;
        CHECK_TRUE(!empty_wb.valid());
        CHECK_TRUE(!empty_wb.begin_async_pipeline(16, 64));
        CHECK_TRUE(!empty_wb.wait_async_h2d_slot(0));
        CHECK_TRUE(!empty_wb.submit_async_h2d(0, 16, &dummy_g, 64));
        CHECK_TRUE(!empty_wb.launch_async_gemms(0));
        CHECK_TRUE(!empty_wb.finish_async_gemms(0, [](size_t, const int32_t*, int) {}));
        empty_wb.end_async_pipeline();
    }

#ifndef GCTA_USE_CUDA
    bool threw = false;
    try {
        gcta_gpu::GpuInitOptions force_opts;
        force_opts.mode = gcta_gpu::GpuMode::ForceOn;
        gcta_gpu::init(force_opts);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK_TRUE(threw);
#else
    {
        bool threw = false;
        try {
            gcta_gpu::GpuInitOptions bad_dev;
            bad_dev.mode = gcta_gpu::GpuMode::ForceOn;
            bad_dev.device_id = 999999;
            gcta_gpu::init(bad_dev);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK_TRUE(threw);
        CHECK_TRUE(!gcta_gpu::is_active());
        CHECK_EQ(gcta_gpu::usable_vram_bytes(), size_t{0});

    {
        gcta_gpu::WoodburyGpuCache empty_wb;
        int8_t dummy_g = 0;
        CHECK_TRUE(!empty_wb.valid());
        CHECK_TRUE(!empty_wb.begin_async_pipeline(16, 64));
        CHECK_TRUE(!empty_wb.wait_async_h2d_slot(0));
        CHECK_TRUE(!empty_wb.submit_async_h2d(0, 16, &dummy_g, 64));
        CHECK_TRUE(!empty_wb.launch_async_gemms(0));
        CHECK_TRUE(!empty_wb.finish_async_gemms(0, [](size_t, const int32_t*, int) {}));
        empty_wb.end_async_pipeline();
    }
    }
#endif

    gcta_gpu::GpuInitOptions auto_opts;
    auto_opts.mode = gcta_gpu::GpuMode::Auto;
    gcta_gpu::init(auto_opts);
    CHECK_EQ(gcta_gpu::is_active(), gcta_gpu::device_info().active);
    if (gcta_gpu::is_active()) {
        gcta_gpu::GpuInitOptions cap_opts;
        cap_opts.mode = gcta_gpu::GpuMode::Auto;
        cap_opts.vram_limit_gb = 0.001;  // ~1 MiB
        gcta_gpu::init(cap_opts);
        CHECK_TRUE(gcta_gpu::is_active());
        CHECK_TRUE(gcta_gpu::usable_vram_bytes() <= static_cast<size_t>(0.001 * static_cast<double>(1ULL << 30)) + 1);
        gcta_gpu::init(auto_opts);
    }
    std::cout << "[INFO] gcta_gpu summary: " << gcta_gpu::device_summary_string() << "\n";
    gcta_gpu::shutdown();
    CHECK_TRUE(!gcta_gpu::is_active());
    std::cout << "[PASS] GPU init/shutdown lifecycle tests\n";
}

void test_gpu_int8_gemms() {
    if (!gcta_gpu::has_int8_imma()) {
        std::cout << "[SKIP] test_gpu_int8_gemms (INT8 IMMA unavailable)\n";
        return;
    }
    std::mt19937 rng(123);
    std::uniform_int_distribution<int> d_val(-64, 63);

    auto run_kmajor_case = [&](int rows, int cols, int K, int ldK, int ldc_col, int ldc_row, int32_t beta) {
        std::vector<int8_t> A_km(static_cast<size_t>(rows) * ldK, 0);
        std::vector<int8_t> B_km(static_cast<size_t>(cols) * ldK, 0);
        for (int i = 0; i < rows; ++i)
            for (int k = 0; k < K; ++k)
                A_km[static_cast<size_t>(i) * ldK + k] = static_cast<int8_t>(d_val(rng));
        for (int j = 0; j < cols; ++j)
            for (int k = 0; k < K; ++k)
                B_km[static_cast<size_t>(j) * ldK + k] = static_cast<int8_t>(d_val(rng));

        std::vector<int32_t> C_col(static_cast<size_t>(ldc_col) * cols, 7);
        std::vector<int32_t> C_col_ref = C_col;
        CHECK_TRUE(gcta_gpu::gemm_u8s8s32_kmajor_nt_host(rows, cols, K, A_km.data(), ldK, B_km.data(), C_col.data(), ldc_col, beta));
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                int32_t acc = (beta == 0) ? 0 : beta * C_col_ref[i + static_cast<size_t>(j) * ldc_col];
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<int32_t>(A_km[static_cast<size_t>(i) * ldK + k]) *
                           static_cast<int32_t>(B_km[static_cast<size_t>(j) * ldK + k]);
                }
                CHECK_EQ(C_col[i + static_cast<size_t>(j) * ldc_col], acc);
            }
        }

        std::vector<int32_t> C_row(static_cast<size_t>(rows) * ldc_row, -3);
        std::vector<int32_t> C_row_ref = C_row;
        CHECK_TRUE(gcta_gpu::gemm_u8s8s32_kmajor_nt_rowmajor_host(rows, cols, K, A_km.data(), ldK, B_km.data(), C_row.data(), ldc_row, beta));
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                int32_t acc = (beta == 0) ? 0 : beta * C_row_ref[static_cast<size_t>(i) * ldc_row + j];
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<int32_t>(A_km[static_cast<size_t>(i) * ldK + k]) *
                           static_cast<int32_t>(B_km[static_cast<size_t>(j) * ldK + k]);
                }
                CHECK_EQ(C_row[static_cast<size_t>(i) * ldc_row + j], acc);
            }
        }
    };

    // Unaligned edge cases (both beta=0 and beta=1)
    run_kmajor_case(37, 53, 77, 96, 48, 64, 0);
    run_kmajor_case(37, 53, 77, 96, 48, 64, 1);
    // Aligned fast-path (M/N/K/ld all multiples of 16)
    run_kmajor_case(32, 48, 64, 64, 32, 48, 0);
    run_kmajor_case(32, 48, 64, 64, 32, 48, 1);

    // ColMajor NN host wrapper (unaligned + aligned, beta=0 & beta=1)
    auto run_nn_case = [&](int rows, int cols, int K, int lda_col, int ldb_col, int ldc_col, int32_t beta) {
        std::vector<int8_t> A_c(static_cast<size_t>(lda_col) * K, 0);
        std::vector<int8_t> B_c(static_cast<size_t>(ldb_col) * cols, 0);
        for (int i = 0; i < rows; ++i)
            for (int k = 0; k < K; ++k)
                A_c[i + static_cast<size_t>(k) * lda_col] = static_cast<int8_t>(d_val(rng));
        for (int k = 0; k < K; ++k)
            for (int j = 0; j < cols; ++j)
                B_c[k + static_cast<size_t>(j) * ldb_col] = static_cast<int8_t>(d_val(rng));
        std::vector<int32_t> C_nn(static_cast<size_t>(ldc_col) * cols, 5);
        std::vector<int32_t> C_nn_ref = C_nn;
        CHECK_TRUE(gcta_gpu::gemm_s8s8s32_colmajor_nn_host(rows, cols, K, A_c.data(), lda_col, B_c.data(), ldb_col, C_nn.data(), ldc_col, beta));
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                int32_t acc = (beta == 0) ? 0 : beta * C_nn_ref[i + static_cast<size_t>(j) * ldc_col];
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<int32_t>(A_c[i + static_cast<size_t>(k) * lda_col]) *
                           static_cast<int32_t>(B_c[k + static_cast<size_t>(j) * ldb_col]);
                }
                CHECK_EQ(C_nn[i + static_cast<size_t>(j) * ldc_col], acc);
            }
        }
    };
    run_nn_case(37, 53, 77, 40, 80, 48, 0);
    run_nn_case(37, 53, 77, 40, 80, 48, 1);
    run_nn_case(32, 48, 64, 32, 64, 32, 0);
    run_nn_case(32, 48, 64, 32, 64, 32, 1);

#ifdef GCTA_USE_CUDA
    // Direct device-pointer gemm_s8s8s32_tn_dev (aligned + unaligned edge)
    for (int tc = 0; tc < 2; ++tc) {
        const int M = (tc == 0) ? 32 : 19;
        const int N = (tc == 0) ? 48 : 23;
        const int K = (tc == 0) ? 64 : 37;
        const int ldK = (tc == 0) ? 64 : 48;
        const int ldc = (tc == 0) ? 32 : 24;
        std::vector<int8_t> A_h(static_cast<size_t>(M) * ldK, 0);
        std::vector<int8_t> B_h(static_cast<size_t>(N) * ldK, 0);
        for (int i = 0; i < M; ++i)
            for (int k = 0; k < K; ++k) A_h[static_cast<size_t>(i) * ldK + k] = static_cast<int8_t>(d_val(rng));
        for (int j = 0; j < N; ++j)
            for (int k = 0; k < K; ++k) B_h[static_cast<size_t>(j) * ldK + k] = static_cast<int8_t>(d_val(rng));

        void *A_raw = nullptr, *B_raw = nullptr, *C_raw = nullptr;
        CHECK_EQ(cudaMalloc(&A_raw, A_h.size()), cudaSuccess);
        CHECK_EQ(cudaMalloc(&B_raw, B_h.size()), cudaSuccess);
        CHECK_EQ(cudaMalloc(&C_raw, static_cast<size_t>(ldc) * N * sizeof(int32_t)), cudaSuccess);
        int8_t* A_d = static_cast<int8_t*>(A_raw);
        int8_t* B_d = static_cast<int8_t*>(B_raw);
        int32_t* C_d = static_cast<int32_t*>(C_raw);
        CHECK_EQ(cudaMemcpy(A_d, A_h.data(), A_h.size(), cudaMemcpyHostToDevice), cudaSuccess);
        CHECK_EQ(cudaMemcpy(B_d, B_h.data(), B_h.size(), cudaMemcpyHostToDevice), cudaSuccess);

        std::vector<int32_t> C_h(static_cast<size_t>(ldc) * N, 11);
        CHECK_EQ(cudaMemcpy(C_d, C_h.data(), C_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice), cudaSuccess);
        CHECK_TRUE(gcta_gpu::gemm_s8s8s32_tn_dev(M, N, K, A_d, ldK, B_d, ldK, 1, C_d, ldc));
        CHECK_EQ(cudaDeviceSynchronize(), cudaSuccess);
        CHECK_EQ(cudaMemcpy(C_h.data(), C_d, C_h.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                int32_t acc = 11;
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<int32_t>(A_h[static_cast<size_t>(i) * ldK + k]) *
                           static_cast<int32_t>(B_h[static_cast<size_t>(j) * ldK + k]);
                }
                CHECK_EQ(C_h[i + static_cast<size_t>(j) * ldc], acc);
            }
        }
        cudaFree(A_d);
        cudaFree(B_d);
        cudaFree(C_d);
    }
#endif
    std::cout << "[PASS] GPU INT8 cuBLASLt host & device GEMM bit-exact parity\n";
}

void test_gpu_fp16_gemm() {
    if (!gcta_gpu::has_fp16_hmma()) {
        std::cout << "[SKIP] test_gpu_fp16_gemm (FP16 HMMA unavailable)\n";
        return;
    }
    std::mt19937 rng(321);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    struct Fp16Case {
        char tA, tB;
        int m, n, k, lda, ldb, ldc;
        float alpha, beta;
    };
    const Fp16Case cases[] = {
        {'N', 'N', 32, 48, 32, 32, 32, 32, 1.0f, 0.0f},
        {'T', 'N', 32, 48, 32, 32, 32, 48, 1.0f, 0.5f},
        {'N', 'T', 19, 23, 29, 24, 28, 24, 1.25f, 0.0f},
        {'T', 'T', 19, 23, 29, 32, 24, 24, 1.0f, 0.5f},
    };
    for (const auto& tc : cases) {
        const bool tA = (tc.tA == 'T');
        const bool tB = (tc.tB == 'T');
        const int ar = tA ? tc.k : tc.m, ac = tA ? tc.m : tc.k;
        const int br = tB ? tc.n : tc.k, bc = tB ? tc.k : tc.n;

        std::vector<uint16_t> A_h(static_cast<size_t>(tc.lda) * ac, 0);
        std::vector<uint16_t> B_h(static_cast<size_t>(tc.ldb) * bc, 0);
        for (int c = 0; c < ac; ++c)
            for (int r = 0; r < ar; ++r)
                A_h[r + static_cast<size_t>(c) * tc.lda] = ref_f32_to_fp16_rne(dist(rng));
        for (int c = 0; c < bc; ++c)
            for (int r = 0; r < br; ++r)
                B_h[r + static_cast<size_t>(c) * tc.ldb] = ref_f32_to_fp16_rne(dist(rng));

        std::vector<float> C_got(static_cast<size_t>(tc.ldc) * tc.n, 0.3f);
        std::vector<float> C_init = C_got;
        CHECK_TRUE(gcta_gpu::gemm_fp16_colmajor_host(
            tc.tA, tc.tB, tc.m, tc.n, tc.k, tc.alpha,
            A_h.data(), tc.lda, B_h.data(), tc.ldb, tc.beta, C_got.data(), tc.ldc));

        double diff_sq = 0.0, ref_sq = 0.0;
        for (int j = 0; j < tc.n; ++j) {
            for (int i = 0; i < tc.m; ++i) {
                double sum = 0.0;
                for (int kk = 0; kk < tc.k; ++kk) {
                    const uint16_t a_u = tA ? A_h[kk + static_cast<size_t>(i) * tc.lda]
                                            : A_h[i + static_cast<size_t>(kk) * tc.lda];
                    const uint16_t b_u = tB ? B_h[j + static_cast<size_t>(kk) * tc.ldb]
                                            : B_h[kk + static_cast<size_t>(j) * tc.ldb];
                    sum += static_cast<double>(ref_fp16_to_f32(a_u)) *
                           static_cast<double>(ref_fp16_to_f32(b_u));
                }
                const double r = static_cast<double>(tc.alpha) * sum +
                                 static_cast<double>(tc.beta) * static_cast<double>(C_init[i + static_cast<size_t>(j) * tc.ldc]);
                const double g = static_cast<double>(C_got[i + static_cast<size_t>(j) * tc.ldc]);
                diff_sq += (r - g) * (r - g);
                ref_sq += r * r;
            }
        }
        const double rel_err = std::sqrt(diff_sq / std::max(1e-30, ref_sq));
        CHECK_TRUE(rel_err < 1e-3);
    }
    std::cout << "[PASS] GPU FP16 gemm_fp16_colmajor_host NN/TN/NT/TT parity\n";
}

void test_gpu_grm_int8_session() {
    if (!gcta_gpu::has_int8_imma()) {
        std::cout << "[SKIP] test_gpu_grm_int8_session (INT8 IMMA unavailable)\n";
        return;
    }
    std::mt19937 rng(456);
    std::uniform_int_distribution<int> d_g(-2, 2);

    auto run_session_case = [&](int n, int tile_rs, int strip_rows, int diag_block,
                                int f64_rows, int f64_cols, bool pad16_strips = false) {
        const int tile_rows = n - tile_rs;
        const int blocks[] = {31, 47, 19};
        const int ldK = 64;

        std::vector<std::vector<int8_t>> blk_km(3);
        std::vector<int32_t> ref_c(static_cast<size_t>(n) * n, 0);
        for (int b = 0; b < 3; ++b) {
            const int K = blocks[b];
            blk_km[b].assign(static_cast<size_t>(n) * ldK, 0);
            for (int i = 0; i < n; ++i)
                for (int k = 0; k < K; ++k)
                    blk_km[b][static_cast<size_t>(i) * ldK + k] = static_cast<int8_t>(d_g(rng));
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j <= i; ++j) {
                    int32_t acc = 0;
                    for (int k = 0; k < K; ++k) {
                        acc += static_cast<int32_t>(blk_km[b][static_cast<size_t>(i) * ldK + k]) *
                               static_cast<int32_t>(blk_km[b][static_cast<size_t>(j) * ldK + k]);
                    }
                    ref_c[static_cast<size_t>(i) * n + j] += acc;
                }
            }
        }

        for (bool is_rowmajor : {false, true}) {
            for (bool fused_diag : {true, false}) {
                std::vector<size_t> strip_offs;
                std::vector<int> strip_lds;
                size_t total_elems = 0;
                for (int r0 = 0; r0 < tile_rows; r0 += strip_rows) {
                    const int rows = std::min(strip_rows, tile_rows - r0);
                    const int global_r0 = tile_rs + r0;
                    const int total_cols = global_r0 + rows;
                    const int dim_ld = is_rowmajor ? ((total_cols + 15) / 16 * 16) : ((rows + 15) / 16 * 16);
                    const int alloc_rows = pad16_strips ? ((rows + 15) & ~15) : rows;
                    const int alloc_cols = pad16_strips ? ((total_cols + 15) & ~15) : total_cols;
                    strip_offs.push_back(total_elems);
                    strip_lds.push_back(dim_ld);
                    total_elems += static_cast<size_t>(dim_ld) * (is_rowmajor ? alloc_rows : alloc_cols);
                }

                for (bool use_async_ping_pong : {false, true}) {
                    gcta_gpu::GrmInt8GpuSession sess;
                    CHECK_TRUE(sess.begin_tile(total_elems, n, ldK));
                    if (use_async_ping_pong) {
                        std::vector<int8_t> slot_buf[2] = {
                            std::vector<int8_t>(static_cast<size_t>(n) * ldK, 0),
                            std::vector<int8_t>(static_cast<size_t>(n) * ldK, 0)
                        };
                        gcta_gpu::ScopedHostPin pin0(slot_buf[0].data(), slot_buf[0].size());
                        gcta_gpu::ScopedHostPin pin1(slot_buf[1].data(), slot_buf[1].size());
                        for (int b = 0; b < 3; ++b) {
                            const int s = b & 1;
                            CHECK_TRUE(sess.wait_next_host_slot());
                            std::memcpy(slot_buf[s].data(), blk_km[b].data(), slot_buf[s].size());
                            CHECK_TRUE(sess.accumulate_block_i32(
                                blocks[b], n, ldK, slot_buf[s].data(),
                                tile_rs, tile_rows, strip_rows,
                                is_rowmajor, fused_diag, diag_block,
                                b == 0 ? 0 : 1, strip_offs, strip_lds,
                                /*async_host_return=*/true));
                        }
                    } else {
                        for (int b = 0; b < 3; ++b) {
                            CHECK_TRUE(sess.accumulate_block_i32(
                                blocks[b], n, ldK, blk_km[b].data(),
                                tile_rs, tile_rows, strip_rows,
                                is_rowmajor, fused_diag, diag_block,
                                b == 0 ? 0 : 1, strip_offs, strip_lds));
                        }
                    }
                    std::vector<int32_t> host_slab(total_elems, 0);
                    CHECK_TRUE(sess.download_c_i32(host_slab.data(), total_elems));

                    int s_idx = 0;
                    for (int r0 = 0; r0 < tile_rows; r0 += strip_rows, ++s_idx) {
                        const int rows = std::min(strip_rows, tile_rows - r0);
                        const int global_r0 = tile_rs + r0;
                        const int32_t* strip = host_slab.data() + strip_offs[static_cast<size_t>(s_idx)];
                        const int s_ld = strip_lds[static_cast<size_t>(s_idx)];
                        for (int lr = 0; lr < rows; ++lr) {
                            const int gi = global_r0 + lr;
                            for (int gj = 0; gj <= gi; ++gj) {
                                const int32_t got = is_rowmajor
                                    ? strip[static_cast<size_t>(lr) * s_ld + gj]
                                    : strip[lr + static_cast<size_t>(gj) * s_ld];
                                CHECK_EQ(got, ref_c[static_cast<size_t>(gi) * n + gj]);
                            }
                        }
                    }
                }
                gcta_gpu::GrmInt8GpuSession sess;
                CHECK_TRUE(sess.begin_tile(total_elems, n, ldK));

                // f64 fallback per-block upload + strip gemm + diag syrk on block 0
                const int f64_ldc = is_rowmajor ? ((f64_cols + 15) / 16 * 16) : ((f64_rows + 15) / 16 * 16);
                const int d_ldc = ((f64_rows + 15) / 16 * 16);
                const size_t need_tile = std::max(
                    static_cast<size_t>(f64_rows) * f64_cols,
                    static_cast<size_t>(f64_rows) * f64_rows);
                CHECK_TRUE(sess.ensure_block_mode(need_tile, static_cast<size_t>(n) * ldK, 0));
                CHECK_TRUE(sess.upload_block_kmajor(blocks[0], n, ldK, blk_km[0].data()));

                std::vector<int32_t> host_f64_off(
                    is_rowmajor ? static_cast<size_t>(f64_rows) * f64_ldc
                                : static_cast<size_t>(f64_ldc) * f64_cols, 0);
                CHECK_TRUE(sess.compute_f64_strip_gemm(
                    tile_rs, 0, f64_rows, f64_cols, blocks[0], ldK,
                    host_f64_off.data(), f64_ldc, is_rowmajor));
                for (int lr = 0; lr < f64_rows; ++lr) {
                    for (int gj = 0; gj < f64_cols; ++gj) {
                        int32_t ref0 = 0;
                        for (int k = 0; k < blocks[0]; ++k) {
                            ref0 += static_cast<int32_t>(blk_km[0][static_cast<size_t>(tile_rs + lr) * ldK + k]) *
                                    static_cast<int32_t>(blk_km[0][static_cast<size_t>(gj) * ldK + k]);
                        }
                        const int32_t got = is_rowmajor ? host_f64_off[static_cast<size_t>(lr) * f64_ldc + gj]
                                                        : host_f64_off[lr + static_cast<size_t>(gj) * f64_ldc];
                        CHECK_EQ(got, ref0);
                    }
                }

                std::vector<int32_t> host_f64_diag(static_cast<size_t>(f64_rows) * d_ldc, 0);
                CHECK_TRUE(sess.compute_f64_diag_syrk_lower(
                    tile_rs, f64_rows, blocks[0], ldK, host_f64_diag.data(), d_ldc, diag_block, is_rowmajor));
                for (int lr = 0; lr < f64_rows; ++lr) {
                    for (int lc = 0; lc <= lr; ++lc) {
                        int32_t ref0 = 0;
                        for (int k = 0; k < blocks[0]; ++k) {
                            ref0 += static_cast<int32_t>(blk_km[0][static_cast<size_t>(tile_rs + lr) * ldK + k]) *
                                    static_cast<int32_t>(blk_km[0][static_cast<size_t>(tile_rs + lc) * ldK + k]);
                        }
                        const int32_t got = is_rowmajor ? host_f64_diag[static_cast<size_t>(lr) * d_ldc + lc]
                                                        : host_f64_diag[lr + static_cast<size_t>(lc) * d_ldc];
                        CHECK_EQ(got, ref0);
                    }
                }
            }
        }
    };

    // Single-subblock SYRK case
    run_session_case(/*n=*/73, /*tile_rs=*/16, /*strip_rows=*/24, /*diag_block=*/32, /*f64_rows=*/24, /*f64_cols=*/16);
    // Multi-block syrk_lower_tn (rows > 64 -> rem > 0) + unaligned f64 strip/syrk
    run_session_case(/*n=*/165, /*tile_rs=*/19, /*strip_rows=*/80, /*diag_block=*/64, /*f64_rows=*/77, /*f64_cols=*/19);
    // Odd-N tail-strip (138 % 16 == 10, matching 885194 % 16 == 10) for both unpadded and pad16-inplace strips
    run_session_case(/*n=*/138, /*tile_rs=*/80, /*strip_rows=*/32, /*diag_block=*/32, /*f64_rows=*/26, /*f64_cols=*/40, /*pad16_strips=*/false);
    run_session_case(/*n=*/138, /*tile_rs=*/80, /*strip_rows=*/32, /*diag_block=*/32, /*f64_rows=*/26, /*f64_cols=*/40, /*pad16_strips=*/true);

    // Multi-tile session shrink check (larger tile followed by smaller tail tile on same GrmInt8GpuSession)
    {
        const int n = 138, K = 32, ldK = 64;
        std::vector<int8_t> km(static_cast<size_t>(n) * ldK, 0);
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < K; ++k)
                km[static_cast<size_t>(i) * ldK + k] = static_cast<int8_t>(d_g(rng));

        gcta_gpu::GrmInt8GpuSession sess;
        for (const auto& [rs, re] : std::array<std::pair<int, int>, 2>{{{0, 112}, {112, 138}}}) {
            const int rows = re - rs;
            const int ld = (re + 15) & ~15;
            const size_t elems = static_cast<size_t>((rows + 15) & ~15) * ld;
            std::vector<size_t> offs{0};
            std::vector<int> lds{ld};
            CHECK_TRUE(sess.begin_tile(elems, n, ldK));
            CHECK_TRUE(sess.accumulate_block_i32(K, n, ldK, km.data(), rs, rows, rows, true, true, 32, 0, offs, lds));
            std::vector<int32_t> slab(elems, 0);
            CHECK_TRUE(sess.download_c_i32(slab.data(), elems));
            for (int lr = 0; lr < rows; ++lr) {
                const int gi = rs + lr;
                for (int gj = 0; gj <= gi; ++gj) {
                    int32_t ref = 0;
                    for (int k = 0; k < K; ++k)
                        ref += static_cast<int32_t>(km[static_cast<size_t>(gi) * ldK + k]) *
                               static_cast<int32_t>(km[static_cast<size_t>(gj) * ldK + k]);
                    CHECK_EQ(slab[static_cast<size_t>(lr) * ld + gj], ref);
                }
            }
        }
    }

    std::cout << "[PASS] GPU GrmInt8GpuSession Fused/Multi-block Syrk RowMajor/ColMajor parity\n";
}

void test_gpu_woodbury_cache() {
    if (!gcta_gpu::has_int8_imma()) {
        std::cout << "[SKIP] test_gpu_woodbury_cache (INT8 IMMA unavailable)\n";
        return;
    }
    std::mt19937 rng(789);
    std::uniform_int_distribution<int> d_q(-60, 60);
    std::uniform_int_distribution<int> d_g(-2, 2);

    auto make_wb = [&](int n, const std::vector<int>& q_rows_vec, const std::vector<int>& r_count_vec) {
        QuantizedWoodburyUk q_uk;
        q_uk.n = n;
        q_uk.mode = FastMlmaMode::Adaptive;
        q_uk.tiles.resize(q_rows_vec.size());
        int total_k = 0;
        for (size_t ti = 0; ti < q_rows_vec.size(); ++ti) {
            auto& t = q_uk.tiles[ti];
            t.q_rows = q_rows_vec[ti];
            t.r_count = r_count_vec[ti];
            total_k += t.q_rows;
            t.q_ld = ((t.q_rows + 15) / 16) * 16;
            t.Q = make_huge_aligned_uninitialized<int8_t>(static_cast<size_t>(t.q_ld) * n);
            for (int s = 0; s < n; ++s)
                for (int r = 0; r < t.q_rows; ++r)
                    t.Q.get()[r + static_cast<size_t>(s) * t.q_ld] = static_cast<int8_t>(d_q(rng));
            if (t.r_count > 0) {
                t.has_lo_refine = true;
                t.q_lo_ld = t.q_ld;
                t.Q_lo_refine = make_huge_aligned_uninitialized<int8_t>(static_cast<size_t>(t.q_lo_ld) * n);
                for (int s = 0; s < n; ++s)
                    for (int r = 0; r < t.r_count; ++r)
                        t.Q_lo_refine.get()[r + static_cast<size_t>(s) * t.q_lo_ld] = static_cast<int8_t>(d_q(rng));
            }
        }
        q_uk.k = total_k;
        return q_uk;
    };

    auto verify_cache = [&](const QuantizedWoodburyUk& q_uk, gcta_gpu::WoodburyGpuCache& cache, int cols, int ldG) {
        const int n = q_uk.n;
        const int n_pad64 = (n + 63) & ~63;
        std::vector<int8_t> G(static_cast<size_t>(ldG) * cols, 0);
        for (int c = 0; c < cols; ++c) {
            for (int s = 0; s < n; ++s)
                G[s + static_cast<size_t>(c) * ldG] = static_cast<int8_t>(d_g(rng));
            for (int s = n; s < n_pad64; ++s)
                G[s + static_cast<size_t>(c) * ldG] = 0;
        }

        int seen_proj = 0;
        CHECK_TRUE(cache.project_snp_block(cols, G.data(), ldG, [&](size_t ti, const int32_t* p_host, int ldP) {
            ++seen_proj;
            const auto& tile = q_uk.tiles[ti];
            if (tile.q_rows == 1024) CHECK_EQ(ldP, 1040);
            for (int c = 0; c < cols; ++c) {
                for (int r = 0; r < tile.q_rows; ++r) {
                    int32_t acc = 0;
                    for (int s = 0; s < n; ++s) {
                        const int8_t q_sr = tile.q_is_kn_layout
                            ? tile.Q.get()[static_cast<size_t>(s) + static_cast<size_t>(r) * tile.q_kn_ld]
                            : tile.Q.get()[r + static_cast<size_t>(s) * tile.q_ld];
                        acc += static_cast<int32_t>(q_sr) *
                               static_cast<int32_t>(G[s + static_cast<size_t>(c) * ldG]);
                    }
                    CHECK_EQ(p_host[r + static_cast<size_t>(c) * ldP], acc);
                }
            }
        }));
        CHECK_EQ(seen_proj, static_cast<int>(q_uk.tiles.size()));

        int expected_ref = 0;
        for (const auto& t : q_uk.tiles) {
            if (t.has_lo_refine) ++expected_ref;
        }
        if (cache.has_lo_refine()) {
            int seen_ref = 0;
            CHECK_TRUE(cache.refine_candidates_batch(cols, G.data(), ldG, [&](size_t ti, const int32_t* p_hi, const int32_t* p_lo, int ldP) {
                ++seen_ref;
                const auto& tile = q_uk.tiles[ti];
                CHECK_TRUE(tile.has_lo_refine);
                for (int c = 0; c < cols; ++c) {
                    for (int r = 0; r < tile.r_count; ++r) {
                        int32_t acc_hi = 0, acc_lo = 0;
                        for (int s = 0; s < n; ++s) {
                            const int32_t g_sc = static_cast<int32_t>(G[s + static_cast<size_t>(c) * ldG]);
                            const int8_t q_hi_sr = tile.q_is_kn_layout
                                ? tile.Q.get()[static_cast<size_t>(s) + static_cast<size_t>(r) * tile.q_kn_ld]
                                : tile.Q.get()[r + static_cast<size_t>(s) * tile.q_ld];
                            const int8_t q_lo_sr = tile.q_is_kn_layout
                                ? tile.Q_lo_refine.get()[static_cast<size_t>(s) + static_cast<size_t>(r) * tile.q_kn_ld]
                                : tile.Q_lo_refine.get()[r + static_cast<size_t>(s) * tile.q_lo_ld];
                            acc_hi += static_cast<int32_t>(q_hi_sr) * g_sc;
                            acc_lo += static_cast<int32_t>(q_lo_sr) * g_sc;
                        }
                        CHECK_EQ(p_hi[r + static_cast<size_t>(c) * ldP], acc_hi);
                        CHECK_EQ(p_lo[r + static_cast<size_t>(c) * ldP], acc_lo);
                    }
                }
            }));
            CHECK_EQ(seen_ref, expected_ref);
        }
    };

    // 1. Standard build with r_count == q_rows and r_count < q_rows (partial tile refine)
    {
        auto q_uk = make_wb(/*n=*/133, /*q_rows=*/{1024, 99, 85}, /*r_count=*/{0, 99, 47});
        auto cache = gcta_gpu::create_woodbury_gpu_cache(q_uk, /*include_lo_refine=*/true);
        CHECK_TRUE(cache && cache->valid() && cache->has_lo_refine());
        verify_cache(q_uk, *cache, /*cols=*/45, /*ldG=*/192);

        // Invalid / fallback parameter guards
        std::vector<int8_t> dummy_g(16 * 16, 0);
        CHECK_TRUE(!cache->project_snp_block(0, dummy_g.data(), 192, [](size_t, const int32_t*, int) {}));
        CHECK_TRUE(!cache->project_snp_block(4, dummy_g.data(), 128, [](size_t, const int32_t*, int) {})); // ldG < n_pad64
        CHECK_TRUE(!cache->project_snp_block(4, dummy_g.data(), 150, [](size_t, const int32_t*, int) {})); // ldG % 16 != 0

        // include_lo_refine = false
        auto cache_no_lo = gcta_gpu::create_woodbury_gpu_cache(q_uk, /*include_lo_refine=*/false);
        CHECK_TRUE(cache_no_lo && cache_no_lo->valid() && !cache_no_lo->has_lo_refine());
        CHECK_TRUE(!cache_no_lo->refine_candidates_batch(4, dummy_g.data(), 192, [](size_t, const int32_t*, const int32_t*, int) {}));
        verify_cache(q_uk, *cache_no_lo, /*cols=*/32, /*ldG=*/192);
    }

    // 1b. Direct kn_layout QuantizedWoodburyUk -> WoodburyGpuCache
    {
        std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
        const int n = 133, k = 160;
        Eigen::MatrixXf Uk(n, k);
        for (int j = 0; j < k; ++j)
            for (int i = 0; i < n; ++i)
                Uk(i, j) = fdist(rng);
        Eigen::VectorXf sqrt_ck = Eigen::VectorXf::LinSpaced(k, 0.2f, 1.5f);
        Eigen::VectorXf w_sqrt = Eigen::VectorXf::Ones(n);
        auto q_uk_kn = build_quantized_woodbury_uk_from_nxk(
            Uk, sqrt_ck, w_sqrt, /*unit_weights=*/true, static_cast<double>(n),
            FastMlmaMode::Adaptive, /*max_q_rows=*/256, /*release_src_pages=*/false, /*kn_layout=*/true);
        auto cache_kn = gcta_gpu::create_woodbury_gpu_cache(q_uk_kn, /*include_lo_refine=*/true);
        CHECK_TRUE(cache_kn && cache_kn->valid() && cache_kn->has_lo_refine());
        verify_cache(q_uk_kn, *cache_kn, /*cols=*/36, /*ldG=*/192);
    }

    // 2. Host VRAM overflow staging (host_fallback_bytes() > 0)
    {
        auto q_uk_ov = make_wb(/*n=*/253,
                               /*q_rows=*/{512, 512, 512, 512, 512, 512, 512, 512},
                               /*r_count=*/{0, 0, 0, 0, 0, 0, 256, 256});
        gcta_gpu::GpuInitOptions cap_opts;
        cap_opts.mode = gcta_gpu::GpuMode::Auto;
        cap_opts.vram_limit_gb = 1024.0 * 1024.0 / static_cast<double>(1ULL << 30);  // 1 MiB -> partial VRAM + host overflow
        gcta_gpu::init(cap_opts);
        if (gcta_gpu::has_int8_imma()) {
            auto cache_ov = gcta_gpu::create_woodbury_gpu_cache(q_uk_ov, /*include_lo_refine=*/true);
            CHECK_TRUE(cache_ov && cache_ov->valid() && cache_ov->has_lo_refine());
            CHECK_TRUE(cache_ov->vram_bytes() > 0);
            CHECK_TRUE(cache_ov->host_fallback_bytes() > 0);
            verify_cache(q_uk_ov, *cache_ov, /*cols=*/33, /*ldG=*/256);
        }
        gcta_gpu::GpuInitOptions restore_opts;
        restore_opts.mode = gcta_gpu::GpuMode::Auto;
        gcta_gpu::init(restore_opts);
    }

    // 3. Single-thread async double-buffered H2D + multi-tile GEMM pipeline parity (with cols=0 block)
    {
        auto q_uk_async = make_wb(/*n=*/133, /*q_rows=*/{256, 99, 85}, /*r_count=*/{0, 0, 47});
        auto cache_async = gcta_gpu::create_woodbury_gpu_cache(q_uk_async, /*include_lo_refine=*/false);
        CHECK_TRUE(cache_async && cache_async->valid());
        const int n = q_uk_async.n;
        const int max_cols = 45;
        const int ldG = 192;
        const std::array<int, 4> blk_cols{45, 0, 29, 45};
        std::vector<std::vector<int8_t>> blk_g(blk_cols.size());
        std::vector<std::vector<std::vector<int32_t>>> sync_ref(blk_cols.size());
        std::vector<std::vector<int>> sync_ldp(blk_cols.size());
        for (size_t b = 0; b < blk_cols.size(); ++b) {
            const int cols = blk_cols[b];
            if (cols <= 0) continue;
            blk_g[b].assign(static_cast<size_t>(ldG) * cols, 0);
            for (int c = 0; c < cols; ++c) {
                for (int s = 0; s < n; ++s) {
                    blk_g[b][s + static_cast<size_t>(c) * ldG] = static_cast<int8_t>(d_g(rng));
                }
            }
            sync_ref[b].resize(q_uk_async.tiles.size());
            sync_ldp[b].assign(q_uk_async.tiles.size(), 0);
            CHECK_TRUE(cache_async->project_snp_block(
                cols, blk_g[b].data(), ldG,
                [&](size_t ti, const int32_t* p_host, int ldP) {
                    sync_ldp[b][ti] = ldP;
                    sync_ref[b][ti].assign(p_host, p_host + static_cast<size_t>(ldP) * cols);
                }));
        }

        CHECK_TRUE(cache_async->begin_async_pipeline(max_cols, ldG));
        std::array<std::vector<int8_t>, 2> slot_buf{
            std::vector<int8_t>(static_cast<size_t>(ldG) * max_cols, 0),
            std::vector<int8_t>(static_cast<size_t>(ldG) * max_cols, 0)
        };
        int next_s = 0, prev_s = -1;
        size_t prev_b = 0;
        auto check_async_slot = [&](int slot, size_t b_idx) {
            const int cols = blk_cols[b_idx];
            int seen = 0;
            CHECK_TRUE(cache_async->finish_async_gemms(
                slot, [&](size_t ti, const int32_t* p_host, int ldP) {
                    ++seen;
                    CHECK_EQ(ldP, sync_ldp[b_idx][ti]);
                    const int qr = q_uk_async.tiles[ti].q_rows;
                    for (int c = 0; c < cols; ++c) {
                        for (int r = 0; r < qr; ++r) {
                            CHECK_EQ(p_host[r + static_cast<size_t>(c) * ldP],
                                     sync_ref[b_idx][ti][r + static_cast<size_t>(c) * ldP]);
                        }
                    }
                }));
            CHECK_EQ(seen, cols > 0 ? static_cast<int>(q_uk_async.tiles.size()) : 0);
        };
        for (size_t b = 0; b < blk_cols.size(); ++b) {
            const int cur_s = next_s;
            next_s ^= 1;
            CHECK_TRUE(cache_async->wait_async_h2d_slot(cur_s));
            const int cols = blk_cols[b];
            if (cols > 0) {
                std::memcpy(slot_buf[static_cast<size_t>(cur_s)].data(),
                            blk_g[b].data(),
                            static_cast<size_t>(ldG) * cols);
            }
            CHECK_TRUE(cache_async->submit_async_h2d(
                cur_s, cols, cols > 0 ? slot_buf[static_cast<size_t>(cur_s)].data() : nullptr, ldG));
            if (prev_s >= 0) {
                check_async_slot(prev_s, prev_b);
            }
            CHECK_TRUE(cache_async->launch_async_gemms(cur_s));
            prev_s = cur_s;
            prev_b = b;
        }
        if (prev_s >= 0) {
            check_async_slot(prev_s, prev_b);
        }
        cache_async->end_async_pipeline();
    }

    std::cout << "[PASS] GPU WoodburyGpuCache Stage-1/Stage-2/overflow/partial-refine/async parity\n";
}

void test_gpu_symm_tile_executor() {
    if (!gcta_gpu::has_fp16_hmma()) {
        std::cout << "[SKIP] test_gpu_symm_tile_executor (FP16 HMMA unavailable)\n";
        return;
    }
    std::mt19937 rng(987);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    auto run_exec_case = [&](int n, int cols, int H, bool use_pre_fp16, bool t_transposed, bool force_multipanel) {
        std::vector<double> A(static_cast<size_t>(n) * n, 0.0);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                const float h_f = ref_fp16_to_f32(ref_f32_to_fp16_rne(dist(rng)));
                A[i + static_cast<size_t>(j) * n] = h_f;
                A[j + static_cast<size_t>(i) * n] = h_f;
            }
        }
        const int ldX = ((n + 15) / 16) * 16 + 8;
        const int ldY = ((n + 15) / 16) * 16 + 16;
        std::vector<float> X(static_cast<size_t>(ldX) * cols, 0.0f);
        for (int j = 0; j < cols; ++j)
            for (int i = 0; i < n; ++i)
                X[i + static_cast<size_t>(j) * ldX] = dist(rng);

        std::vector<uint16_t> X_fp16_pre;
        if (use_pre_fp16) {
            X_fp16_pre.resize(static_cast<size_t>(n) * cols);
            for (int j = 0; j < cols; ++j)
                for (int i = 0; i < n; ++i)
                    X_fp16_pre[i + static_cast<size_t>(j) * n] = ref_f32_to_fp16_rne(X[i + static_cast<size_t>(j) * ldX]);
        }

        std::vector<double> Y_ref(static_cast<size_t>(n) * cols, 0.0);
        for (int c = 0; c < cols; ++c)
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < n; ++i)
                    Y_ref[i + static_cast<size_t>(c) * n] += A[i + static_cast<size_t>(j) * n] * static_cast<double>(X[j + static_cast<size_t>(c) * ldX]);

        for (auto mode : {gcta_gpu::SymmTileExecutor::ElemMode::Fp16, gcta_gpu::SymmTileExecutor::ElemMode::Fp32}) {
            if (use_pre_fp16 && mode != gcta_gpu::SymmTileExecutor::ElemMode::Fp16) continue;
            const int pad_H = ((H + 15) / 16) * 16;
            const size_t max_tile_elems = static_cast<size_t>(pad_H) * pad_H;

            if (force_multipanel) {
                const size_t elem_b = (mode == gcta_gpu::SymmTileExecutor::ElemMode::Fp16) ? sizeof(uint16_t) : sizeof(float);
                const int ld_xy = ((n + 15) / 16) * 16;
                const size_t xy_per_col = static_cast<size_t>(ld_xy) * (elem_b + sizeof(float));
                const size_t cap_bytes = 2ULL * max_tile_elems * elem_b + 72ULL * xy_per_col;
                gcta_gpu::GpuInitOptions cap_opts;
                cap_opts.mode = gcta_gpu::GpuMode::Auto;
                cap_opts.vram_limit_gb = static_cast<double>(cap_bytes) / static_cast<double>(1ULL << 30);
                gcta_gpu::init(cap_opts);
            }

            gcta_gpu::SymmTileExecutor exec;
            const int panel = exec.init(mode, n, cols, max_tile_elems);
            CHECK_TRUE(panel > 0);
            if (force_multipanel) {
                CHECK_TRUE(panel < cols);
            }
            std::vector<float> Y_got(static_cast<size_t>(ldY) * cols, 0.0f);

            for (int c0 = 0; c0 < cols; c0 += panel) {
                const int cur = std::min(panel, cols - c0);
                CHECK_TRUE(exec.begin_panel(c0, cur, X.data(), ldX, use_pre_fp16 ? X_fp16_pre.data() : nullptr));
                int slot = 0;
                for (int rs = 0; rs < n; rs += H) {
                    const int re = std::min(n, rs + H);
                    const int rows_i = re - rs;
                    for (int cs = 0; cs < rs; cs += H) {
                        const int ce = std::min(rs, cs + H);
                        const int cols_j = ce - cs;
                        const int t_rows = t_transposed ? cols_j : rows_i;
                        const int t_cols = t_transposed ? rows_i : cols_j;
                        const int ldT = ((t_rows + 15) / 16) * 16;
                        void* ptr = exec.acquire_tile_host_slot(slot);
                        CHECK_TRUE(ptr != nullptr);
                        if (t_transposed) {
                            for (int lp = 0; lp < rows_i; ++lp) {
                                for (int lq = 0; lq < cols_j; ++lq) {
                                    const float v = static_cast<float>(A[(rs + lp) + static_cast<size_t>(cs + lq) * n]);
                                    if (mode == gcta_gpu::SymmTileExecutor::ElemMode::Fp16)
                                        static_cast<uint16_t*>(ptr)[static_cast<size_t>(lp) * ldT + lq] = ref_f32_to_fp16_rne(v);
                                    else
                                        static_cast<float*>(ptr)[static_cast<size_t>(lp) * ldT + lq] = v;
                                }
                            }
                        } else {
                            for (int lq = 0; lq < cols_j; ++lq) {
                                for (int lp = 0; lp < rows_i; ++lp) {
                                    const float v = static_cast<float>(A[(rs + lp) + static_cast<size_t>(cs + lq) * n]);
                                    if (mode == gcta_gpu::SymmTileExecutor::ElemMode::Fp16)
                                        static_cast<uint16_t*>(ptr)[lp + static_cast<size_t>(lq) * ldT] = ref_f32_to_fp16_rne(v);
                                    else
                                        static_cast<float*>(ptr)[lp + static_cast<size_t>(lq) * ldT] = v;
                                }
                            }
                        }
                        CHECK_TRUE(exec.submit_offdiag_tile(slot, t_rows, t_cols, ldT, rs, cs, t_transposed));
                        slot ^= 1;
                    }
                    const int ldD = ((rows_i + 15) / 16) * 16;
                    void* ptr = exec.acquire_tile_host_slot(slot);
                    CHECK_TRUE(ptr != nullptr);
                    for (int c = 0; c < rows_i; ++c) {
                        for (int r = 0; r < rows_i; ++r) {
                            const float v = static_cast<float>(A[(rs + r) + static_cast<size_t>(rs + c) * n]);
                            if (mode == gcta_gpu::SymmTileExecutor::ElemMode::Fp16)
                                static_cast<uint16_t*>(ptr)[r + static_cast<size_t>(c) * ldD] = ref_f32_to_fp16_rne(v);
                            else
                                static_cast<float*>(ptr)[r + static_cast<size_t>(c) * ldD] = v;
                        }
                    }
                    CHECK_TRUE(exec.submit_diag_tile(slot, rows_i, ldD, rs));
                    slot ^= 1;
                }
                CHECK_TRUE(exec.finish_panel(c0, cur, Y_got.data(), ldY));
            }
            exec.release();

            if (force_multipanel) {
                gcta_gpu::GpuInitOptions restore_opts;
                restore_opts.mode = gcta_gpu::GpuMode::Auto;
                gcta_gpu::init(restore_opts);
            }

            double diff_sq = 0.0, ref_sq = 0.0;
            for (int c = 0; c < cols; ++c) {
                for (int i = 0; i < n; ++i) {
                    const double r = Y_ref[i + static_cast<size_t>(c) * n];
                    const double g = Y_got[i + static_cast<size_t>(c) * ldY];
                    diff_sq += (r - g) * (r - g);
                    ref_sq += r * r;
                }
            }
            const double rel_err = std::sqrt(diff_sq / std::max(1e-30, ref_sq));
            const double tol = (mode == gcta_gpu::SymmTileExecutor::ElemMode::Fp16) ? 2e-3 : 1e-5;
            CHECK_TRUE(rel_err < tol);
        }
    };

    // Single-panel transposed & non-transposed tiles + X_fp16_pre
    run_exec_case(/*n=*/197, /*cols=*/19, /*H=*/70, /*use_pre_fp16=*/false, /*t_transposed=*/true,  /*force_multipanel=*/false);
    run_exec_case(/*n=*/197, /*cols=*/19, /*H=*/70, /*use_pre_fp16=*/false, /*t_transposed=*/false, /*force_multipanel=*/false);
    run_exec_case(/*n=*/197, /*cols=*/19, /*H=*/70, /*use_pre_fp16=*/true,  /*t_transposed=*/true,  /*force_multipanel=*/false);
    // Multi-panel (cols=96 > 64) under capped VRAM
    run_exec_case(/*n=*/256, /*cols=*/96, /*H=*/64, /*use_pre_fp16=*/false, /*t_transposed=*/true,  /*force_multipanel=*/true);

    // dense_upper_symm_f32 + chunked_symmetric_matvec_f32 (cols=135 >= 128 -> GPU path + trace_K/trace_K2)
    {
        const int n = 197, cols = 135;
        Eigen::MatrixXf K_full(n, n);
        double ref_trK = 0.0, ref_trK2 = 0.0;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i <= j; ++i) {
                const float v = ref_fp16_to_f32(ref_f32_to_fp16_rne(dist(rng)));
                K_full(i, j) = v;
                K_full(j, i) = v;
                if (i == j) {
                    ref_trK += static_cast<double>(v);
                    ref_trK2 += static_cast<double>(v) * static_cast<double>(v);
                } else {
                    ref_trK2 += 2.0 * static_cast<double>(v) * static_cast<double>(v);
                }
            }
        }
        Eigen::MatrixXf X_mat(n, cols);
        for (int c = 0; c < cols; ++c)
            for (int i = 0; i < n; ++i)
                X_mat(i, c) = dist(rng);

        Eigen::MatrixXd Y_ref_d = K_full.cast<double>() * X_mat.cast<double>();
        const double ref_norm = std::max(1e-30, Y_ref_d.norm());

        for (bool use_16 : {true, false}) {
            Eigen::MatrixXf Y_dense = gcta_chunked::dense_upper_symm_f32(K_full, X_mat, use_16);
            const double rel_dense = (Y_dense.cast<double>() - Y_ref_d).norm() / ref_norm;
            CHECK_TRUE(rel_dense < (use_16 ? 2e-3 : 1e-5));

            Eigen::MatrixXf tile_buf;
            gcta_chunked::TileReaderF32 reader;
            reader.read_T_fn = [&](int rs, int re, int cs, int ce) -> Eigen::Ref<const Eigen::MatrixXf> {
                tile_buf = K_full.block(rs, cs, re - rs, ce - cs).transpose();
                return tile_buf;
            };
            double trK = 0.0, trK2 = 0.0;
            Eigen::MatrixXf Y_chunk = gcta_chunked::chunked_symmetric_matvec_f32(
                reader, n, /*block_size=*/70, X_mat, &trK, &trK2, use_16);
            const double rel_chunk = (Y_chunk.cast<double>() - Y_ref_d).norm() / ref_norm;
            CHECK_TRUE(rel_chunk < (use_16 ? 2e-3 : 1e-5));
            CHECK_TRUE(std::abs(trK - ref_trK) <= 1e-3 * std::max(1.0, std::abs(ref_trK)));
            CHECK_TRUE(std::abs(trK2 - ref_trK2) <= 1e-4 * std::max(1.0, std::abs(ref_trK2)));
        }
    }

    std::cout << "[PASS] GPU SymmTileExecutor Fp16/Fp32, multi-panel, & chunked trace checks\n";
}

void test_stage3_dense_and_streaming() {
    std::mt19937 rng(777);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    // 1. Cholesky-QR (1-pass, 2-pass, Sketched, shifted recovery) via GPU when active or CPU fallback.
    {
        const int m = 1024, k = 280;
        Eigen::MatrixXf Y0(m, k);
        for (int j = 0; j < k; ++j) {
            for (int i = 0; i < m; ++i) {
                Y0(i, j) = ndist(rng);
            }
        }
        // Make last column nearly collinear with column 0 to test conditioning + exact passes.
        Y0.col(k - 1) = Y0.col(0) + 1e-4f * Y0.col(k - 1);

        Eigen::MatrixXd G_ws;
        Eigen::MatrixXf Gf_ws;
        for (int min_p : {1, 2}) {
            Eigen::MatrixXf Q = Y0;
            CholeskyQrStats stats{};
            const int rc = gcta_cholesky_qr_thin_Q(m, k, Q.data(), m, &G_ws, &Gf_ws, min_p, &stats);
            CHECK_EQ(rc, 0);
            const Eigen::MatrixXd QtQ = Q.cast<double>().transpose() * Q.cast<double>();
            const double ortho_err = (QtQ - Eigen::MatrixXd::Identity(k, k)).norm();
            CHECK_TRUE(ortho_err < (min_p == 1 ? 5e-3 : 5e-4));
        }

        // Sketched mode
        {
            Eigen::MatrixXf Q = Y0;
            CholeskyQrStats stats{};
            const int rc = gcta_cholesky_qr_thin_Q(
                m, k, Q.data(), m, &G_ws, &Gf_ws, 2, &stats, CholeskyQrMode::Sketched);
            CHECK_EQ(rc, 0);
            const Eigen::MatrixXd QtQ = Q.cast<double>().transpose() * Q.cast<double>();
            CHECK_TRUE((QtQ - Eigen::MatrixXd::Identity(k, k)).norm() < 5e-4);
        }

        // Ill-conditioned matrix triggering shifted Cholesky recovery without Householder (kappa ~ 5e4).
        {
            Eigen::MatrixXf Q_base = Y0;
            CHECK_EQ(gcta_cholesky_qr_thin_Q(m, k, Q_base.data(), m, &G_ws, &Gf_ws, 2), 0);
            Eigen::MatrixXf Y_ill = Q_base;
            for (int j = 0; j < k; ++j) {
                const float scale = static_cast<float>(std::pow(10.0, -4.7 * static_cast<double>(j) / k));
                Y_ill.col(j) *= scale;
            }
            // Rotate right singular space so every column has ~unit norm before scaling but kappa stays ~5e4.
            Eigen::MatrixXf R_mix = Eigen::MatrixXf::Zero(k, k);
            for (int j = 0; j < k; ++j) {
                R_mix(j, j) = 1.0f;
                R_mix(j, (j + 1) % k) = 0.99f;
            }
            Y_ill = (Y_ill * R_mix).eval();
            CholeskyQrStats stats{};
            const int rc = gcta_cholesky_qr_thin_Q(m, k, Y_ill.data(), m, &G_ws, &Gf_ws, 1, &stats);
            CHECK_EQ(rc, 0);
            CHECK_TRUE(stats.shifted >= 1);
            CHECK_EQ(stats.householder, 0);
            const Eigen::MatrixXd QtQ = Y_ill.cast<double>().transpose() * Y_ill.cast<double>();
            CHECK_TRUE((QtQ - Eigen::MatrixXd::Identity(k, k)).norm() < 5e-4);
        }

        // Exact rank-deficient matrix (zero column) -> 2 shifts then Householder fallback.
        {
            Eigen::MatrixXf Y_zero = Y0;
            Y_zero.col(3).setZero();
            CholeskyQrStats stats{};
            const int rc = gcta_cholesky_qr_thin_Q(m, k, Y_zero.data(), m, &G_ws, &Gf_ws, 1, &stats);
            CHECK_EQ(rc, 0);
            CHECK_EQ(stats.householder, 1);
            const Eigen::MatrixXd QtQ = Y_zero.cast<double>().transpose() * Y_zero.cast<double>();
            CHECK_TRUE((QtQ - Eigen::MatrixXd::Identity(k, k)).norm() < 5e-4);
        }

        // Direct gcta_qr_thin_Q float check (GPU cusolverDnSgeqrf/orgqr when active, LAPACKE otherwise).
        {
            const int k_qr = 200;
            Eigen::MatrixXf Y_hh = Y0.leftCols(k_qr);
            Y_hh.col(5) = Y_hh.col(0);
            CHECK_EQ(gcta_qr_thin_Q(m, k_qr, Y_hh.data(), m), 0);
            const Eigen::MatrixXd QtQ = Y_hh.cast<double>().transpose() * Y_hh.cast<double>();
            CHECK_TRUE((QtQ - Eigen::MatrixXd::Identity(k_qr, k_qr)).norm() < 5e-4);
        }
    }

    // 2. form_upper_gram_float / form_upper_gram_double + eigh_upper_asc_f/d + rotate_basis_inplace.
    {
        const int n = 1024, k_ext = 280, k_target = 260;
        Eigen::MatrixXf A(n, k_ext), C(n, k_ext);
        for (int j = 0; j < k_ext; ++j) {
            for (int i = 0; i < n; ++i) {
                A(i, j) = ndist(rng);
                C(i, j) = ndist(rng);
            }
        }
        const Eigen::MatrixXd B_ref = A.cast<double>().transpose() * C.cast<double>();
        const double b_ref_norm = std::max(1e-30, B_ref.triangularView<Eigen::Upper>().toDenseMatrix().norm());

        Eigen::MatrixXf B_f;
        gcta_eigh::detail::form_upper_gram_float(A, C, B_f);
        const Eigen::MatrixXd B_f_upper = B_f.cast<double>().triangularView<Eigen::Upper>();
        const Eigen::MatrixXd B_ref_upper = B_ref.triangularView<Eigen::Upper>();
        CHECK_TRUE((B_f_upper - B_ref_upper).norm() / b_ref_norm < 1e-5);

        Eigen::MatrixXd B_d;
        gcta_eigh::detail::form_upper_gram_double<float>(A, C, B_d);
        const Eigen::MatrixXd B_d_upper = B_d.triangularView<Eigen::Upper>();
        CHECK_TRUE((B_d_upper - B_ref_upper).norm() / b_ref_norm < 1e-5);

        // Build symmetric SPD test matrix from Q_k * diag(w_true) * Q_k^T (FP64 orthonormal Q_k).
        Eigen::MatrixXd M_k(k_ext, k_ext);
        for (int j = 0; j < k_ext; ++j)
            for (int i = 0; i < k_ext; ++i)
                M_k(i, j) = static_cast<double>(ndist(rng));
        const Eigen::MatrixXd U = Eigen::HouseholderQR<Eigen::MatrixXd>(M_k).householderQ();
        Eigen::VectorXd w_true(k_ext);
        for (int i = 0; i < k_ext; ++i) {
            w_true[i] = 0.5 + 3.0 * static_cast<double>(i) / static_cast<double>(k_ext);
        }
        const Eigen::MatrixXd S_ref = U * w_true.asDiagonal() * U.transpose();

        Eigen::MatrixXf S_f = S_ref.cast<float>();
        Eigen::MatrixXf Z_f;
        Eigen::VectorXd w_got_f;
        gcta_eigh::detail::eigh_upper_asc_f(S_f, w_got_f, Z_f);
        CHECK_TRUE((w_got_f - w_true).norm() / w_true.norm() < 5e-5);
        const double eig_res_f =
            (S_ref * Z_f.cast<double>() - Z_f.cast<double>() * w_got_f.asDiagonal()).norm() / S_ref.norm();
        CHECK_TRUE(eig_res_f < 1e-4);

        Eigen::MatrixXd S_d = S_ref;
        Eigen::MatrixXd Z_d;
        Eigen::VectorXd w_got_d;
        gcta_eigh::detail::eigh_upper_asc_d(S_d, w_got_d, Z_d);
        CHECK_TRUE((w_got_d - w_true).norm() / w_true.norm() < 1e-11);
        const double eig_res_d = (S_ref * Z_d - Z_d * w_got_d.asDiagonal()).norm() / S_ref.norm();
        CHECK_TRUE(eig_res_d < 1e-11);

        // rotate_basis_inplace with reverse_Z_cols = true
        Eigen::MatrixXf Q_rot = A;
        Eigen::MatrixXf Z_rev_ref(k_ext, k_target);
        for (int j = 0; j < k_target; ++j) {
            Z_rev_ref.col(j) = Z_f.col(k_ext - 1 - j);
        }
        const Eigen::MatrixXd Q_rot_ref = A.cast<double>() * Z_rev_ref.cast<double>();
        Eigen::MatrixXf Z_f_copy = Z_f;
        gcta_eigh::detail::rotate_basis_inplace<float>(
            Q_rot, Z_f_copy, k_target, /*reverse_Z_cols=*/true, /*keep_trailing_cols=*/false);
        CHECK_EQ(Q_rot.cols(), k_target);
        CHECK_TRUE((Q_rot.cast<double>() - Q_rot_ref).norm() / Q_rot_ref.norm() < 1e-5);
    }

    // 3. chunked_symmetric_matvec_f32 sweep lifecycle check.
    {
        const int n = 240, cols = 200;
        Eigen::MatrixXf K(n, n), X(n, cols);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i <= j; ++i) {
                const float v = (i == j) ? 1.5f : 0.05f * ndist(rng);
                K(i, j) = K(j, i) = v;
            }
        }
        for (int c = 0; c < cols; ++c)
            for (int i = 0; i < n; ++i)
                X(i, c) = ndist(rng);

        struct MockSweep : gcta_chunked::TileSweep {
            int acq = 0, rel = 0;
            void acquire(int) override { ++acq; }
            void release(int) override { ++rel; }
        };
        int sweep_creations = 0, last_acq = 0, last_rel = 0;
        Eigen::MatrixXf tile_buf;
        gcta_chunked::TileReaderF32 reader;
        reader.read_T_fn = [&](int rs, int re, int cs, int ce) -> Eigen::Ref<const Eigen::MatrixXf> {
            tile_buf = K.block(rs, cs, re - rs, ce - cs).transpose();
            return tile_buf;
        };
        reader.begin_sweep_fn = [&](const std::vector<int>&) -> std::unique_ptr<gcta_chunked::TileSweep> {
            ++sweep_creations;
            return std::make_unique<MockSweep>();
        };
        (void)last_acq;
        (void)last_rel;
        const Eigen::MatrixXf Y = gcta_chunked::chunked_symmetric_matvec_f32(
            reader, n, /*block_size=*/80, X, nullptr, nullptr, /*use_bf16=*/false);
        const Eigen::MatrixXd Y_ref = K.cast<double>() * X.cast<double>();
        CHECK_TRUE(sweep_creations >= 1);
        CHECK_TRUE((Y.cast<double>() - Y_ref).norm() / Y_ref.norm() < 1e-5);
    }
    std::cout << "[PASS] Stage 3 dense linear algebra & sweep lifecycle checks\n";
}

void test_gpu_stage3_tiling_and_panels() {
    if (!gcta_gpu::is_active()) {
        std::cout << "[SKIP] test_gpu_stage3_tiling_and_panels (GPU inactive)\n";
        return;
    }
    std::mt19937 rng(999);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    // Direct dpotrf_lower_f64_host check (works on any active GPU, independent of fast_fp64 gating).
    {
        const int k = 320;
        Eigen::MatrixXd M(k, k);
        for (int j = 0; j < k; ++j)
            for (int i = 0; i < k; ++i)
                M(i, j) = static_cast<double>(ndist(rng));
        Eigen::MatrixXd G_gpu = M.transpose() * M + Eigen::MatrixXd::Identity(k, k);
        Eigen::MatrixXd G_cpu = G_gpu;
        int gpu_info = -1;
        CHECK_TRUE(gcta_gpu::dpotrf_lower_f64_host(k, G_gpu.data(), k, &gpu_info));
        CHECK_EQ(gpu_info, 0);
        CHECK_EQ(gcta_dpotrf(k, G_cpu.data(), k), 0);
        const Eigen::MatrixXd L_gpu = G_gpu.triangularView<Eigen::Lower>();
        const Eigen::MatrixXd L_cpu = G_cpu.triangularView<Eigen::Lower>();
        CHECK_TRUE((L_gpu - L_cpu).norm() / L_cpu.norm() < 1e-12);

        // Non-SPD matrix -> info > 0
        Eigen::MatrixXd G_bad = -Eigen::MatrixXd::Identity(k, k);
        int bad_info = 0;
        CHECK_TRUE(gcta_gpu::dpotrf_lower_f64_host(k, G_bad.data(), k, &bad_info));
        CHECK_TRUE(bad_info > 0);
    }

    // Resident CholeskyQrGpuSession + try_spotrf_and_apply_resident (SPD + non-SPD fallback)
    {
        const int n = 1024, k = 280;
        Eigen::MatrixXf Q_res(n, k);
        for (int j = 0; j < k; ++j)
            for (int i = 0; i < n; ++i)
                Q_res(i, j) = ndist(rng);
        gcta_gpu::CholeskyQrGpuSession sess;
        CHECK_TRUE(sess.begin(n, k, Q_res.data(), n));
        CHECK_TRUE(sess.is_resident());
        Eigen::MatrixXf G_f(k, k);
        CHECK_TRUE(sess.compute_gram_lower(Q_res.data(), n, G_f.data(), k));
        int sp_info = -1;
        CHECK_EQ(sess.try_spotrf_and_apply_resident(&sp_info), 0);
        CHECK_EQ(sp_info, 0);
        CHECK_TRUE(sess.finish(Q_res.data(), n));
        const Eigen::MatrixXd QtQ = Q_res.cast<double>().transpose() * Q_res.cast<double>();
        CHECK_TRUE((QtQ - Eigen::MatrixXd::Identity(k, k)).norm() < 5e-4);

        // Non-SPD check: exact zero column -> try_spotrf_and_apply_resident returns 1 (sp_info > 0)
        // (Unlike a duplicate column, an exact zero column yields G(2,2) == 0.0f regardless of FMA rounding order.)
        Eigen::MatrixXf Q_dup(n, k);
        for (int j = 0; j < k; ++j)
            for (int i = 0; i < n; ++i)
                Q_dup(i, j) = ndist(rng);
        Q_dup.col(2).setZero();
        CHECK_TRUE(sess.begin(n, k, Q_dup.data(), n));
        CHECK_TRUE(sess.compute_gram_lower(Q_dup.data(), n, G_f.data(), k));
        int sp_dup_info = -1;
        CHECK_EQ(sess.try_spotrf_and_apply_resident(&sp_dup_info), 1);
        CHECK_TRUE(sp_dup_info > 0);
        sess.release();
    }

    // Force row-tiled CholeskyQrGpuSession, gram_upper_f32_host, and rotate_basis_f32_host via vram_limit_gb.
    {
        const int n = 4096, k = 280, k_target = 260;
        Eigen::MatrixXf Y0(n, k), C(n, k);
        for (int j = 0; j < k; ++j) {
            for (int i = 0; i < n; ++i) {
                Y0(i, j) = ndist(rng);
                C(i, j) = ndist(rng);
            }
        }
        Eigen::MatrixXf Z(k, k_target);
        for (int j = 0; j < k_target; ++j)
            for (int i = 0; i < k; ++i)
                Z(i, j) = ndist(rng);

        // 0.003 GiB (~3 MiB): 4096 * 280 * 4 B = 4.37 MiB > avail, forcing row-tiled chunks of ~1536 rows.
        gcta_gpu::GpuInitOptions cap_opts;
        cap_opts.mode = gcta_gpu::GpuMode::Auto;
        cap_opts.vram_limit_gb = 0.003;
        gcta_gpu::init(cap_opts);
        CHECK_TRUE(gcta_gpu::is_active());

        // Row-tiled CholeskyQrGpuSession
        {
            Eigen::MatrixXf Q = Y0;
            gcta_gpu::CholeskyQrGpuSession sess;
            CHECK_TRUE(sess.begin(n, k, Q.data(), n));
            CHECK_TRUE(!sess.is_resident());
            Eigen::MatrixXf G_f(k, k);
            Eigen::MatrixXd G_d(k, k);
            for (int pass = 0; pass < 2; ++pass) {
                CHECK_TRUE(sess.compute_gram_lower(Q.data(), n, G_f.data(), k));
                gcta_cpu_detail::copy_lower_f2d(k, G_f.data(), G_d.data());
                CHECK_EQ(gcta_dpotrf(k, G_d.data(), k), 0);
                gcta_cpu_detail::copy_lower_d2f(k, G_d.data(), G_f.data());
                CHECK_TRUE(sess.apply_inv_chol_right(G_f.data(), k, Q.data(), n));
            }
            CHECK_TRUE(sess.finish(Q.data(), n));
            const Eigen::MatrixXd QtQ = Q.cast<double>().transpose() * Q.cast<double>();
            CHECK_TRUE((QtQ - Eigen::MatrixXd::Identity(k, k)).norm() < 5e-4);
        }

        // Row-tiled gram_upper_f32_host
        {
            Eigen::MatrixXf B_got(k, k);
            CHECK_TRUE(gcta_gpu::gram_upper_f32_host(n, k, Y0.data(), n, C.data(), n, B_got.data(), k));
            const Eigen::MatrixXd B_ref = Y0.cast<double>().transpose() * C.cast<double>();
            CHECK_TRUE((B_got.cast<double>() - B_ref).norm() / B_ref.norm() < 1e-5);
        }

        // Row-tiled rotate_basis_f32_host
        {
            Eigen::MatrixXf Q_rot = Y0;
            const Eigen::MatrixXd Q_ref = Y0.cast<double>() * Z.cast<double>();
            int done_rows = 0;
            CHECK_TRUE(gcta_gpu::rotate_basis_f32_host(n, k, k_target, Q_rot.data(), n, Z.data(), k, &done_rows));
            CHECK_EQ(done_rows, n);
            CHECK_TRUE((Q_rot.leftCols(k_target).cast<double>() - Q_ref).norm() / Q_ref.norm() < 1e-5);
        }
    }

    // Guarded multi-panel streaming: 3 panels (<= kMaxDiskStreamGpuPanels=4) uses GPU; >4 falls back to 1-sweep CPU.
    {
        const int n = 2048, cols = 400, blk = 512;
        Eigen::MatrixXf K(n, n), X(n, cols);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i <= j; ++i)
                K(i, j) = K(j, i) = (i == j) ? 1.5f : 0.01f * ndist(rng);
        for (int c = 0; c < cols; ++c)
            for (int i = 0; i < n; ++i)
                X(i, c) = ndist(rng);
        const Eigen::MatrixXd Y_ref = K.cast<double>() * X.cast<double>();

        struct CountingSweep : gcta_chunked::TileSweep {
            int& max_band;
            explicit CountingSweep(int& m) : max_band(m) {}
            void acquire(int b) override { max_band = std::max(max_band, b); }
            void release(int) override {}
        };

        auto run_panel_cap_case = [&](double vram_gb, int expected_sweeps) {
            gcta_gpu::GpuInitOptions cap_opts;
            cap_opts.mode = gcta_gpu::GpuMode::Auto;
            cap_opts.vram_limit_gb = vram_gb;
            gcta_gpu::init(cap_opts);
            int sweeps = 0, last_bands_size = 0, max_band = -1;
            Eigen::MatrixXf tile_buf;
            gcta_chunked::TileReaderF32 reader;
            reader.read_T_fn = [&](int rs, int re, int cs, int ce) -> Eigen::Ref<const Eigen::MatrixXf> {
                tile_buf = K.block(rs, cs, re - rs, ce - cs).transpose();
                return tile_buf;
            };
            reader.begin_sweep_fn = [&](const std::vector<int>& b) -> std::unique_ptr<gcta_chunked::TileSweep> {
                ++sweeps;
                last_bands_size = static_cast<int>(b.size()) - 1;
                return std::make_unique<CountingSweep>(max_band);
            };
            const Eigen::MatrixXf Y = gcta_chunked::chunked_symmetric_matvec_f32(
                reader, n, blk, X, nullptr, nullptr, /*use_bf16=*/false);
            CHECK_EQ(sweeps, expected_sweeps);
            CHECK_EQ(max_band, last_bands_size - 1);
            CHECK_TRUE((Y.cast<double>() - Y_ref).norm() / Y_ref.norm() < 1e-5);
        };

        // ~5.2 MiB usable -> 2 MiB tile bufs + 3 MiB for 192 cols -> ceil(400/192)=3 panels (<=4 -> GPU runs 3 sweeps)
        run_panel_cap_case(0.0052, 3);
        // ~3.1 MiB usable -> 2 MiB tile bufs + 1 MiB for 64 cols -> ceil(400/64)=7 panels (>4 -> CPU runs 1 sweep)
        run_panel_cap_case(0.0031, 1);
    }

    gcta_gpu::GpuInitOptions restore_opts;
    restore_opts.mode = gcta_gpu::GpuMode::Auto;
    gcta_gpu::init(restore_opts);
    std::cout << "[PASS] GPU Stage 3 row-tiling & guarded multi-panel checks\n";
}

void test_stage4_kn_handoff_and_expand_eigh() {
    std::mt19937 rng(2027);
    std::normal_distribution<float> ndist(0.0f, 1.0f);
    std::uniform_int_distribution<int> gdist(0, 2);

    // 1. Direct kn_layout quantization parity against cpu layout + Stage 1/2 fast_i8 with and without missingness.
    for (FastMlmaMode mode : {FastMlmaMode::Adaptive, FastMlmaMode::Slice2}) {
        for (bool unit_w : {true, false}) {
            const int n = 133, k = 160, bs = 40;
            Eigen::MatrixXf Uk(n, k);
            for (int j = 0; j < k; ++j)
                for (int i = 0; i < n; ++i)
                    Uk(i, j) = ndist(rng) * (1.0f / (1.0f + 0.05f * static_cast<float>(j)));
            Eigen::VectorXf dk = Eigen::VectorXf::LinSpaced(k, 4.0f, 0.2f);
            Eigen::VectorXf sqrt_ck = Eigen::VectorXf::LinSpaced(k, 0.2f, 1.2f);
            Eigen::VectorXf w_sqrt(n);
            if (unit_w) {
                w_sqrt.setOnes();
            } else {
                for (int s = 0; s < n; ++s) w_sqrt[s] = 0.6f + 0.8f * static_cast<float>((s % 7) + 1) / 7.0f;
            }
            const double S_w2 = w_sqrt.cast<double>().array().square().sum();

            auto q_cpu = build_quantized_woodbury_uk_from_nxk(
                Uk, sqrt_ck, w_sqrt, unit_w, S_w2, mode, /*max_q_rows=*/256,
                /*release_src_pages=*/false, /*kn_layout=*/false);
            auto q_kn = build_quantized_woodbury_uk_from_nxk(
                Uk, sqrt_ck, w_sqrt, unit_w, S_w2, mode, /*max_q_rows=*/256,
                /*release_src_pages=*/false, /*kn_layout=*/true);

            CHECK_EQ(q_cpu.tiles.size(), q_kn.tiles.size());
            CHECK_TRUE(std::abs(q_cpu.delta_quant - q_kn.delta_quant) <=
                       1e-6 * std::max(1e-12, std::abs(q_cpu.delta_quant)));
            CHECK_TRUE(std::abs(q_cpu.delta_quant_2s - q_kn.delta_quant_2s) <=
                       1e-6 * std::max(1e-12, std::abs(q_cpu.delta_quant_2s)));
            for (size_t ti = 0; ti < q_cpu.tiles.size(); ++ti) {
                const auto& tc = q_cpu.tiles[ti];
                const auto& tk = q_kn.tiles[ti];
                CHECK_EQ(tc.r_begin, tk.r_begin);
                CHECK_EQ(tc.r_count, tk.r_count);
                CHECK_EQ(tc.q_rows, tk.q_rows);
                CHECK_EQ(tc.is_2slice, tk.is_2slice);
                CHECK_EQ(tc.has_lo_refine, tk.has_lo_refine);
                CHECK_TRUE(tk.q_is_kn_layout);
                for (int rl = 0; rl < tc.r_count; ++rl) {
                    CHECK_TRUE(std::abs(tc.alpha_hi[rl] - tk.alpha_hi[rl]) <= 1e-12);
                    CHECK_TRUE(std::abs(tc.u_sum_q[rl] - tk.u_sum_q[rl]) <= 1e-12);
                    if (tc.is_2slice || tc.has_lo_refine) {
                        CHECK_TRUE(std::abs(tc.alpha_lo[rl] - tk.alpha_lo[rl]) <= 1e-12);
                    }
                    if (tc.has_lo_refine) {
                        CHECK_TRUE(std::abs(tc.u_sum_q_2s[rl] - tk.u_sum_q_2s[rl]) <= 1e-12);
                    }
                }
            }

            if (gcta_gpu::has_int8_imma()) {
                bool has_lo = false;
                for (const auto& t : q_kn.tiles) if (t.has_lo_refine) has_lo = true;
                q_kn.gpu_cache = gcta_gpu::create_woodbury_gpu_cache(q_kn, has_lo);
                CHECK_TRUE(q_kn.gpu_cache && q_kn.gpu_cache->valid());
            }

            WoodburyMLMACache wb;
            wb.Uk_f = Uk.transpose();
            wb.ck_f = sqrt_ck.array().square().matrix();
            wb.sqrt_ck_f = sqrt_ck;
            wb.sigma2_eff_f = 0.85f;

            const int ldG = 192;
            HugeAlignedBuffer<int8_t> G_buf = make_huge_aligned_uninitialized<int8_t>(static_cast<size_t>(ldG) * bs);
            std::vector<uint8_t> valid_v(bs, 1);
            std::vector<float> mu_v(bs, 0.0f), x_norm_v(bs, 0.0f);
            std::vector<std::vector<int>> snp_miss(bs);
            for (int c = 0; c < bs; ++c) {
                std::memset(G_buf.get() + static_cast<size_t>(c) * ldG, 0, ldG);
                double sum = 0.0, ssq = 0.0;
                for (int s = 0; s < n; ++s) {
                    const int8_t g = static_cast<int8_t>(gdist(rng));
                    G_buf.get()[s + static_cast<size_t>(c) * ldG] = g;
                    sum += g;
                }
                if (c % 5 == 0) {
                    snp_miss[c] = {3, 17, 99};
                    for (int ms : snp_miss[c]) {
                        sum -= G_buf.get()[ms + static_cast<size_t>(c) * ldG];
                        G_buf.get()[ms + static_cast<size_t>(c) * ldG] = 0;
                    }
                }
                const int n_obs = n - static_cast<int>(snp_miss[c].size());
                const float mu = static_cast<float>(sum / std::max(1, n_obs));
                mu_v[c] = mu;
                for (int s = 0; s < n; ++s) {
                    const bool is_miss = std::find(snp_miss[c].begin(), snp_miss[c].end(), s) != snp_miss[c].end();
                    const double xc = is_miss ? 0.0 : (static_cast<double>(G_buf.get()[s + static_cast<size_t>(c) * ldG]) - mu);
                    const double xw = xc * static_cast<double>(w_sqrt[s]);
                    ssq += xw * xw;
                }
                x_norm_v[c] = static_cast<float>(ssq);
            }

            Eigen::VectorXf xvx_cpu(bs), xvx_kn(bs);
            HugeAlignedBuffer<int32_t> P_tmp;
            std::vector<float> sA, sB, sC;
            std::vector<double> hi_cpu(bs), hi_kn(bs);
            woodbury_xvx_diag_block_fast_i8(
                wb, q_cpu, G_buf.get(), ldG, bs, valid_v, mu_v, x_norm_v, snp_miss,
                xvx_cpu, P_tmp, sA, sB, sC, /*block_has_miss=*/true, nullptr, nullptr, 0, 0, nullptr, &hi_cpu);
            woodbury_xvx_diag_block_fast_i8(
                wb, q_kn, G_buf.get(), ldG, bs, valid_v, mu_v, x_norm_v, snp_miss,
                xvx_kn, P_tmp, sA, sB, sC, /*block_has_miss=*/true, nullptr, nullptr, 0, 0, nullptr, &hi_kn);

            for (int c = 0; c < bs; ++c) {
                CHECK_TRUE(std::abs(xvx_cpu[c] - xvx_kn[c]) <= 1e-4f * std::max(1.0f, std::abs(xvx_cpu[c])));
            }

            if (mode == FastMlmaMode::Adaptive) {
                std::vector<int> cand_idx = {0, 3, 5, 10, 19, 25, 34};
                const int m_cand = static_cast<int>(cand_idx.size());
                HugeAlignedBuffer<int8_t> cand_G = make_huge_aligned_uninitialized<int8_t>(static_cast<size_t>(ldG) * m_cand);
                std::vector<float> cand_mu(m_cand), cand_xnorm(m_cand);
                std::vector<double> cand_hi_cpu(m_cand), cand_hi_kn(m_cand);
                std::vector<std::vector<int>> cand_miss(m_cand);
                for (int ci = 0; ci < m_cand; ++ci) {
                    const int c = cand_idx[ci];
                    std::memcpy(cand_G.get() + static_cast<size_t>(ci) * ldG,
                                G_buf.get() + static_cast<size_t>(c) * ldG, ldG);
                    cand_mu[ci] = mu_v[c];
                    cand_xnorm[ci] = x_norm_v[c];
                    cand_hi_cpu[ci] = hi_cpu[c];
                    cand_hi_kn[ci] = hi_kn[c];
                    cand_miss[ci] = snp_miss[c];
                }
                std::vector<float> ref_cpu(m_cand), ref_kn(m_cand);
                HugeAlignedBuffer<int32_t> P_hi_c, P_lo_c;
                AlignedRawBuffer<int32_t, 64> miss_acc;
                refine_adaptive_batch_fast_i8(
                    wb, q_cpu, cand_G.get(), ldG, m_cand, cand_mu, cand_xnorm, cand_hi_cpu,
                    cand_miss, /*batch_has_miss=*/true, ref_cpu,
                    P_hi_c, P_lo_c, miss_acc, sA, sB, sC);
                refine_adaptive_batch_fast_i8(
                    wb, q_kn, cand_G.get(), ldG, m_cand, cand_mu, cand_xnorm, cand_hi_kn,
                    cand_miss, /*batch_has_miss=*/true, ref_kn,
                    P_hi_c, P_lo_c, miss_acc, sA, sB, sC);
                for (int ci = 0; ci < m_cand; ++ci) {
                    CHECK_TRUE(std::abs(ref_cpu[ci] - ref_kn[ci]) <= 1e-4f * std::max(1.0f, std::abs(ref_cpu[ci])));
                }
            }
        }
    }

    // 2. gcta_eigh::expand_symmetric_eigh<float> accuracy check (exercises GPU deflate/Gram/comb when active)
    {
        const int n = 1024, k0 = 160, k_ext = 280, k_target = 260;
        Eigen::MatrixXd M_k(n, k_ext);
        for (int j = 0; j < k_ext; ++j)
            for (int i = 0; i < n; ++i)
                M_k(i, j) = static_cast<double>(ndist(rng));
        const Eigen::HouseholderQR<Eigen::MatrixXd> qr(M_k);
        const Eigen::MatrixXd Q_full = qr.householderQ() * Eigen::MatrixXd::Identity(n, k_ext);
        Eigen::VectorXd lam = Eigen::VectorXd::Zero(k_ext);
        for (int j = 0; j < k_ext; ++j) {
            lam[j] = 100.0 * std::pow(0.985, static_cast<double>(j));
        }
        const Eigen::MatrixXd A = Q_full * lam.asDiagonal() * Q_full.transpose();
        const Eigen::MatrixXf A_f = A.cast<float>();

        const Eigen::MatrixXf V0 = Q_full.leftCols(k0).cast<float>();
        const Eigen::VectorXd theta0 = lam.head(k0);
        auto apply_mat = [&](const Eigen::Ref<const Eigen::MatrixXf>& X) -> Eigen::MatrixXf {
            return A_f * X;
        };
        const auto res = gcta_eigh::expand_symmetric_eigh<float>(
            apply_mat, V0, theta0, k_ext, k_target, /*power_iter=*/3);
        CHECK_EQ(res.eigenvectors.rows(), n);
        CHECK_EQ(res.eigenvectors.cols(), k_target);
        for (int j = 0; j < k_target; ++j) {
            CHECK_TRUE(std::abs(res.eigenvalues[j] - lam[j]) <= 2e-2 * std::max(1.0, lam[j]));
        }
        const Eigen::MatrixXd QtQ = res.eigenvectors.cast<double>().transpose() * res.eigenvectors.cast<double>();
        CHECK_TRUE((QtQ - Eigen::MatrixXd::Identity(k_target, k_target)).norm() < 5e-3);
    }

    std::cout << "[PASS] Stage 4 kn-layout handoff, missingness parity, & expand_symmetric_eigh checks\n";
}

}  // namespace

int main(int argc, char** argv) {
    bool require_gpu = false;
    bool run_bench_int8 = false;
    if (const char* env = std::getenv("GCTA_TEST_REQUIRE_GPU")) {
        require_gpu = (std::string_view(env) == "1" || std::string_view(env) == "true" || std::string_view(env) == "ON");
    }
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--require-gpu") require_gpu = true;
        if (std::string_view(argv[i]) == "--bench-int8") run_bench_int8 = true;
    }

    test_fp16_conversion();
    test_gpu_lifecycle();
    test_stage3_dense_and_streaming();
    test_stage4_kn_handoff_and_expand_eigh();

    gcta_gpu::GpuInitOptions opts;
    opts.mode = gcta_gpu::GpuMode::Auto;
    gcta_gpu::init(opts);
    if (gcta_gpu::is_active()) {
        test_gpu_int8_gemms();
        test_gpu_fp16_gemm();
        test_gpu_grm_int8_session();
        test_gpu_woodbury_cache();
        test_gpu_symm_tile_executor();
        test_gpu_stage3_tiling_and_panels();
        test_stage4_kn_handoff_and_expand_eigh();
        if (run_bench_int8) {
            gcta_gpu::bench_int8_heuristics();
        }
    } else {
        std::cout << "[SKIP] GPU kernel tests skipped (no active CUDA device in this build/host)\n";
        if (run_bench_int8) {
            gcta_gpu::bench_int8_heuristics();
        }
        if (require_gpu) {
            std::cerr << "FAIL: --require-gpu set, but no active CUDA GPU was initialized.\n";
            ++g_failures;
        }
    }
    if (require_gpu && (!gcta_gpu::has_int8_imma() || !gcta_gpu::has_fp16_hmma())) {
        std::cerr << "FAIL: --require-gpu set, but INT8 IMMA or FP16 HMMA is unavailable.\n";
        ++g_failures;
    }
    gcta_gpu::shutdown();

    if (g_failures > 0) {
        std::cerr << g_failures << " assertion(s) failed.\n";
        return 1;
    }
    std::cout << "All test_gpu_cublaslt checks passed.\n";
    return 0;
}
