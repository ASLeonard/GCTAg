#!/bin/bash
#SBATCH --job-name=gcta_gpu_bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8192
# Target Turing+ / Ampere+ / Ada RTX GPUs on Euler (override via e.g. sbatch --gpus=rtx_3090:1)
#SBATCH --gpus=rtx_4090:1
#SBATCH --time=02:00:00
#SBATCH --output=gcta_gpu_bench_%j.out
#SBATCH --error=gcta_gpu_bench_%j.err

set -euo pipefail

# Turnkey Euler RTX GPU build + unit verification + 4-stage A/B benchmark (--gpu vs --no-gpu).
# Environment overrides:
#   BFILE           PLINK1 .bed/.bim/.fam prefix (if unset, generates a synthetic n=2500, m=10000 dataset)
#   PHENO           Phenotype file for reml/mlma (auto-generated alongside synthetic BFILE)
#   BUILD_DIR       Build directory (default: build_gpu)
#   OUT_DIR         Benchmark output directory (default: ${TMPDIR:-/tmp}/gcta_gpu_bench_${SLURM_JOB_ID:-local})
#   SKIP_BUILD      1 to skip cmake configure/build and use BIN_PATH directly
#   BIN_PATH        Path to GCTAg binary (default: ${BUILD_DIR}/GCTAg)
#   GPU_VRAM_GB     Optional --gpu-vram-gb cap passed alongside --gpu
#   GCTA_BLAS_BACKEND / GCTA_BLAS_LIBRARY / GCTA_BLAS_INCLUDE_DIR / Boost_DIR

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-${REPO_DIR}/build_gpu}"
BIN_PATH="${BIN_PATH:-${BUILD_DIR}/GCTAg}"
TEST_BIN="${BUILD_DIR}/test_gpu_cublaslt"
OUT_DIR="${OUT_DIR:-${TMPDIR:-/tmp}/gcta_gpu_bench_${SLURM_JOB_ID:-local}}"
SKIP_BUILD="${SKIP_BUILD:-0}"
GPU_VRAM_GB="${GPU_VRAM_GB:-0}"
THREADS="${SLURM_CPUS_PER_TASK:-16}"

mkdir -p "${OUT_DIR}"

echo "=== Euler GPU Host Info ==="
hostname
lscpu | grep -E "Model name|CPU\(s\):" || true
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version --format=csv
else
    echo "WARNING: nvidia-smi not found on PATH"
fi

cmake_meets_min() {
    command -v cmake >/dev/null 2>&1 || return 1
    local ver maj min
    ver="$(cmake --version | awk 'NR==1{print $3}')"
    maj="${ver%%.*}"
    min="${ver#*.}"; min="${min%%.*}"
    [[ "${maj:-0}" -gt 4 || ( "${maj:-0}" -eq 4 && "${min:-0}" -ge 5 ) ]]
}

cxx_meets_min() {
    local cxx="${1:-}"
    [[ -n "${cxx}" ]] && command -v "${cxx}" >/dev/null 2>&1 || return 1
    local ver_line maj
    ver_line="$("${cxx}" --version 2>/dev/null | head -n1)"
    if [[ "${ver_line}" == *"AOCC"* ]]; then
        maj="$(printf '%s\n' "${ver_line}" | sed -nE 's/.*clang version ([0-9]+)\..*/\1/p')"
        [[ "${maj:-0}" -ge 21 ]]
    elif [[ "${ver_line}" == *"clang"* || "${ver_line}" == *"Clang"* ]]; then
        maj="$(printf '%s\n' "${ver_line}" | sed -nE 's/.*version ([0-9]+)\..*/\1/p')"
        [[ "${maj:-0}" -ge 23 ]]
    else
        maj="$("${cxx}" -dumpfullversion -dumpversion 2>/dev/null | cut -d. -f1)"
        [[ "${maj:-0}" -ge 16 ]]
    fi
}

if [[ "${SKIP_BUILD}" -eq 0 ]]; then
    # Only load Euler modules when the current environment lacks CUDA/CMake>=4.5/compiler;
    # avoid blindly loading stack/2024-06 gcc/cmake if newer custom toolchains are already on PATH.
    if command -v module >/dev/null 2>&1; then
        if ! command -v nvcc >/dev/null 2>&1 && [[ -z "${CUDA_HOME:-}${CUDA_ROOT:-}" ]]; then
            module load cuda >/dev/null 2>&1 || true
        fi
        if ! cmake_meets_min; then
            module load cmake >/dev/null 2>&1 || true
        fi
        if ! cxx_meets_min "${CXX:-g++}" && ! cxx_meets_min "clang++"; then
            module load gcc >/dev/null 2>&1 || true
        fi
    fi

    if ! cmake_meets_min; then
        echo "ERROR: CMake >= 4.5 is required (found: $(cmake --version 2>/dev/null | head -n1 || echo 'none'))." >&2
        echo "Load/prepend CMake >= 4.5 before running or set SKIP_BUILD=1 with a prebuilt BIN_PATH." >&2
        exit 1
    fi

    CXX_CANDIDATE="${CXX:-}"
    if [[ -z "${CXX_CANDIDATE}" ]]; then
        for cand in g++ g++-16 clang++ aoc++; do
            if cxx_meets_min "${cand}"; then
                CXX_CANDIDATE="${cand}"
                break
            fi
        done
    elif ! cxx_meets_min "${CXX_CANDIDATE}"; then
        echo "ERROR: CXX=${CXX_CANDIDATE} does not meet CMakeLists.txt minimum (GCC>=16, Clang>=23, or AOCC>=6.0)." >&2
        exit 1
    fi
    if [[ -z "${CXX_CANDIDATE}" ]]; then
        echo "ERROR: No supported C++23 compiler found on PATH (need GCC>=16, Clang>=23, or AOCC>=6.0)." >&2
        exit 1
    fi

    # Auto-detect BLAS backend/library/include when not explicitly provided
    if [[ -z "${GCTA_BLAS_BACKEND:-}" ]]; then
        if [[ -n "${AOCL_ROOT:-}" && -f "${AOCL_ROOT}/lib/libblis-mt.so" ]]; then
            GCTA_BLAS_BACKEND="AOCL"
        elif [[ -n "${MKLROOT:-}" && -f "${MKLROOT}/lib/libmkl_rt.so" ]]; then
            GCTA_BLAS_BACKEND="MKL"
        else
            GCTA_BLAS_BACKEND="OpenBLAS"
        fi
    fi

    _search_prefixes=()
    for p in "${AOCL_ROOT:-}" "${MKLROOT:-}" "${OPENBLAS_ROOT:-}" "${EBROOTOPENBLAS:-}" "${EBROOTBOOST:-}" "${BOOST_ROOT:-}" "${CONDA_PREFIX:-}"; do
        [[ -n "${p}" && -d "${p}" ]] && _search_prefixes+=("${p}")
    done
    if [[ -n "${CMAKE_PREFIX_PATH:-}" ]]; then
        IFS=':' read -r -a _cpp_arr <<< "${CMAKE_PREFIX_PATH}"
        for p in "${_cpp_arr[@]}"; do
            [[ -n "${p}" && -d "${p}" ]] && _search_prefixes+=("${p}")
        done
    fi

    if [[ -z "${GCTA_BLAS_LIBRARY:-}" ]]; then
        case "${GCTA_BLAS_BACKEND}" in
            AOCL)
                for p in "${_search_prefixes[@]}"; do
                    if [[ -f "${p}/lib/libblis-mt.so" ]]; then GCTA_BLAS_LIBRARY="${p}/lib/libblis-mt.so"; break; fi
                done
                ;;
            MKL)
                for p in "${_search_prefixes[@]}"; do
                    if [[ -f "${p}/lib/libmkl_rt.so" ]]; then GCTA_BLAS_LIBRARY="${p}/lib/libmkl_rt.so"; break; fi
                done
                ;;
            OpenBLAS)
                for p in "${_search_prefixes[@]}" /usr /usr/local; do
                    for libdir in lib lib64 lib/x86_64-linux-gnu; do
                        if [[ -f "${p}/${libdir}/libopenblas.so" ]]; then
                            GCTA_BLAS_LIBRARY="${p}/${libdir}/libopenblas.so"
                            break 2
                        fi
                    done
                done
                ;;
        esac
    fi

    if [[ -z "${GCTA_BLAS_INCLUDE_DIR:-}" ]]; then
        for p in "${_search_prefixes[@]}" /usr /usr/local; do
            case "${GCTA_BLAS_BACKEND}" in
                AOCL) [[ -f "${p}/include/blis.h" ]] && { GCTA_BLAS_INCLUDE_DIR="${p}/include"; break; } ;;
                MKL)  [[ -f "${p}/include/mkl.h"  ]] && { GCTA_BLAS_INCLUDE_DIR="${p}/include"; break; } ;;
                OpenBLAS)
                    for incdir in "${p}/include" "${p}/include/openblas" "${p}/include/x86_64-linux-gnu"; do
                        if [[ -f "${incdir}/cblas.h" ]]; then
                            GCTA_BLAS_INCLUDE_DIR="${incdir}"
                            break 2
                        fi
                    done
                    ;;
            esac
        done
    fi

    if [[ -z "${GCTA_BLAS_LIBRARY:-}" || -z "${GCTA_BLAS_INCLUDE_DIR:-}" ]]; then
        echo "ERROR: Could not resolve BLAS paths for GCTA_BLAS_BACKEND=${GCTA_BLAS_BACKEND}." >&2
        echo "Export GCTA_BLAS_BACKEND, GCTA_BLAS_LIBRARY, and GCTA_BLAS_INCLUDE_DIR (or set SKIP_BUILD=1)." >&2
        exit 1
    fi

    if [[ -z "${Boost_DIR:-}" ]]; then
        for p in "${_search_prefixes[@]}"; do
            for bdir in "${p}"/lib/cmake/Boost-* "${p}"/lib64/cmake/Boost-*; do
                if [[ -f "${bdir}/BoostConfig.cmake" ]]; then
                    Boost_DIR="${bdir}"
                    break 2
                fi
            done
        done
    fi

    echo "=== Building GCTAg + test_gpu_cublaslt (-DGCTA_USE_CUDA=ON) ==="
    CMAKE_EXTRA=(
        "-DGCTA_BLAS_BACKEND=${GCTA_BLAS_BACKEND}"
        "-DGCTA_BLAS_LIBRARY=${GCTA_BLAS_LIBRARY}"
        "-DGCTA_BLAS_INCLUDE_DIR=${GCTA_BLAS_INCLUDE_DIR}"
    )
    if [[ -n "${CUDA_HOME:-}" ]]; then
        CMAKE_EXTRA+=("-DCUDA_TOOLKIT_ROOT_DIR=${CUDA_HOME}")
    elif [[ -n "${CUDA_ROOT:-}" ]]; then
        CMAKE_EXTRA+=("-DCUDA_TOOLKIT_ROOT_DIR=${CUDA_ROOT}")
    elif command -v nvcc >/dev/null 2>&1; then
        NVCC_DIR="$(dirname "$(dirname "$(command -v nvcc)")")"
        CMAKE_EXTRA+=("-DCUDA_TOOLKIT_ROOT_DIR=${NVCC_DIR}")
    fi
    if [[ -n "${GCTA_LAPACKE_LIBRARY:-}" ]]; then
        CMAKE_EXTRA+=("-DGCTA_LAPACKE_LIBRARY=${GCTA_LAPACKE_LIBRARY}")
    fi
    if [[ -n "${Boost_DIR:-}" ]]; then
        CMAKE_EXTRA+=("-DBoost_DIR=${Boost_DIR}")
    fi
    if [[ -z "${CXX:-}" ]]; then
        CMAKE_EXTRA+=("-DCMAKE_CXX_COMPILER=${CXX_CANDIDATE}")
    fi

    cmake -S "${REPO_DIR}" -B "${BUILD_DIR}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DGCTA_USE_CUDA=ON \
        -DGCTA_BUILD_BED_TESTS=ON \
        "${CMAKE_EXTRA[@]}"
    cmake --build "${BUILD_DIR}" -j "${THREADS}" --target GCTAg test_gpu_cublaslt
fi

export OMP_NUM_THREADS="${THREADS}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-spread}"
export OMP_PLACES="${OMP_PLACES:-cores}"

echo "=== Running test_gpu_cublaslt ==="
"${TEST_BIN}" --require-gpu

echo "=== Binary Version ==="
"${BIN_PATH}" --version

# Prepare benchmark dataset if BFILE is not provided
SYN_BFILE="${OUT_DIR}/syn_data"
if [[ -z "${BFILE:-}" ]]; then
    echo "=== Generating Synthetic PLINK BED Dataset (n=2500, m=10000) ==="
    python3 - "${SYN_BFILE}" <<'PY'
import os, random, struct, sys

prefix = sys.argv[1]
n, m = 2500, 10000
rng = random.Random(2026)

# PLINK1 SNP-major .bed: magic 0x6C 0x1B 0x01
nbytes = (n + 3) // 4
causal_idx = sorted(rng.sample(range(m), 50))
causal_beta = {idx: rng.gauss(0.0, 0.25) for idx in causal_idx}
poly = [0.0] * n

with open(prefix + ".bed", "wb") as fbed, open(prefix + ".bim", "w") as fbim:
    fbed.write(b"\x6c\x1b\x01")
    for j in range(m):
        p = rng.uniform(0.05, 0.45)
        buf = bytearray(nbytes)
        vals = [0] * n
        for i in range(n):
            u1 = rng.random()
            u2 = rng.random()
            dos = (1 if u1 < p else 0) + (1 if u2 < p else 0)
            vals[i] = dos
            # PLINK encoding: 00->0(hom ref), 10->1(het), 11->2(hom alt)
            code = 0 if dos == 0 else (2 if dos == 1 else 3)
            buf[i >> 2] |= (code << (2 * (i & 3)))
        fbed.write(buf)
        chr_id = (j % 10) + 1
        fbim.write(f"{chr_id}\trs{j+1}\t0\t{(j+1)*100}\tA\tG\n")
        if j in causal_beta:
            b = causal_beta[j]
            mu = 2.0 * p
            for i in range(n):
                poly[i] += (vals[i] - mu) * b

with open(prefix + ".fam", "w") as ffam, open(prefix + ".pheno", "w") as fph:
    for i in range(n):
        fid = f"F{i+1}"
        iid = f"I{i+1}"
        y = poly[i] + rng.gauss(0.0, 1.0)
        ffam.write(f"{fid}\t{iid}\t0\t0\t1\t{y:.6f}\n")
        fph.write(f"{fid}\t{iid}\t{y:.6f}\n")
PY
    BFILE="${SYN_BFILE}"
    PHENO="${SYN_BFILE}.pheno"
elif [[ -z "${PHENO:-}" ]]; then
    if [[ -f "${BFILE}.pheno" ]]; then
        PHENO="${BFILE}.pheno"
    else
        echo "ERROR: BFILE set (${BFILE}) but PHENO not set and ${BFILE}.pheno missing." >&2
        exit 1
    fi
fi

THREADS="${THREADS}"
GPU_FLAGS=("--gpu")
if awk "BEGIN{exit !(${GPU_VRAM_GB} > 0)}"; then
    GPU_FLAGS+=("--gpu-vram-gb" "${GPU_VRAM_GB}")
fi

run_timed() {
    local label="$1"
    shift
    local t0 t1
    t0=$(date +%s.%N)
    "$@"
    t1=$(date +%s.%N)
    local dt
    dt=$(awk "BEGIN{printf \"%.3f\", ${t1} - ${t0}}")
    echo "[TIME] ${label}: ${dt}s"
}

echo "=== Stage 1: GRM make (--fast --grm-fp16) A/B ==="
run_timed "Stage1_CPU" "${BIN_PATH}" --no-gpu --threads "${THREADS}" grm make --bfile "${BFILE}" --fast --out "${OUT_DIR}/grm_cpu"
run_timed "Stage1_GPU" "${BIN_PATH}" "${GPU_FLAGS[@]}" --threads "${THREADS}" grm make --bfile "${BFILE}" --fast --out "${OUT_DIR}/grm_gpu"

echo "=== Stage 2: PCA (--grm-fp16 --fast --pcs 128) A/B ==="
run_timed "Stage2_CPU" "${BIN_PATH}" --no-gpu --threads "${THREADS}" pca --grm "${OUT_DIR}/grm_cpu" --grm-fp16 --fast --pcs 128 --seed 1 --out "${OUT_DIR}/pca_cpu"
run_timed "Stage2_GPU" "${BIN_PATH}" "${GPU_FLAGS[@]}" --threads "${THREADS}" pca --grm "${OUT_DIR}/grm_gpu" --grm-fp16 --fast --pcs 128 --seed 1 --out "${OUT_DIR}/pca_gpu"

echo "=== Stage 3: REML (Woodbury .grm.f16) A/B ==="
run_timed "Stage3_CPU" "${BIN_PATH}" --no-gpu --threads "${THREADS}" reml --bfile "${BFILE}" --grm "${OUT_DIR}/grm_cpu" --grm-fp16 --pheno "${PHENO}" --fast --seed 1 --out "${OUT_DIR}/reml_cpu"
run_timed "Stage3_GPU" "${BIN_PATH}" "${GPU_FLAGS[@]}" --threads "${THREADS}" reml --bfile "${BFILE}" --grm "${OUT_DIR}/grm_gpu" --grm-fp16 --pheno "${PHENO}" --fast --seed 1 --out "${OUT_DIR}/reml_gpu"

echo "=== Stage 4: MLMA (--fast) A/B ==="
run_timed "Stage4_CPU" "${BIN_PATH}" --no-gpu --threads "${THREADS}" mlma --bfile "${BFILE}" --load-reml "${OUT_DIR}/reml_cpu.reml" --pheno "${PHENO}" --fast --out "${OUT_DIR}/mlma_cpu"
run_timed "Stage4_GPU" "${BIN_PATH}" "${GPU_FLAGS[@]}" --threads "${THREADS}" mlma --bfile "${BFILE}" --load-reml "${OUT_DIR}/reml_gpu.reml" --pheno "${PHENO}" --fast --out "${OUT_DIR}/mlma_gpu"

echo "=== Numerical Parity Summary (GPU vs CPU) ==="
python3 - "${OUT_DIR}" <<'PY'
import math, struct, sys, os

out = sys.argv[1]

# 1. Stage 1 GRM .grm.f16 byte/value comparison
def check_grm_f16():
    p_cpu = os.path.join(out, "grm_cpu.grm.f16")
    p_gpu = os.path.join(out, "grm_gpu.grm.f16")
    with open(p_cpu, "rb") as fc, open(p_gpu, "rb") as fg:
        bc, bg = fc.read(), fg.read()
    assert len(bc) == len(bg), f"grm.f16 size mismatch {len(bc)} vs {len(bg)}"
    diffs = sum(1 for a, b in zip(bc, bg) if a != b)
    print(f"Stage 1 (.grm.f16): total_bytes={len(bc)}, differing_bytes={diffs}")

# 2. Stage 2 PCA .eigenval comparison
def check_pca():
    def read_vals(p):
        with open(p) as f:
            return [float(line.strip()) for line in f if line.strip()]
    vc = read_vals(os.path.join(out, "pca_cpu.eigenval"))
    vg = read_vals(os.path.join(out, "pca_gpu.eigenval"))
    assert len(vc) == len(vg) and len(vc) > 0, f"eigenval count mismatch {len(vc)} vs {len(vg)}"
    max_rel = max(abs(a - b) / max(1e-12, abs(a)) for a, b in zip(vc, vg))
    top_rel = max(abs(a - b) / max(1e-12, abs(a)) for a, b in zip(vc[:10], vg[:10]))
    print(f"Stage 2 (.eigenval): top={vc[0]:.6f} vs {vg[0]:.6f}, top10_max_rel_diff={top_rel:.3e}, all_max_rel_diff={max_rel:.3e}")
    assert top_rel < 1e-2, f"Stage 2 top-10 eigenval mismatch too large: {top_rel}"

# 3. Stage 4 MLMA p-value / chi2 comparison
def check_mlma():
    def read_p(p):
        res = []
        with open(p) as f:
            hdr = f.readline().strip().split()
            p_idx = hdr.index("p") if "p" in hdr else len(hdr) - 1
            for line in f:
                toks = line.strip().split()
                if toks:
                    try:
                        res.append(float(toks[p_idx]))
                    except ValueError:
                        res.append(float("nan"))
        return res
    pc = read_p(os.path.join(out, "mlma_cpu.mlma"))
    pg = read_p(os.path.join(out, "mlma_gpu.mlma"))
    assert len(pc) == len(pg) and len(pc) > 0, f"mlma row count mismatch {len(pc)} vs {len(pg)}"
    max_log_diff = 0.0
    for a, b in zip(pc, pg):
        if math.isnan(a) or math.isnan(b) or a <= 0 or b <= 0:
            continue
        max_log_diff = max(max_log_diff, abs(-math.log10(a) - (-math.log10(b))))
    print(f"Stage 4 (.mlma): snps={len(pc)}, max_abs_neglog10p_diff={max_log_diff:.3e}")
    assert max_log_diff < 5e-2, f"Stage 4 MLMA -log10(p) mismatch too large: {max_log_diff}"

check_grm_f16()
check_pca()
check_mlma()
PY

echo "=== Euler GPU Benchmark & Parity Check Complete ==="
