#!/bin/bash
#SBATCH --job-name=gcta_gpu_bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4096
# Target Turing+ / Ampere+ / Ada RTX GPUs on Euler (override via e.g. sbatch --gpus=rtx_4090:1)
#SBATCH --gpus=rtx_3090:1
#SBATCH --time=04:00:00
#SBATCH --output=gcta_gpu_bench_%j.out
#SBATCH --error=gcta_gpu_bench_%j.err

set -euo pipefail

# Turnkey Euler GPU benchmark + 4-stage A/B parity suite (--gpu vs --no-gpu).
#
# Defaults target:
#   Binary : /cluster/work/pausch/alex/software/GCTA/binaries_GPU/GCTAg_83659d1
#   75k    : /cluster/work/pausch/alex/GCTAg/MANUSCRIPT_RESULTS/bench_BTA5_n75000_m600000/n75000_m600000
#   150k   : /cluster/work/pausch/alex/GCTAg/MANUSCRIPT_RESULTS/bench_BTA5_n150000_m600000/n150000_m600000
#   Pheno  : /cluster/work/pausch/alex/GCTAg/MANUSCRIPT_RESULTS/bench_BTA5_n75000_m600000/SCS_pure.pheno
#            (contains all 150k IDs; GCTAg automatically subsets to --bfile's .fam samples)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
if [[ -z "${REPO_DIR:-}" ]]; then
    if [[ -f "${SCRIPT_DIR}/CMakeLists.txt" ]]; then
        REPO_DIR="${SCRIPT_DIR}"
    elif [[ -f "${SUBMIT_DIR}/CMakeLists.txt" ]]; then
        REPO_DIR="${SUBMIT_DIR}"
    else
        REPO_DIR="/cluster/work/pausch/alex/software/GCTA"
    fi
fi
DEFAULT_BIN="/cluster/work/pausch/alex/software/GCTA/binaries_GPU/GCTAg_83659d1"
DEFAULT_75K_BFILE="/cluster/work/pausch/alex/GCTAg/MANUSCRIPT_RESULTS/bench_BTA5_n75000_m600000/n75000_m600000"
DEFAULT_150K_BFILE="/cluster/work/pausch/alex/GCTAg/MANUSCRIPT_RESULTS/bench_BTA5_n150000_m600000/n150000_m600000"
DEFAULT_885K_BFILE="/cluster/work/pausch/alex/GCTAg/PETASCALE/data/FLECKVIEH.HD"
DEFAULT_PHENO="/cluster/work/pausch/alex/GCTAg/MANUSCRIPT_RESULTS/bench_BTA5_n75000_m600000/SCS_pure.pheno"
DEFAULT_885K_PHENO="/cluster/work/pausch/alex/GCTAg/PETASCALE/data/sim_h2_0.40.pheno"

PFILE="${PFILE:-}"
USE_PFILE="${USE_PFILE:-0}"
DATASET="${DATASET:-75k}"
MODE="${MODE:-ab}"                 # ab | gpu | cpu
STAGES="${STAGES:-1,2,3,4}"        # comma-separated subset of 1,2,3,4
DRY_RUN="${DRY_RUN:-0}"
BUILD_DIR="${BUILD_DIR:-${REPO_DIR}/build_gpu}"
BIN_EXPLICIT=0
[[ -n "${BIN_PATH:-}" ]] && BIN_EXPLICIT=1
BIN_PATH="${BIN_PATH:-${DEFAULT_BIN}}"
TEST_BIN="${TEST_BIN:-}"
SKIP_BUILD="${SKIP_BUILD:-}"
WORK_DIR="${WORK_DIR:-}"
OUT_DIR="${OUT_DIR:-}"
PREBUILT_GRM="${PREBUILT_GRM:-}"
GPU_VRAM_GB="${GPU_VRAM_GB:-0}"
GPU_DEVICE="${GPU_DEVICE:-}"
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-16}}"
PCA_K="${PCA_K:-128}"              # >= 128 exercises GPU SymmTileExecutor in Stage 2
WB_K="${WB_K:-20000}"              # Woodbury rank for real datasets (MP for syn)
SEED="${SEED:-13582515}"
MLMA_STREAM_BUDGET="${MLMA_STREAM_BUDGET:-}"  # auto: 8 for 885k, 2 otherwise
GRM_TILE_BUDGET="${GRM_TILE_BUDGET:-}" # auto: 0 for 75k/syn, 32 for 150k, 130 for 885k
GRM_CHUNKED_BUDGET="${GRM_CHUNKED_BUDGET:-}" # auto: 64 for 885k, 0 (--grm-fp16) otherwise
GRM_READ_MODE="${GRM_READ_MODE:-direct}"
GRM_READ_THREADS="${GRM_READ_THREADS:-8}"
USE_QCOVAR="${USE_QCOVAR:-1}"      # 1 = slice top QCOVAR_PCS PCs from Stage 2 as --qcovar for Stage 3/4
QCOVAR_PCS="${QCOVAR_PCS:-6}"      # Matches bench_euler_192_stages234.sh (6 PCs + intercept = 7 fixed effects)
QCOVAR="${QCOVAR:-}"               # Optional precomputed --qcovar file when Stage 2 is skipped
REF_DIR="${REF_DIR:-}"             # Optional Zen4 reference dir (e.g. s234_euler192_22351375)

usage() {
    cat <<'EOF'
Usage: bench_euler_gpu.sh [OPTIONS]

4-stage Euler GPU benchmark (Stage 1: grm make, Stage 2: pca, Stage 3: reml, Stage 4: mlma).

Options:
  --dataset <75k|150k|885k|syn>  Dataset preset (default: 75k; override paths via BFILE/PFILE/PHENO)
  --pfile <PREFIX>          Use PLINK2 fileset (<PREFIX>.pgen/.pvar/.psam) instead of --bfile
  --use-pfile               Use .pgen/.pvar/.psam companion files at the resolved dataset path
  --gpu-only                Run only GPU commands (skip --no-gpu baseline & A/B parity)
  --cpu-only                Run only --no-gpu CPU commands
  --stages <1,2,3,4|1,2,34> Comma-separated stages: 3+4 split or 34/inline fused REML+MLMA (default: 1,2,3,4)
  --no-qcovar               Omit --qcovar (6 PCs) from Stage 3 REML and Stage 4 MLMA
  --qcovar-pcs <K>          Number of leading PCs sliced for --qcovar (default: 6)
  --ref-dir <DIR>           Compare outputs against Zen4 reference dir (ref_pca/ref_reml/ref_mlma)
  --build                   Configure & build GCTAg + test_gpu_cublaslt (-DGCTA_USE_CUDA=ON)
  --dry-run                 Print resolved config and exact commands without executing
  -h, --help                Show this help message and exit

Environment overrides:
  BIN_PATH                  GCTAg binary (default: .../binaries_GPU/GCTAg_83659d1)
  BFILE                     PLINK1 prefix without .bed (or with .bed, stripped automatically)
  PFILE / USE_PFILE         PLINK2 prefix without .pgen (or 1 to use .pgen/.pvar/.psam at dataset path)
  PHENO                     Phenotype file (default: .../bench_BTA5_n75000_m600000/SCS_pure.pheno)
  PREBUILT_GRM              Existing .grm.f16 prefix when --stages omits 1
  QCOVAR                    Explicit --qcovar file when Stage 2 is omitted
  REF_DIR                   Reference dir for parity checks (auto-checked for 150k if present)
  OUT_DIR                   Persistent logs/CSV/summary dir (default: ./gpu_bench_<dataset>_<jobid>)
  WORK_DIR                  Fast scratch dir for large GRM/REML/MLMA intermediates ($TMPDIR)
  THREADS                   OpenMP threads (default: ${SLURM_CPUS_PER_TASK:-16})
  PCA_K / WB_K / SEED       PCA PCs (default: 128) / Woodbury rank (default: 20000) / RNG seed
  GRM_TILE_BUDGET           GB cap for Stage 1 GRM tiling (auto: 0 for 75k, 32 for 150k, 130 for 885k)
  GRM_CHUNKED_BUDGET        GB cap for disk-streamed GRM in Stage 2/3/34 (auto: 64 for 885k, 0=dense --grm-fp16)
  GRM_READ_MODE/THREADS     Chunked GRM I/O mode/threads (defaults: direct / 8)
  MLMA_STREAM_BUDGET        GB budget for Stage 4 SNP streaming block (auto: 8 for 885k, 2 otherwise)
  GPU_VRAM_GB / GPU_DEVICE  Forwarded as --gpu-vram-gb / --gpu-device
  SKIP_BUILD                1 = use BIN_PATH directly, 0 = build in BUILD_DIR
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset)
            [[ $# -ge 2 ]] || { echo "ERROR: --dataset requires an argument." >&2; exit 2; }
            DATASET="$2"
            shift 2
            ;;
        --dataset=*)
            DATASET="${1#*=}"
            shift
            ;;
        --pfile)
            [[ $# -ge 2 ]] || { echo "ERROR: --pfile requires an argument." >&2; exit 2; }
            PFILE="$2"
            shift 2
            ;;
        --pfile=*)
            PFILE="${1#*=}"
            shift
            ;;
        --use-pfile)
            USE_PFILE=1
            shift
            ;;
        --gpu-only)
            MODE="gpu"
            shift
            ;;
        --cpu-only)
            MODE="cpu"
            shift
            ;;
        --stages)
            [[ $# -ge 2 ]] || { echo "ERROR: --stages requires an argument (e.g. 1,2,3,4)." >&2; exit 2; }
            STAGES="$2"
            shift 2
            ;;
        --stages=*)
            STAGES="${1#*=}"
            shift
            ;;
        --no-qcovar)
            USE_QCOVAR=0
            shift
            ;;
        --qcovar-pcs)
            [[ $# -ge 2 ]] || { echo "ERROR: --qcovar-pcs requires an argument." >&2; exit 2; }
            QCOVAR_PCS="$2"
            shift 2
            ;;
        --ref-dir)
            [[ $# -ge 2 ]] || { echo "ERROR: --ref-dir requires an argument." >&2; exit 2; }
            REF_DIR="$2"
            shift 2
            ;;
        --build)
            SKIP_BUILD=0
            [[ "${BIN_EXPLICIT}" -eq 0 ]] && BIN_PATH="${BUILD_DIR}/GCTAg"
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "${MODE}" in
    ab|gpu|cpu) ;;
    *) echo "ERROR: Invalid MODE='${MODE}' (expected ab|gpu|cpu)." >&2; exit 2 ;;
esac

case "${DATASET}" in
    75k|150k|885k|syn) ;;
    *)
        if [[ -z "${BFILE:-}" && -z "${PFILE:-}" ]]; then
            echo "ERROR: Invalid DATASET='${DATASET}' (expected 75k|150k|885k|syn)." >&2
            exit 2
        fi
        ;;
esac

RUN_S1=0; RUN_S2=0; RUN_S3=0; RUN_S4=0; RUN_S34=0
IFS=',' read -r -a _STAGE_ARR <<< "${STAGES}"
for st in "${_STAGE_ARR[@]}"; do
    case "${st}" in
        1|grm)     RUN_S1=1 ;;
        2|pca)     RUN_S2=1 ;;
        3|reml)    RUN_S3=1 ;;
        4|mlma)    RUN_S4=1 ;;
        34|inline) RUN_S34=1 ;;
        "")        ;;
        *) echo "ERROR: Invalid stage '${st}' in --stages '${STAGES}'." >&2; exit 2 ;;
    esac
done
if [[ $((RUN_S1 + RUN_S2 + RUN_S3 + RUN_S4 + RUN_S34)) -eq 0 ]]; then
    echo "ERROR: No stages selected via --stages '${STAGES}'." >&2
    exit 2
fi
if [[ "${RUN_S34}" -eq 1 && ( "${RUN_S3}" -eq 1 || "${RUN_S4}" -eq 1 ) ]]; then
    echo "ERROR: Cannot combine stage '34'/'inline' with separate '3' or '4' in --stages '${STAGES}'." >&2
    exit 2
fi

if [[ -z "${SKIP_BUILD}" ]]; then
    if [[ -x "${BIN_PATH}" || "${DRY_RUN}" -eq 1 ]]; then
        SKIP_BUILD=1
    else
        SKIP_BUILD=0
        [[ "${BIN_EXPLICIT}" -eq 0 ]] && BIN_PATH="${BUILD_DIR}/GCTAg"
    fi
fi

if [[ -z "${TEST_BIN}" ]]; then
    for cand in \
        "${REPO_DIR}/binaries_GPU/test_gpu_cublaslt" \
        "${BUILD_DIR}/test_gpu_cublaslt" \
        "${REPO_DIR}/build/test_gpu_cublaslt"; do
        if [[ -x "${cand}" ]]; then
            TEST_BIN="${cand}"
            break
        fi
    done
    TEST_BIN="${TEST_BIN:-${BUILD_DIR}/test_gpu_cublaslt}"
fi

OUT_DIR="${OUT_DIR:-${SUBMIT_DIR}/gpu_bench_${DATASET}_${SLURM_JOB_ID:-local}}"

if [[ -z "${WORK_DIR}" ]]; then
    _tmp_base="${TMPDIR:-/tmp}"
    _need_gb=2
    [[ "${DATASET}" == "75k" ]] && _need_gb=40
    [[ "${DATASET}" == "150k" ]] && _need_gb=100
    [[ "${DATASET}" == "885k" ]] && _need_gb=850
    _avail_gb=0
    if [[ -d "${_tmp_base}" && -w "${_tmp_base}" ]]; then
        _avail_kb=$(df -Pk "${_tmp_base}" 2>/dev/null | awk 'NR==2{print $4}')
        _avail_gb=$(( ${_avail_kb:-0} / 1048576 ))
    fi
    if [[ "${_avail_gb}" -ge "${_need_gb}" ]]; then
        WORK_DIR="${_tmp_base}/gcta_gpu_work_${DATASET}_${SLURM_JOB_ID:-$$}"
    else
        WORK_DIR="${OUT_DIR}/work"
        echo "INFO: ${_tmp_base} has ${_avail_gb} GiB free (< ${_need_gb} GiB for ${DATASET}); using WORK_DIR=${WORK_DIR}."
    fi
fi

if [[ -n "${PFILE:-}" && -z "${BFILE:-}" ]]; then
    PFILE="${PFILE%.pgen}"
    PHENO="${PHENO:-${DEFAULT_PHENO}}"
elif [[ -n "${BFILE:-}" ]]; then
    BFILE="${BFILE%.bed}"
    PHENO="${PHENO:-${DEFAULT_PHENO}}"
elif [[ "${DATASET}" == "75k" ]]; then
    BFILE="${DEFAULT_75K_BFILE}"
    PHENO="${PHENO:-${DEFAULT_PHENO}}"
elif [[ "${DATASET}" == "150k" ]]; then
    BFILE="${DEFAULT_150K_BFILE}"
    PHENO="${PHENO:-${DEFAULT_PHENO}}"
elif [[ "${DATASET}" == "885k" ]]; then
    BFILE="${DEFAULT_885K_BFILE}"
    PHENO="${PHENO:-${DEFAULT_885K_PHENO}}"
else
    BFILE="${WORK_DIR}/syn_data"
    PHENO="${PHENO:-${WORK_DIR}/syn_data.pheno}"
    [[ "${WB_K}" == "20000" ]] && WB_K="MP"
fi

if [[ "${USE_PFILE}" -eq 1 && -z "${PFILE:-}" ]]; then
    PFILE="${BFILE}"
fi

if [[ -n "${PFILE:-}" ]]; then
    PFILE="${PFILE%.pgen}"
    GENO_FLAGS=(--pfile "${PFILE}")
    GENO_DESC="pfile=${PFILE}"
else
    GENO_FLAGS=(--bfile "${BFILE}")
    GENO_DESC="bfile=${BFILE}"
fi

if [[ -z "${GRM_TILE_BUDGET}" ]]; then
    if [[ "${DATASET}" == "885k" ]]; then
        GRM_TILE_BUDGET=130
    elif [[ "${DATASET}" == "150k" ]]; then
        GRM_TILE_BUDGET=32
    else
        GRM_TILE_BUDGET=0
    fi
fi

if [[ -z "${GRM_CHUNKED_BUDGET}" ]]; then
    if [[ "${DATASET}" == "885k" ]]; then
        GRM_CHUNKED_BUDGET=64
    else
        GRM_CHUNKED_BUDGET=0
    fi
fi

if [[ -z "${MLMA_STREAM_BUDGET}" ]]; then
    if [[ "${DATASET}" == "885k" ]]; then
        if [[ -n "${PFILE:-}" ]]; then
            MLMA_STREAM_BUDGET=16
        else
            MLMA_STREAM_BUDGET=8
        fi
    else
        MLMA_STREAM_BUDGET=2
    fi
fi

if awk "BEGIN{exit !(${GRM_CHUNKED_BUDGET} > 0)}"; then
    GRM_IO_FLAGS=(--grm-chunked-budget "${GRM_CHUNKED_BUDGET}" --grm-read-mode "${GRM_READ_MODE}" --grm-read-threads "${GRM_READ_THREADS}")
    GRM_IO_DESC="--grm-chunked-budget ${GRM_CHUNKED_BUDGET}"
else
    GRM_IO_FLAGS=(--grm-fp16)
    GRM_IO_DESC="--grm-fp16"
fi

mkdir -p "${OUT_DIR}" "${WORK_DIR}"

echo "=== Euler GPU Benchmark Config ==="
echo "Host       : $(hostname 2>/dev/null || echo unknown)"
echo "Dataset    : ${DATASET} (${GENO_DESC}, pheno=${PHENO})"
echo "Mode/Stages: mode=${MODE}, stages=${STAGES}, threads=${THREADS}, pca_k=${PCA_K}, wb_k=${WB_K}, grm_tile_gb=${GRM_TILE_BUDGET}, grm_chunked_gb=${GRM_CHUNKED_BUDGET}, mlma_stream_gb=${MLMA_STREAM_BUDGET}"
echo "Binary     : ${BIN_PATH} (skip_build=${SKIP_BUILD})"
echo "Work/Out   : work=${WORK_DIR} | out=${OUT_DIR}"
if [[ "${DRY_RUN}" -eq 0 ]]; then
    lscpu 2>/dev/null | grep -E "Model name|CPU\(s\):" || true
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version --format=csv
    else
        echo "INFO: nvidia-smi not found on PATH"
    fi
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

if [[ "${SKIP_BUILD}" -eq 0 && "${DRY_RUN}" -eq 0 ]]; then
    if command -v module >/dev/null 2>&1; then
        if ! command -v nvcc >/dev/null 2>&1 && [[ -z "${CUDA_HOME:-}${CUDA_ROOT:-}" ]]; then
            module load cuda/13.0.2 >/dev/null 2>&1 || module load cuda >/dev/null 2>&1 || true
        fi
        cmake_meets_min || module load cmake >/dev/null 2>&1 || true
        if ! cxx_meets_min "${CXX:-g++}" && ! cxx_meets_min "clang++"; then
            module load gcc >/dev/null 2>&1 || true
        fi
    fi

    if ! cmake_meets_min; then
        echo "ERROR: CMake >= 4.5 is required (found: $(cmake --version 2>/dev/null | head -n1 || echo 'none'))." >&2
        exit 1
    fi

    CXX_CANDIDATE="${CXX:-}"
    if [[ -z "${CXX_CANDIDATE}" ]]; then
        for cand in g++ g++-16 clang++ aoc++; do
            if cxx_meets_min "${cand}"; then CXX_CANDIDATE="${cand}"; break; fi
        done
    elif ! cxx_meets_min "${CXX_CANDIDATE}"; then
        echo "ERROR: CXX=${CXX_CANDIDATE} does not meet CMakeLists.txt minimum (GCC>=16, Clang>=23, or AOCC>=6.0)." >&2
        exit 1
    fi
    [[ -n "${CXX_CANDIDATE}" ]] || { echo "ERROR: No supported C++23 compiler found." >&2; exit 1; }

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
        for p in "${_cpp_arr[@]}"; do [[ -n "${p}" && -d "${p}" ]] && _search_prefixes+=("${p}"); done
    fi

    if [[ -z "${GCTA_BLAS_LIBRARY:-}" ]]; then
        for p in "${_search_prefixes[@]}" /usr /usr/local; do
            case "${GCTA_BLAS_BACKEND}" in
                AOCL) [[ -f "${p}/lib/libblis-mt.so" ]] && { GCTA_BLAS_LIBRARY="${p}/lib/libblis-mt.so"; break; } ;;
                MKL)  [[ -f "${p}/lib/libmkl_rt.so"  ]] && { GCTA_BLAS_LIBRARY="${p}/lib/libmkl_rt.so"; break; } ;;
                OpenBLAS)
                    for libdir in lib lib64 lib/x86_64-linux-gnu; do
                        [[ -f "${p}/${libdir}/libopenblas.so" ]] && { GCTA_BLAS_LIBRARY="${p}/${libdir}/libopenblas.so"; break 2; }
                    done
                    ;;
            esac
        done
    fi

    if [[ -z "${GCTA_BLAS_INCLUDE_DIR:-}" ]]; then
        for p in "${_search_prefixes[@]}" /usr /usr/local; do
            case "${GCTA_BLAS_BACKEND}" in
                AOCL) [[ -f "${p}/include/blis.h" ]] && { GCTA_BLAS_INCLUDE_DIR="${p}/include"; break; } ;;
                MKL)  [[ -f "${p}/include/mkl.h"  ]] && { GCTA_BLAS_INCLUDE_DIR="${p}/include"; break; } ;;
                OpenBLAS)
                    for incdir in "${p}/include" "${p}/include/openblas" "${p}/include/x86_64-linux-gnu"; do
                        [[ -f "${incdir}/cblas.h" ]] && { GCTA_BLAS_INCLUDE_DIR="${incdir}"; break 2; }
                    done
                    ;;
            esac
        done
    fi

    if [[ -z "${GCTA_BLAS_LIBRARY:-}" || -z "${GCTA_BLAS_INCLUDE_DIR:-}" ]]; then
        echo "ERROR: Could not resolve BLAS paths for GCTA_BLAS_BACKEND=${GCTA_BLAS_BACKEND}." >&2
        exit 1
    fi

    if [[ -z "${Boost_DIR:-}" ]]; then
        for p in "${_search_prefixes[@]}"; do
            for bdir in "${p}"/lib/cmake/Boost-* "${p}"/lib64/cmake/Boost-*; do
                [[ -f "${bdir}/BoostConfig.cmake" ]] && { Boost_DIR="${bdir}"; break 2; }
            done
        done
    fi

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
        CMAKE_EXTRA+=("-DCUDA_TOOLKIT_ROOT_DIR=$(dirname "$(dirname "$(command -v nvcc)")")")
    fi
    [[ -n "${GCTA_LAPACKE_LIBRARY:-}" ]] && CMAKE_EXTRA+=("-DGCTA_LAPACKE_LIBRARY=${GCTA_LAPACKE_LIBRARY}")
    [[ -n "${Boost_DIR:-}" ]]            && CMAKE_EXTRA+=("-DBoost_DIR=${Boost_DIR}")
    [[ -z "${CXX:-}" ]]                  && CMAKE_EXTRA+=("-DCMAKE_CXX_COMPILER=${CXX_CANDIDATE}")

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

if [[ "${DRY_RUN}" -eq 0 ]]; then
    [[ -x "${BIN_PATH}" ]] || { echo "ERROR: BIN_PATH is not executable: ${BIN_PATH}" >&2; exit 1; }
    if [[ "${MODE}" != "cpu" && -x "${TEST_BIN}" ]]; then
        echo "=== Running test_gpu_cublaslt ==="
        "${TEST_BIN}" --require-gpu
    elif [[ "${MODE}" != "cpu" ]]; then
        echo "INFO: test_gpu_cublaslt not present at ${TEST_BIN}; skipping standalone C++ kernel test."
    fi
    echo "=== Binary Version ==="
    "${BIN_PATH}" --version
fi

if [[ "${DATASET}" == "syn" && "${DRY_RUN}" -eq 0 ]]; then
    echo "=== Generating Synthetic PLINK BED Dataset (n=2500, m=10000) ==="
    python3 - "${BFILE}" <<'PY'
import random, sys
prefix = sys.argv[1]
n, m = 2500, 10000
rng = random.Random(2026)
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
            dos = (1 if rng.random() < p else 0) + (1 if rng.random() < p else 0)
            vals[i] = dos
            code = 0 if dos == 0 else (2 if dos == 1 else 3)
            buf[i >> 2] |= (code << (2 * (i & 3)))
        fbed.write(buf)
        fbim.write(f"{(j % 10) + 1}\trs{j+1}\t0\t{(j+1)*100}\tA\tG\n")
        if j in causal_beta:
            b, mu = causal_beta[j], 2.0 * p
            for i in range(n):
                poly[i] += (vals[i] - mu) * b
with open(prefix + ".fam", "w") as ffam, open(prefix + ".pheno", "w") as fph:
    for i in range(n):
        y = poly[i] + rng.gauss(0.0, 1.0)
        ffam.write(f"F{i+1}\tI{i+1}\t0\t0\t1\t{y:.6f}\n")
        fph.write(f"F{i+1}\tI{i+1}\t{y:.6f}\n")
PY
elif [[ "${DRY_RUN}" -eq 0 ]]; then
    if [[ -n "${PFILE:-}" ]]; then
        for ext in pgen pvar psam; do
            [[ -f "${PFILE}.${ext}" ]] || { echo "ERROR: Missing input file: ${PFILE}.${ext}" >&2; exit 1; }
        done
    else
        for ext in bed bim fam; do
            [[ -f "${BFILE}.${ext}" ]] || { echo "ERROR: Missing input file: ${BFILE}.${ext}" >&2; exit 1; }
        done
    fi
    [[ -f "${PHENO}" ]] || { echo "ERROR: Missing phenotype file: ${PHENO}" >&2; exit 1; }
fi

GPU_FLAGS=("--gpu")
[[ -n "${GPU_DEVICE}" ]] && GPU_FLAGS+=("--gpu-device" "${GPU_DEVICE}")
if awk "BEGIN{exit !(${GPU_VRAM_GB} > 0)}"; then
    GPU_FLAGS+=("--gpu-vram-gb" "${GPU_VRAM_GB}")
fi

TIME_BIN=""
TIME_HAS_FMT=0
if /usr/bin/time --version >/dev/null 2>&1; then
    TIME_BIN="/usr/bin/time"
    TIME_HAS_FMT=1
fi

TIMINGS_CSV="${OUT_DIR}/timings.csv"
echo "stage,variant,elapsed_s,max_rss_kb,log_file" > "${TIMINGS_CSV}"

run_timed() {
    local stage="$1"
    local variant="$2"
    shift 2
    local label="${stage}_${variant}"
    local log_file="${OUT_DIR}/${label}.log"
    local time_file="${WORK_DIR}/time_${label}.txt"

    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[DRY-RUN] ${label}: ${BIN_PATH} $*"
        return 0
    fi

    echo "--- [${label}] $(date '+%Y-%m-%d %H:%M:%S') ---"
    local t0 t1 dt rss_kb="NA"
    t0=$(python3 -c 'import time; print(f"{time.monotonic():.6f}")')
    if [[ "${TIME_HAS_FMT}" -eq 1 ]]; then
        "${TIME_BIN}" -f '%M' -o "${time_file}" "${BIN_PATH}" "$@" > "${log_file}" 2>&1
        rss_kb="$(tail -n 1 "${time_file}" | tr -d '[:space:]')"
    else
        "${BIN_PATH}" "$@" > "${log_file}" 2>&1
    fi
    t1=$(python3 -c 'import time; print(f"{time.monotonic():.6f}")')
    dt=$(python3 -c "print(f'{${t1} - ${t0}:.3f}')")
    echo "[TIME] ${label}: ${dt}s (max_rss_kb=${rss_kb}) -> ${log_file}"
    grep -E "GRM profile \(s\):|\[[a-z]+-profile\]" "${log_file}" | head -n 2 || true
    echo "${stage},${variant},${dt},${rss_kb},${log_file}" >> "${TIMINGS_CSV}"
}

VARIANTS=()
case "${MODE}" in
    ab)  VARIANTS=("cpu" "gpu") ;;
    gpu) VARIANTS=("gpu") ;;
    cpu) VARIANTS=("cpu") ;;
esac

set_stage_flags() {
    local v="$1"
    if [[ "${v}" == "gpu" ]]; then
        vflags=("${GPU_FLAGS[@]}" "--threads" "${THREADS}")
    else
        vflags=("--no-gpu" "--threads" "${THREADS}")
    fi
}

grm_prefix_for() {
    local v="$1"
    if [[ "${RUN_S1}" -eq 1 || -z "${PREBUILT_GRM}" ]]; then
        echo "${WORK_DIR}/grm_${v}"
    else
        echo "${PREBUILT_GRM}"
    fi
}

qcovar_path_for() {
    local v="$1"
    if [[ -n "${QCOVAR}" ]]; then
        echo "${QCOVAR}"
    else
        echo "${WORK_DIR}/qcovar_${v}_${QCOVAR_PCS}pc.eigenvec"
    fi
}

if [[ -z "${REF_DIR}" && "${DATASET}" == "150k" && "${USE_QCOVAR}" -eq 1 ]]; then
    for cand_ref in "${SUBMIT_DIR}/s234_euler192_22351375" "${REPO_DIR}/s234_euler192_22351375"; do
        if [[ -d "${cand_ref}" ]]; then
            REF_DIR="${cand_ref}"
            break
        fi
    done
fi

if [[ "${RUN_S1}" -eq 1 ]]; then
    echo "=== Stage 1: GRM make (--fast --grm-fp16) ==="
    for v in "${VARIANTS[@]}"; do
        set_stage_flags "${v}"
        s1_args=("${vflags[@]}" grm make "${GENO_FLAGS[@]}" --fast --grm-profile --out "$(grm_prefix_for "${v}")")
        if [[ "${GRM_TILE_BUDGET}" != "0" ]]; then
            s1_args+=(--GRM-tile-budget "${GRM_TILE_BUDGET}")
        fi
        run_timed "Stage1" "${v}" "${s1_args[@]}"
    done
fi

if [[ "${RUN_S2}" -eq 1 ]]; then
    echo "=== Stage 2: PCA (${GRM_IO_DESC} --fast --pcs ${PCA_K}) ==="
    for v in "${VARIANTS[@]}"; do
        set_stage_flags "${v}"
        pca_out="${WORK_DIR}/pca_${v}"
        s2_args=("${vflags[@]}" pca --grm "$(grm_prefix_for "${v}")" "${GRM_IO_FLAGS[@]}" --fast --pcs "${PCA_K}"
            --eigenvec-format both --seed "${SEED}" --pca-profile --out "${pca_out}")
        if [[ "${v}" == "gpu" ]]; then
            s2_args+=(--pca-matvec-mode tiled)
        fi
        run_timed "Stage2" "${v}" "${s2_args[@]}"
        if [[ "${DRY_RUN}" -eq 0 && -f "${pca_out}.eigenval" ]]; then
            cp "${pca_out}.eigenval" "${OUT_DIR}/pca_${v}.eigenval"
        fi
        if [[ "${DRY_RUN}" -eq 0 && "${USE_QCOVAR}" -eq 1 && -z "${QCOVAR}" && -f "${pca_out}.eigenvec" ]]; then
            qout="$(qcovar_path_for "${v}")"
            awk -v nc="$((2 + QCOVAR_PCS))" 'BEGIN{OFS="\t"} {n=(NF<nc?NF:nc); for(i=1;i<=n;++i) printf "%s%s",$i,(i<n?OFS:ORS)}' \
                "${pca_out}.eigenvec" > "${qout}"
        fi
    done
fi

if [[ "${RUN_S3}" -eq 1 ]]; then
    echo "=== Stage 3: REML (Woodbury .grm.f16 [${GRM_IO_DESC}], K=${WB_K}, qcovar=${USE_QCOVAR}) ==="
    for v in "${VARIANTS[@]}"; do
        set_stage_flags "${v}"
        reml_out="${WORK_DIR}/reml_${v}"
        s3_args=(reml "${GENO_FLAGS[@]}" --grm "$(grm_prefix_for "${v}")" "${GRM_IO_FLAGS[@]}"
            --pheno "${PHENO}" --fast --woodbury-basis "${WB_K}"
            --seed "${SEED}" --reml-profile --out "${reml_out}")
        if [[ "${USE_QCOVAR}" -eq 1 ]]; then
            qc="$(qcovar_path_for "${v}")"
            [[ "${DRY_RUN}" -eq 1 || -f "${qc}" ]] || { echo "ERROR: --qcovar file missing: ${qc} (run Stage 2 or pass QCOVAR=...)" >&2; exit 1; }
            s3_args+=(--qcovar "${qc}")
        fi
        run_timed "Stage3" "${v}" "${vflags[@]}" "${s3_args[@]}"
        [[ "${DRY_RUN}" -eq 0 && -f "${reml_out}.hsq" ]] && cp "${reml_out}.hsq" "${OUT_DIR}/reml_${v}.hsq"
    done
fi

if [[ "${RUN_S4}" -eq 1 ]]; then
    echo "=== Stage 4: MLMA (--fast, stream-budget=${MLMA_STREAM_BUDGET}G, qcovar=${USE_QCOVAR}) ==="
    for v in "${VARIANTS[@]}"; do
        set_stage_flags "${v}"
        mlma_out="${WORK_DIR}/mlma_${v}"
        s4_args=(mlma "${GENO_FLAGS[@]}" --load-reml "${WORK_DIR}/reml_${v}.reml"
            --pheno "${PHENO}" --stream-budget "${MLMA_STREAM_BUDGET}"
            --fast --mlma-profile --out "${mlma_out}")
        if [[ "${USE_QCOVAR}" -eq 1 ]]; then
            qc="$(qcovar_path_for "${v}")"
            [[ "${DRY_RUN}" -eq 1 || -f "${qc}" ]] || { echo "ERROR: --qcovar file missing: ${qc} (run Stage 2 or pass QCOVAR=...)" >&2; exit 1; }
            s4_args+=(--qcovar "${qc}")
        fi
        run_timed "Stage4" "${v}" "${vflags[@]}" "${s4_args[@]}"
    done
fi

if [[ "${RUN_S34}" -eq 1 ]]; then
    echo "=== Stage 3+4 In-Memory: REML + MLMA (.grm.f16 [${GRM_IO_DESC}], K=${WB_K}, stream-budget=${MLMA_STREAM_BUDGET}G, qcovar=${USE_QCOVAR}) ==="
    for v in "${VARIANTS[@]}"; do
        set_stage_flags "${v}"
        mlma_out="${WORK_DIR}/mlma_${v}"
        s34_args=(mlma "${GENO_FLAGS[@]}" --grm "$(grm_prefix_for "${v}")" "${GRM_IO_FLAGS[@]}"
            --pheno "${PHENO}" --stream-budget "${MLMA_STREAM_BUDGET}"
            --fast --woodbury-basis "${WB_K}" --seed "${SEED}"
            --reml-profile --mlma-profile --out "${mlma_out}")
        if [[ "${USE_QCOVAR}" -eq 1 ]]; then
            qc="$(qcovar_path_for "${v}")"
            [[ "${DRY_RUN}" -eq 1 || -f "${qc}" ]] || { echo "ERROR: --qcovar file missing: ${qc} (run Stage 2 or pass QCOVAR=...)" >&2; exit 1; }
            s34_args+=(--qcovar "${qc}")
        fi
        run_timed "Stage34" "${v}" "${vflags[@]}" "${s34_args[@]}"
        if [[ "${DRY_RUN}" -eq 0 && -f "${mlma_out}.hsq" ]]; then
            cp "${mlma_out}.hsq" "${OUT_DIR}/reml_${v}.hsq"
            cp "${mlma_out}.hsq" "${WORK_DIR}/reml_${v}.hsq"
        fi
    done
fi

RUN_S3_ANY=$((RUN_S3 || RUN_S34))
RUN_S4_ANY=$((RUN_S4 || RUN_S34))

if [[ "${MODE}" == "ab" && "${DRY_RUN}" -eq 0 ]]; then
    echo "=== Numerical Parity Summary (GPU vs CPU) ==="
    python3 - "${WORK_DIR}" "${RUN_S1}" "${RUN_S2}" "${RUN_S3_ANY}" "${RUN_S4_ANY}" <<'PY'
import math, os, sys

work, r1, r2, r3, r4 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])

if r1:
    pc, pg = os.path.join(work, "grm_cpu.grm.f16"), os.path.join(work, "grm_gpu.grm.f16")
    with open(pc, "rb") as fc, open(pg, "rb") as fg:
        bc, bg = fc.read(), fg.read()
    assert len(bc) == len(bg), f"grm.f16 size mismatch {len(bc)} vs {len(bg)}"
    diffs = sum(1 for a, b in zip(bc, bg) if a != b)
    print(f"Stage 1 (.grm.f16): total_bytes={len(bc)}, differing_bytes={diffs}")

if r2:
    vc = [float(x) for x in open(os.path.join(work, "pca_cpu.eigenval")) if x.strip()]
    vg = [float(x) for x in open(os.path.join(work, "pca_gpu.eigenval")) if x.strip()]
    assert len(vc) == len(vg) and vc, f"eigenval count mismatch {len(vc)} vs {len(vg)}"
    max_rel = max(abs(a - b) / max(1e-12, abs(a)) for a, b in zip(vc, vg))
    top_rel = max(abs(a - b) / max(1e-12, abs(a)) for a, b in zip(vc[:10], vg[:10]))
    print(f"Stage 2 (.eigenval): top={vc[0]:.6f} vs {vg[0]:.6f}, top10_max_rel_diff={top_rel:.3e}, all_max_rel_diff={max_rel:.3e}")
    assert top_rel < 1e-2, f"Stage 2 top-10 eigenval mismatch too large: {top_rel}"

if r3:
    def read_hsq(p):
        d = {}
        with open(p) as f:
            _ = f.readline()
            for line in f:
                t = line.strip().split()
                if len(t) >= 2:
                    try: d[t[0]] = float(t[1])
                    except ValueError: pass
        return d
    hc, hg = read_hsq(os.path.join(work, "reml_cpu.hsq")), read_hsq(os.path.join(work, "reml_gpu.hsq"))
    for k in ("V(G)", "V(e)", "Vp"):
        if k in hc and k in hg:
            rel = abs(hc[k] - hg[k]) / max(1e-12, abs(hc[k]))
            print(f"Stage 3 (.hsq {k}): cpu={hc[k]:.6g}, gpu={hg[k]:.6g}, rel_diff={rel:.3e}")
            assert rel < 1e-2, f"Stage 3 {k} mismatch too large: {rel}"

if r4:
    def read_p(p):
        res = []
        with open(p) as f:
            hdr = f.readline().strip().split()
            p_idx = hdr.index("p") if "p" in hdr else len(hdr) - 1
            for line in f:
                toks = line.strip().split()
                if toks:
                    try: res.append(float(toks[p_idx]))
                    except ValueError: res.append(float("nan"))
        return res
    pc = read_p(os.path.join(work, "mlma_cpu.mlma"))
    pg = read_p(os.path.join(work, "mlma_gpu.mlma"))
    assert len(pc) == len(pg) and pc, f"mlma row count mismatch {len(pc)} vs {len(pg)}"
    max_log_diff = max(
        (abs(-math.log10(a) - (-math.log10(b)))
         for a, b in zip(pc, pg)
         if not (math.isnan(a) or math.isnan(b) or a <= 0 or b <= 0)),
        default=0.0,
    )
    print(f"Stage 4 (.mlma): snps={len(pc)}, max_abs_neglog10p_diff={max_log_diff:.3e}")
    assert max_log_diff < 5e-2, f"Stage 4 MLMA -log10(p) mismatch too large: {max_log_diff}"
PY
fi

if [[ -n "${REF_DIR}" && -d "${REF_DIR}" && "${DRY_RUN}" -eq 0 ]]; then
    _ref_var="${VARIANTS[0]}"
    [[ "${MODE}" == "ab" ]] && _ref_var="gpu"
    echo "=== Reference Parity Check (${_ref_var} vs ${REF_DIR}) ==="
    python3 - "${WORK_DIR}" "${_ref_var}" "${REF_DIR}" "${RUN_S2}" "${RUN_S3_ANY}" "${RUN_S4_ANY}" <<'PY'
import math, os, sys

work, var, ref_dir, r2, r3, r4 = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])

ref_pca = os.path.join(ref_dir, "ref_pca.eigenval")
if r2 and os.path.exists(ref_pca):
    vr = [float(x) for x in open(ref_pca) if x.strip()]
    vg = [float(x) for x in open(os.path.join(work, f"pca_{var}.eigenval")) if x.strip()]
    k = min(len(vr), len(vg))
    top_rel = max(abs(vr[i] - vg[i]) / max(1e-12, abs(vr[i])) for i in range(k))
    print(f"Ref Stage 2 (.eigenval top-{k}): ref[0]={vr[0]:.6f}, {var}[0]={vg[0]:.6f}, max_rel_diff={top_rel:.3e}")
    assert top_rel < 1e-2, f"Ref Stage 2 mismatch too large: {top_rel}"

ref_hsq = os.path.join(ref_dir, "ref_reml.hsq")
if r3 and os.path.exists(ref_hsq):
    def read_hsq(p):
        d = {}
        with open(p) as f:
            _ = f.readline()
            for line in f:
                t = line.strip().split()
                if len(t) >= 2:
                    try: d[t[0]] = float(t[1])
                    except ValueError: pass
        return d
    hr, hg = read_hsq(ref_hsq), read_hsq(os.path.join(work, f"reml_{var}.hsq"))
    for k in ("V(G)", "V(e)", "Vp", "logL"):
        if k in hr and k in hg:
            rel = abs(hr[k] - hg[k]) / max(1e-12, abs(hr[k]))
            print(f"Ref Stage 3 (.hsq {k}): ref={hr[k]:.6g}, {var}={hg[k]:.6g}, rel_diff={rel:.3e}")
            assert rel < 1e-2, f"Ref Stage 3 {k} mismatch too large: {rel}"

ref_mlma = os.path.join(ref_dir, "ref_mlma.sample")
mlma_out = os.path.join(work, f"mlma_{var}.mlma")
if r4 and os.path.exists(ref_mlma) and os.path.exists(mlma_out):
    want = {}
    with open(ref_mlma) as f:
        for line in f:
            if line.startswith("#") or line.startswith("Chr"): continue
            t = line.strip().split()
            if len(t) >= 10:
                try: want[int(t[0])] = float(t[-1])
                except ValueError: pass
    got = {}
    with open(mlma_out) as f:
        hdr = f.readline().strip().split()
        p_idx = hdr.index("p") if "p" in hdr else len(hdr) - 1
        for idx, line in enumerate(f):
            if idx in want:
                t = line.strip().split()
                if t:
                    try: got[idx] = float(t[p_idx])
                    except ValueError: pass
    max_log_diff = max(
        (abs(-math.log10(want[i]) - (-math.log10(got[i])))
         for i in want if i in got and want[i] > 0 and got[i] > 0),
        default=0.0,
    )
    print(f"Ref Stage 4 (.mlma sample={len(got)}/{len(want)}): max_abs_neglog10p_diff={max_log_diff:.3e}")
    assert max_log_diff < 5e-2, f"Ref Stage 4 MLMA -log10(p) mismatch too large: {max_log_diff}"
PY
fi

echo "=== Complete (timings: ${TIMINGS_CSV}) ==="
