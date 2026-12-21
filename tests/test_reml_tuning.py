#!/usr/bin/env python3
"""Regression suite for Track C (FP16 symm_large_k, blocked Gram/rSVD, zero-Uk streaming TREF reuse, and --reml-* dev flags).

Usage:
    python3 tests/test_reml_tuning.py [NEW_BIN] [REF_BIN] [BED_DIR] [WORK_DIR]
"""

import os
import shutil
import subprocess
import sys
import tempfile

NEW_BIN = sys.argv[1] if len(sys.argv) > 1 else os.path.join("build", "GCTAg")
REF_BIN = (
    sys.argv[2]
    if len(sys.argv) > 2
    else "/Users/alleonard/.gemini/antigravity/brain/6adc595f-11cf-4f9c-998c-6140ad1f3429/scratch/GCTAg_77cbefc"
)
BED_DIR = (
    sys.argv[3]
    if len(sys.argv) > 3
    else "/Users/alleonard/.gemini/antigravity/brain/6adc595f-11cf-4f9c-998c-6140ad1f3429/scratch/bed_data"
)
USER_WORK = sys.argv[4] if len(sys.argv) > 4 else ""

HIDDEN_REML_FLAGS = [
    "--reml-profile",
    "--reml-matvec-band-rows",
    "--reml-matvec-col-chunk",
    "--reml-qr-power-passes",
    "--reml-eigh-fp32",
    "--reml-eigh-threads",
    "--reml-io-slot-mb",
    "--reml-reuse-stream",
    "--reml-woodbury-solver",
    "--reml-qr-mode",
    "--reml-svd-filter",
]

PROFILE_KEYS = [
    "grm_load_s",
    "sketch_fill_s",
    "sketch_matvec_s",
    "power_qr_s",
    "power_matvec_s",
    "final_qr_s",
    "rr_matvec_s",
    "gram_s",
    "eigh_s",
    "rotate_s",
    "ai_reml_s",
    "wk_factor_s",
    "save_s",
    "total_s",
    "matvec_unpack_s",
    "matvec_gemm_s",
    "matvec_tiles",
    "matvec_gemm_calls",
    "qr_calls",
    "qr_passes",
    "qr_shifted",
    "qr_householder",
    "reuse_stream",
    "wb_solver",
]


def run_cmd(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode, proc.stdout + "\n" + proc.stderr


def must_run(cmd, desc):
    rc, out = run_cmd(cmd)
    if rc != 0:
        raise AssertionError(f"{desc} failed (rc={rc}):\n{' '.join(cmd)}\n{out}")
    return out


def parse_hsq(path):
    vals = {}
    with open(path) as f:
        header = f.readline()
        assert header.startswith("Source"), f"Unexpected .hsq header in {path}: {header!r}"
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                vals[parts[0]] = float(parts[1]) if parts[0] not in ("reml_iterations", "n") else int(parts[1])
    return vals


def compare_hsq(name, path_a, path_b, rel_tol=1e-4, abs_tol=1e-5):
    ha = parse_hsq(path_a)
    hb = parse_hsq(path_b)
    assert ha["n"] == hb["n"], f"{name}: n mismatch {ha['n']} vs {hb['n']}"
    for key in ("V(G)", "V(e)", "Vp", "V(G)/Vp", "logL"):
        assert key in ha and key in hb, f"{name}: missing {key} in .hsq ({path_a} vs {path_b})"
        va, vb = ha[key], hb[key]
        diff = abs(va - vb)
        lim = max(abs_tol, rel_tol * max(abs(va), abs(vb)))
        assert diff <= lim, (
            f"{name}: {key} mismatch {va} vs {vb} (diff={diff:.3e} > lim={lim:.3e})"
        )


def parse_mlma(path):
    rows = []
    with open(path) as f:
        header = f.readline().strip().split()
        for line in f:
            parts = line.strip().split()
            if parts:
                rows.append(parts)
    return header, rows


def compare_mlma(name, path_a, path_b, rel_tol=1e-4, abs_tol=1e-6):
    h_a, r_a = parse_mlma(path_a)
    h_b, r_b = parse_mlma(path_b)
    assert h_a == h_b, f"{name}: header mismatch {h_a} vs {h_b}"
    assert len(r_a) == len(r_b), f"{name}: row count mismatch {len(r_a)} vs {len(r_b)}"
    for i, (ra, rb) in enumerate(zip(r_a, r_b)):
        assert ra[:5] == rb[:5], f"{name}: row {i} ID/meta mismatch: {ra[:5]} vs {rb[:5]}"
        for col in range(5, len(ra)):
            va, vb = ra[col], rb[col]
            if va.lower() in ("nan", "na") or vb.lower() in ("nan", "na"):
                assert va.lower() == vb.lower(), f"{name}: row {i} col {col} NaN/NA mismatch: {va} vs {vb}"
                continue
            fa, fb = float(va), float(vb)
            diff = abs(fa - fb)
            lim = max(abs_tol, rel_tol * max(abs(fa), abs(fb)))
            assert diff <= lim, (
                f"{name}: row {i} ({ra[1]}) col {h_a[col]} mismatch: {fa} vs {fb} "
                f"(diff={diff:.3e} > lim={lim:.3e})"
            )


def read_reml_magic(path):
    with open(path, "rb") as f:
        return f.read(4)


def extract_reml_profile(out):
    for line in out.splitlines():
        if "[reml-profile]" in line:
            kv = {}
            for tok in line.split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv[k] = v
            missing = [k for k in PROFILE_KEYS if k not in kv]
            assert not missing, f"Missing keys in [reml-profile]: {missing}\nLine: {line}"
            return kv
    raise AssertionError(f"Missing [reml-profile] line in output:\n{out}")


def main():
    if not os.path.isfile(NEW_BIN):
        raise SystemExit(f"NEW_BIN not found: {NEW_BIN}")
    has_ref = os.path.isfile(REF_BIN)
    for req in ("syn.bed", "syn.bim", "syn.fam", "syn.phen", "syn_w.phen", "test.bed", "test.bim", "test.fam", "test.phen"):
        p = os.path.join(BED_DIR, req)
        if not os.path.isfile(p):
            raise SystemExit(f"Missing BED input: {p}")

    tmp_ctx = None
    if USER_WORK:
        work = USER_WORK
        os.makedirs(work, exist_ok=True)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="gcta_test_reml_tuning_")
        work = tmp_ctx.name

    try:
        # 1. Hidden --reml-* flags must stay omitted from --help
        for subcmd in ("reml", "mlma"):
            help_out = must_run([NEW_BIN, subcmd, "--help"], f"{subcmd} --help")
            for hf in HIDDEN_REML_FLAGS:
                assert hf not in help_out, f"Hidden flag {hf} leaked into `{subcmd} --help`"
        print("  PASS hidden_reml_flags_omitted_from_help")

        syn_bfile = os.path.join(BED_DIR, "syn")
        test_bfile = os.path.join(BED_DIR, "test")

        syn_grm = os.path.join(work, "syn_grm")
        must_run(
            [NEW_BIN, "grm", "make", "--bfile", syn_bfile, "--fast", "--threads", "4", "--out", syn_grm],
            "grm make syn",
        )
        test_grm = os.path.join(work, "test_grm")
        must_run(
            [NEW_BIN, "grm", "make", "--bfile", test_bfile, "--fast", "--threads", "4", "--out", test_grm],
            "grm make test",
        )

        # 2. Fixed-k FP16 REML parity + [reml-profile] + downstream MLMA TUN3 load
        c4_syn_k60 = os.path.join(work, "c4_syn_k60")
        log_k60 = must_run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", syn_bfile + ".phen",
                "--grm", syn_grm,
                "--fast",
                "--woodbury-basis", "60",
                "--seed", "7",
                "--threads", "4",
                "--reml-profile",
                "--out", c4_syn_k60,
            ],
            "reml syn k60 new",
        )
        kv_k60 = extract_reml_profile(log_k60)
        assert int(kv_k60["matvec_tiles"]) > 0, kv_k60
        assert int(kv_k60["matvec_gemm_calls"]) > 0, kv_k60
        assert int(kv_k60["qr_calls"]) > 0, kv_k60
        assert int(kv_k60["reuse_stream"]) == 0, kv_k60
        assert float(kv_k60["total_s"]) > 0.0, kv_k60
        assert read_reml_magic(c4_syn_k60 + ".reml") == b"TUN3"

        if has_ref:
            ref_syn_k60 = os.path.join(work, "ref_syn_k60")
            must_run(
                [
                    REF_BIN, "reml",
                    "--fam", syn_bfile + ".fam",
                    "--pheno", syn_bfile + ".phen",
                    "--grm", syn_grm,
                    "--fast",
                    "--woodbury-basis", "60",
                    "--seed", "7",
                    "--threads", "4",
                    "--out", ref_syn_k60,
                ],
                "reml syn k60 ref",
            )
            compare_hsq("syn_k60_vs_ref", c4_syn_k60 + ".hsq", ref_syn_k60 + ".hsq", rel_tol=1e-4, abs_tol=1e-5)

            c4_mlma_k60 = os.path.join(work, "c4_mlma_k60")
            ref_mlma_k60 = os.path.join(work, "ref_mlma_k60")
            must_run(
                [
                    NEW_BIN, "mlma",
                    "--bfile", syn_bfile,
                    "--pheno", syn_bfile + ".phen",
                    "--load-reml", c4_syn_k60 + ".reml",
                    "--fast-mlma", "2slice",
                    "--threads", "4",
                    "--out", c4_mlma_k60,
                ],
                "mlma load c4 syn k60",
            )
            must_run(
                [
                    REF_BIN, "mlma",
                    "--bfile", syn_bfile,
                    "--pheno", syn_bfile + ".phen",
                    "--load-reml", ref_syn_k60 + ".reml",
                    "--fast-mlma", "2slice",
                    "--threads", "4",
                    "--out", ref_mlma_k60,
                ],
                "mlma load ref syn k60",
            )
            compare_mlma("syn_k60_mlma_vs_ref", c4_mlma_k60 + ".mlma", ref_mlma_k60 + ".mlma", rel_tol=1e-4, abs_tol=1e-6)
        print("  PASS reml_fp16_fixed_k_parity_and_profile")

        # 3. Strip tuning, QR power pass tuning, blocked Gram (k=600 >= 512), and fp32 eigendecomp
        ref_test_k600 = os.path.join(work, "ref_test_k600")
        c4_test_def = os.path.join(work, "c4_test_k600_def")
        c4_test_p1 = os.path.join(work, "c4_test_k600_p1")
        c4_test_p2 = os.path.join(work, "c4_test_k600_p2")
        c4_test_fp32 = os.path.join(work, "c4_test_k600_fp32")

        log_test_def = must_run(
            [
                NEW_BIN, "reml",
                "--fam", test_bfile + ".fam",
                "--pheno", test_bfile + ".phen",
                "--grm", test_grm,
                "--fast",
                "--woodbury-basis", "600",
                "--seed", "7",
                "--threads", "4",
                "--reml-profile",
                "--out", c4_test_def,
            ],
            "reml test k600 default",
        )
        kv_test_def = extract_reml_profile(log_test_def)
        assert int(kv_test_def["matvec_tiles"]) > 0 and int(kv_test_def["matvec_gemm_calls"]) > 0, kv_test_def

        log_p1 = must_run(
            [
                NEW_BIN, "reml",
                "--fam", test_bfile + ".fam",
                "--pheno", test_bfile + ".phen",
                "--grm", test_grm,
                "--fast",
                "--woodbury-basis", "600",
                "--seed", "7",
                "--threads", "4",
                "--reml-matvec-band-rows", "128",
                "--reml-matvec-col-chunk", "128",
                "--reml-qr-power-passes", "1",
                "--reml-eigh-threads", "2",
                "--reml-io-slot-mb", "1",
                "--reml-profile",
                "--out", c4_test_p1,
            ],
            "reml test k600 strip+p1",
        )
        kv_p1 = extract_reml_profile(log_p1)

        log_p2 = must_run(
            [
                NEW_BIN, "reml",
                "--fam", test_bfile + ".fam",
                "--pheno", test_bfile + ".phen",
                "--grm", test_grm,
                "--fast",
                "--woodbury-basis", "600",
                "--seed", "7",
                "--threads", "4",
                "--reml-matvec-band-rows", "128",
                "--reml-matvec-col-chunk", "128",
                "--reml-qr-power-passes", "2",
                "--reml-eigh-threads", "2",
                "--reml-io-slot-mb", "1",
                "--reml-profile",
                "--out", c4_test_p2,
            ],
            "reml test k600 strip+p2",
        )
        kv_p2 = extract_reml_profile(log_p2)
        assert int(kv_p1["qr_passes"]) < int(kv_p2["qr_passes"]), (
            f"Expected qr_passes(1) < qr_passes(2), got {kv_p1['qr_passes']} vs {kv_p2['qr_passes']}"
        )

        log_fp32 = must_run(
            [
                NEW_BIN, "reml",
                "--fam", test_bfile + ".fam",
                "--pheno", test_bfile + ".phen",
                "--grm", test_grm,
                "--fast",
                "--woodbury-basis", "600",
                "--seed", "7",
                "--threads", "4",
                "--reml-eigh-fp32",
                "--reml-eigh-threads", "2",
                "--reml-profile",
                "--out", c4_test_fp32,
            ],
            "reml test k600 eigh fp32",
        )
        extract_reml_profile(log_fp32)

        compare_hsq("test_k600_def_vs_p1", c4_test_def + ".hsq", c4_test_p1 + ".hsq", rel_tol=1e-4, abs_tol=1e-5)
        compare_hsq("test_k600_def_vs_p2", c4_test_def + ".hsq", c4_test_p2 + ".hsq", rel_tol=1e-4, abs_tol=1e-5)
        compare_hsq("test_k600_def_vs_fp32", c4_test_def + ".hsq", c4_test_fp32 + ".hsq", rel_tol=2e-4, abs_tol=2e-5)

        if has_ref:
            must_run(
                [
                    REF_BIN, "reml",
                    "--fam", test_bfile + ".fam",
                    "--pheno", test_bfile + ".phen",
                    "--grm", test_grm,
                    "--fast",
                    "--woodbury-basis", "600",
                    "--seed", "7",
                    "--threads", "4",
                    "--out", ref_test_k600,
                ],
                "reml test k600 ref",
            )
            compare_hsq("test_k600_def_vs_ref", c4_test_def + ".hsq", ref_test_k600 + ".hsq", rel_tol=1e-4, abs_tol=1e-5)
            compare_hsq("test_k600_p1_vs_ref", c4_test_p1 + ".hsq", ref_test_k600 + ".hsq", rel_tol=1e-4, abs_tol=1e-5)
            compare_hsq("test_k600_fp32_vs_ref", c4_test_fp32 + ".hsq", ref_test_k600 + ".hsq", rel_tol=2e-4, abs_tol=2e-5)
        print("  PASS reml_strip_tuning_qr_passes_and_eigh_fp32")

        # 4. Adaptive EIG expansion parity (low mass target so syn triggers expansion and converges within k_max)
        c4_eig = os.path.join(work, "c4_eig")
        log_eig = must_run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", syn_bfile + ".phen",
                "--grm", syn_grm,
                "--fast",
                "--woodbury-basis", "EIG",
                "--woodbury-eig-mass", "0.15",
                "--woodbury-range", "30", "200",
                "--seed", "7",
                "--threads", "4",
                "--reml-profile",
                "--out", c4_eig,
            ],
            "reml syn EIG new",
        )
        assert "locked expansion" in log_eig, f"Expected locked expansion in log:\n{log_eig}"
        kv_eig = extract_reml_profile(log_eig)
        assert int(kv_eig["matvec_tiles"]) > 0, kv_eig
        if has_ref:
            ref_eig = os.path.join(work, "ref_eig")
            must_run(
                [
                    REF_BIN, "reml",
                    "--fam", syn_bfile + ".fam",
                    "--pheno", syn_bfile + ".phen",
                    "--grm", syn_grm,
                    "--fast",
                    "--woodbury-basis", "EIG",
                    "--woodbury-eig-mass", "0.15",
                    "--woodbury-range", "30", "200",
                    "--seed", "7",
                    "--threads", "4",
                    "--out", ref_eig,
                ],
                "reml syn EIG ref",
            )
            compare_hsq("syn_eig_vs_ref", c4_eig + ".hsq", ref_eig + ".hsq", rel_tol=1e-4, abs_tol=1e-5)
        print("  PASS reml_adaptive_eig_expansion")

        # 5. Zero-Uk streaming TREF reuse + covariates + weighted phenotypes + downstream MLMA
        pca_pfx = os.path.join(work, "syn_pca")
        must_run(
            [
                NEW_BIN, "pca",
                "--grm", syn_grm,
                "--pcs", "6",
                "--eigenvec-format", "both",
                "--seed", "7",
                "--threads", "4",
                "--out", pca_pfx,
            ],
            "pca syn 6pcs",
        )
        qcovar_path = pca_pfx + ".eigenvec"
        assert os.path.isfile(qcovar_path), f"Missing {qcovar_path}"

        c4_base_qcov = os.path.join(work, "c4_base_qcov")
        must_run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", syn_bfile + ".phen",
                "--qcovar", qcovar_path,
                "--grm", syn_grm,
                "--fast",
                "--woodbury-basis", "80",
                "--seed", "7",
                "--threads", "4",
                "--out", c4_base_qcov,
            ],
            "reml base qcov new",
        )
        assert read_reml_magic(c4_base_qcov + ".reml") == b"TUN3"

        reuse_on = os.path.join(work, "c4_reuse_on")
        log_ron = must_run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", os.path.join(BED_DIR, "syn_w.phen"),
                "--weighted-phenotypes",
                "--qcovar", qcovar_path,
                "--woodbury-reuse", c4_base_qcov + ".reml",
                "--reml-reuse-stream", "on",
                "--reml-io-slot-mb", "1",
                "--reml-profile",
                "--threads", "4",
                "--out", reuse_on,
            ],
            "reml reuse stream on",
        )
        kv_ron = extract_reml_profile(log_ron)
        assert int(kv_ron["reuse_stream"]) == 1, kv_ron
        assert read_reml_magic(reuse_on + ".reml") == b"TREF"

        reuse_off = os.path.join(work, "c4_reuse_off")
        log_roff = must_run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", os.path.join(BED_DIR, "syn_w.phen"),
                "--weighted-phenotypes",
                "--qcovar", qcovar_path,
                "--woodbury-reuse", c4_base_qcov + ".reml",
                "--reml-reuse-stream", "off",
                "--reml-profile",
                "--threads", "4",
                "--out", reuse_off,
            ],
            "reml reuse stream off",
        )
        kv_roff = extract_reml_profile(log_roff)
        assert int(kv_roff["reuse_stream"]) == 0, kv_roff
        assert read_reml_magic(reuse_off + ".reml") == b"TREF"
        compare_hsq("reuse_stream_on_vs_off", reuse_on + ".hsq", reuse_off + ".hsq", rel_tol=1e-5, abs_tol=1e-6)

        reuse_standalone = os.path.join(work, "c4_reuse_standalone")
        log_rsa = must_run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", os.path.join(BED_DIR, "syn_w.phen"),
                "--weighted-phenotypes",
                "--qcovar", qcovar_path,
                "--woodbury-reuse", c4_base_qcov + ".reml",
                "--reml-standalone",
                "--reml-reuse-stream", "on",
                "--reml-profile",
                "--threads", "4",
                "--out", reuse_standalone,
            ],
            "reml reuse standalone",
        )
        kv_rsa = extract_reml_profile(log_rsa)
        assert int(kv_rsa["reuse_stream"]) == 0, kv_rsa
        assert read_reml_magic(reuse_standalone + ".reml") == b"TUN3"
        compare_hsq("reuse_standalone_vs_off", reuse_standalone + ".hsq", reuse_off + ".hsq", rel_tol=1e-5, abs_tol=1e-6)

        mlma_ron = os.path.join(work, "c4_mlma_reuse_on")
        mlma_roff = os.path.join(work, "c4_mlma_reuse_off")
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", syn_bfile,
                "--pheno", os.path.join(BED_DIR, "syn_w.phen"),
                "--weighted-phenotypes",
                "--qcovar", qcovar_path,
                "--load-reml", reuse_on + ".reml",
                "--fast-mlma", "2slice",
                "--threads", "4",
                "--out", mlma_ron,
            ],
            "mlma from streaming TREF",
        )
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", syn_bfile,
                "--pheno", os.path.join(BED_DIR, "syn_w.phen"),
                "--weighted-phenotypes",
                "--qcovar", qcovar_path,
                "--load-reml", reuse_off + ".reml",
                "--fast-mlma", "2slice",
                "--threads", "4",
                "--out", mlma_roff,
            ],
            "mlma from standard TREF",
        )
        compare_mlma("reuse_on_vs_off_mlma", mlma_ron + ".mlma", mlma_roff + ".mlma", rel_tol=1e-5, abs_tol=2e-6)

        if has_ref:
            ref_base_qcov = os.path.join(work, "ref_base_qcov")
            must_run(
                [
                    REF_BIN, "reml",
                    "--fam", syn_bfile + ".fam",
                    "--pheno", syn_bfile + ".phen",
                    "--qcovar", qcovar_path,
                    "--grm", syn_grm,
                    "--fast",
                    "--woodbury-basis", "80",
                    "--seed", "7",
                    "--threads", "4",
                    "--out", ref_base_qcov,
                ],
                "reml base qcov ref",
            )
            ref_reuse = os.path.join(work, "ref_reuse")
            must_run(
                [
                    REF_BIN, "reml",
                    "--fam", syn_bfile + ".fam",
                    "--pheno", os.path.join(BED_DIR, "syn_w.phen"),
                    "--weighted-phenotypes",
                    "--qcovar", qcovar_path,
                    "--woodbury-reuse", ref_base_qcov + ".reml",
                    "--threads", "4",
                    "--out", ref_reuse,
                ],
                "reml reuse ref",
            )
            compare_hsq("reuse_on_vs_ref", reuse_on + ".hsq", ref_reuse + ".hsq", rel_tol=1e-4, abs_tol=1e-5)
            compare_hsq("reuse_standalone_vs_ref", reuse_standalone + ".hsq", ref_reuse + ".hsq", rel_tol=1e-4, abs_tol=1e-5)

            ref_mlma_reuse = os.path.join(work, "ref_mlma_reuse")
            must_run(
                [
                    REF_BIN, "mlma",
                    "--bfile", syn_bfile,
                    "--pheno", os.path.join(BED_DIR, "syn_w.phen"),
                    "--weighted-phenotypes",
                    "--qcovar", qcovar_path,
                    "--load-reml", ref_reuse + ".reml",
                    "--fast-mlma", "2slice",
                    "--threads", "4",
                    "--out", ref_mlma_reuse,
                ],
                "mlma from ref TREF",
            )
            compare_mlma("reuse_on_mlma_vs_ref", mlma_ron + ".mlma", ref_mlma_reuse + ".mlma", rel_tol=1e-4, abs_tol=1e-6)
        print("  PASS reml_reuse_zero_uk_streaming_tref")

        # 6. Option 4b: Unrotated Cholesky-Woodbury REML & Stage-4 MLMA parity
        # 6a. Exact full-subspace identity (k = n - 1 = 2002 on syn): k_ext == n - 1 for both solvers
        chol_full = os.path.join(work, "c4_chol_k2002")
        eigh_full = os.path.join(work, "c4_eigh_k2002")
        exact_full = os.path.join(work, "c4_exact_syn")
        must_run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", syn_bfile + ".phen",
                "--grm", syn_grm,
                "--threads", "4",
                "--out", exact_full,
            ],
            "reml syn exact",
        )
        log_cf = must_run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", syn_bfile + ".phen",
                "--grm", syn_grm,
                "--fast",
                "--woodbury-basis", "2002",
                "--reml-woodbury-solver", "cholesky",
                "--seed", "7",
                "--threads", "4",
                "--reml-profile",
                "--out", chol_full,
            ],
            "reml syn k2002 cholesky",
        )
        kv_cf = extract_reml_profile(log_cf)
        assert kv_cf["wb_solver"] in ("cholesky", "cholesky_pivoted"), kv_cf
        assert float(kv_cf["eigh_s"]) == 0.0, kv_cf
        log_ef = must_run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", syn_bfile + ".phen",
                "--grm", syn_grm,
                "--fast",
                "--woodbury-basis", "2002",
                "--reml-woodbury-solver", "eigh",
                "--seed", "7",
                "--threads", "4",
                "--reml-profile",
                "--out", eigh_full,
            ],
            "reml syn k2002 eigh",
        )
        kv_ef = extract_reml_profile(log_ef)
        assert kv_ef["wb_solver"] == "eigh", kv_ef
        compare_hsq("chol_vs_exact_k2002", chol_full + ".hsq", exact_full + ".hsq", rel_tol=1e-5, abs_tol=1e-5)
        compare_hsq("chol_vs_eigh_k2002", chol_full + ".hsq", eigh_full + ".hsq", rel_tol=1e-4, abs_tol=3e-5)

        mlma_cf = os.path.join(work, "c4_mlma_chol_k2002")
        mlma_ef = os.path.join(work, "c4_mlma_eigh_k2002")
        mlma_ex = os.path.join(work, "c4_mlma_exact_syn")
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", syn_bfile,
                "--pheno", syn_bfile + ".phen",
                "--load-reml", exact_full + ".reml",
                "--threads", "4",
                "--out", mlma_ex,
            ],
            "mlma syn exact",
        )
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", syn_bfile,
                "--pheno", syn_bfile + ".phen",
                "--load-reml", chol_full + ".reml",
                "--fast-mlma", "2slice",
                "--threads", "4",
                "--out", mlma_cf,
            ],
            "mlma syn k2002 cholesky",
        )
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", syn_bfile,
                "--pheno", syn_bfile + ".phen",
                "--load-reml", eigh_full + ".reml",
                "--fast-mlma", "2slice",
                "--threads", "4",
                "--out", mlma_ef,
            ],
            "mlma syn k2002 eigh",
        )
        compare_mlma("chol_vs_exact_k2002_mlma", mlma_cf + ".mlma", mlma_ex + ".mlma", rel_tol=5e-4, abs_tol=5e-5)
        compare_mlma("chol_vs_eigh_k2002_mlma", mlma_cf + ".mlma", mlma_ef + ".mlma", rel_tol=5e-4, abs_tol=5e-5)

        # 6a-fp32. Exact full-subspace identity on FP32 GRM (no FP16 nullspace rounding negativity)
        syn_grm_f32 = os.path.join(work, "syn_grm_f32")
        must_run(
            [NEW_BIN, "grm", "make", "--bfile", syn_bfile, "--threads", "4", "--out", syn_grm_f32],
            "grm make syn f32",
        )
        chol_f32 = os.path.join(work, "c4_chol_k2002_f32")
        exact_f32 = os.path.join(work, "c4_exact_syn_f32")
        must_run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", syn_bfile + ".phen",
                "--grm", syn_grm_f32,
                "--threads", "4",
                "--out", exact_f32,
            ],
            "reml syn f32 exact",
        )
        log_cf32 = must_run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", syn_bfile + ".phen",
                "--grm", syn_grm_f32,
                "--woodbury-basis", "2002",
                "--reml-woodbury-solver", "cholesky",
                "--seed", "7",
                "--threads", "4",
                "--reml-profile",
                "--out", chol_f32,
            ],
            "reml syn f32 k2002 cholesky",
        )
        kv_cf32 = extract_reml_profile(log_cf32)
        assert kv_cf32["wb_solver"] in ("cholesky", "cholesky_pivoted"), kv_cf32
        assert float(kv_cf32["eigh_s"]) == 0.0, kv_cf32
        compare_hsq("chol_vs_exact_k2002_f32", chol_f32 + ".hsq", exact_f32 + ".hsq", rel_tol=1e-5, abs_tol=1e-5)

        mlma_cf32 = os.path.join(work, "c4_mlma_chol_k2002_f32")
        mlma_ex32 = os.path.join(work, "c4_mlma_exact_syn_f32")
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", syn_bfile,
                "--pheno", syn_bfile + ".phen",
                "--load-reml", exact_f32 + ".reml",
                "--threads", "4",
                "--out", mlma_ex32,
            ],
            "mlma syn f32 exact",
        )
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", syn_bfile,
                "--pheno", syn_bfile + ".phen",
                "--load-reml", chol_f32 + ".reml",
                "--fast-mlma", "2slice",
                "--threads", "4",
                "--out", mlma_cf32,
            ],
            "mlma syn f32 k2002 cholesky",
        )
        compare_mlma("chol_vs_exact_k2002_f32_mlma", mlma_cf32 + ".mlma", mlma_ex32 + ".mlma", rel_tol=1e-4, abs_tol=3e-6)

        # 6b. k=60 + qcovar + weighted phenotypes: verify strict SPD cholesky (eigh_s=0, rotate_s=0),
        #     inline 2slice vs saved TUN3 2slice vs --fast-mlma off
        chol_k60w = os.path.join(work, "c4_chol_k60w")
        log_c60w = must_run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", os.path.join(BED_DIR, "syn_w.phen"),
                "--weighted-phenotypes",
                "--qcovar", qcovar_path,
                "--grm", syn_grm,
                "--fast",
                "--woodbury-basis", "60",
                "--reml-woodbury-solver", "cholesky",
                "--seed", "7",
                "--threads", "4",
                "--reml-profile",
                "--out", chol_k60w,
            ],
            "reml syn k60 weighted qcovar cholesky",
        )
        kv_c60w = extract_reml_profile(log_c60w)
        assert kv_c60w["wb_solver"] == "cholesky", kv_c60w
        assert float(kv_c60w["eigh_s"]) == 0.0, kv_c60w
        assert float(kv_c60w["rotate_s"]) == 0.0, kv_c60w
        assert read_reml_magic(chol_k60w + ".reml") == b"TANG"

        mlma_c60w_load_2s = os.path.join(work, "c4_mlma_c60w_load_2s")
        mlma_c60w_load_off = os.path.join(work, "c4_mlma_c60w_load_off")
        mlma_c60w_inline_2s = os.path.join(work, "c4_mlma_c60w_inline_2s")
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", syn_bfile,
                "--pheno", os.path.join(BED_DIR, "syn_w.phen"),
                "--weighted-phenotypes",
                "--qcovar", qcovar_path,
                "--load-reml", chol_k60w + ".reml",
                "--fast-mlma", "2slice",
                "--threads", "4",
                "--out", mlma_c60w_load_2s,
            ],
            "mlma load cholesky k60w 2slice",
        )
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", syn_bfile,
                "--pheno", os.path.join(BED_DIR, "syn_w.phen"),
                "--weighted-phenotypes",
                "--qcovar", qcovar_path,
                "--load-reml", chol_k60w + ".reml",
                "--threads", "4",
                "--out", mlma_c60w_load_off,
            ],
            "mlma load cholesky k60w exact",
        )
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", syn_bfile,
                "--pheno", os.path.join(BED_DIR, "syn_w.phen"),
                "--weighted-phenotypes",
                "--qcovar", qcovar_path,
                "--grm", syn_grm,
                "--fast",
                "--woodbury-basis", "60",
                "--reml-woodbury-solver", "cholesky",
                "--fast-mlma", "2slice",
                "--seed", "7",
                "--threads", "4",
                "--out", mlma_c60w_inline_2s,
            ],
            "mlma inline cholesky k60w 2slice",
        )
        compare_mlma("chol_k60w_inline_vs_load_2s", mlma_c60w_inline_2s + ".mlma", mlma_c60w_load_2s + ".mlma", rel_tol=1e-4, abs_tol=1e-6)
        compare_mlma("chol_k60w_load_2s_vs_off", mlma_c60w_load_2s + ".mlma", mlma_c60w_load_off + ".mlma", rel_tol=1e-4, abs_tol=1e-6)

        # 6c. EM-REML with cholesky solver
        chol_em = os.path.join(work, "c4_chol_em")
        log_cem = must_run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", syn_bfile + ".phen",
                "--grm", syn_grm,
                "--fast",
                "--woodbury-basis", "60",
                "--alg", "2",
                "--reml-woodbury-solver", "cholesky",
                "--seed", "7",
                "--threads", "4",
                "--reml-profile",
                "--out", chol_em,
            ],
            "reml syn k60 EM cholesky",
        )
        kv_cem = extract_reml_profile(log_cem)
        assert kv_cem["wb_solver"] == "cholesky", kv_cem

        # 6d. --woodbury-reuse rejects prebaked W_k TUN3 with actionable message
        rc_reuse_prebaked, out_reuse_prebaked = run_cmd(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", syn_bfile + ".phen",
                "--woodbury-reuse", chol_k60w + ".reml",
                "--threads", "4",
                "--out", os.path.join(work, "c4_chol_reuse_fail"),
            ]
        )
        assert rc_reuse_prebaked != 0, "Expected --woodbury-reuse on prebaked W_k TUN3 to fail"
        assert "--reml-woodbury-solver eigh" in out_reuse_prebaked, out_reuse_prebaked

        # 6e. Larger k (test dataset, k=600) inline vs saved TUN3 MLMA parity
        chol_t600 = os.path.join(work, "c4_chol_t600")
        log_t600 = must_run(
            [
                NEW_BIN, "reml",
                "--fam", test_bfile + ".fam",
                "--pheno", test_bfile + ".phen",
                "--grm", test_grm,
                "--fast",
                "--woodbury-basis", "600",
                "--reml-woodbury-solver", "cholesky",
                "--seed", "7",
                "--threads", "4",
                "--reml-profile",
                "--out", chol_t600,
            ],
            "reml test k600 cholesky",
        )
        kv_t600 = extract_reml_profile(log_t600)
        assert kv_t600["wb_solver"] in ("cholesky", "cholesky_pivoted"), kv_t600
        assert float(kv_t600["eigh_s"]) == 0.0, kv_t600
        assert read_reml_magic(chol_t600 + ".reml") == b"TANG"
        mlma_t600_load = os.path.join(work, "c4_mlma_t600_load")
        mlma_t600_q8192 = os.path.join(work, "c4_mlma_t600_q8192")
        mlma_t600_hyb = os.path.join(work, "c4_mlma_t600_hyb")
        mlma_t600_1s = os.path.join(work, "c4_mlma_t600_1s")
        mlma_t600_off = os.path.join(work, "c4_mlma_t600_off")
        mlma_t600_inl = os.path.join(work, "c4_mlma_t600_inline")
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", test_bfile,
                "--pheno", test_bfile + ".phen",
                "--load-reml", chol_t600 + ".reml",
                "--fast-mlma", "2slice",
                "--threads", "4",
                "--out", mlma_t600_load,
            ],
            "mlma load test k600 cholesky",
        )
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", test_bfile,
                "--pheno", test_bfile + ".phen",
                "--load-reml", chol_t600 + ".reml",
                "--fast-mlma", "2slice",
                "--mlma-q-rows", "8192",
                "--threads", "4",
                "--out", mlma_t600_q8192,
            ],
            "mlma load test k600 TANG pread q8192",
        )
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", test_bfile,
                "--pheno", test_bfile + ".phen",
                "--load-reml", chol_t600 + ".reml",
                "--fast-mlma", "hybrid",
                "--mlma-q-rows", "256",
                "--threads", "4",
                "--out", mlma_t600_hyb,
            ],
            "mlma load test k600 TANG hybrid",
        )
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", test_bfile,
                "--pheno", test_bfile + ".phen",
                "--load-reml", chol_t600 + ".reml",
                "--fast-mlma", "1slice",
                "--mlma-q-rows", "256",
                "--threads", "4",
                "--out", mlma_t600_1s,
            ],
            "mlma load test k600 TANG 1slice",
        )
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", test_bfile,
                "--pheno", test_bfile + ".phen",
                "--load-reml", chol_t600 + ".reml",
                "--threads", "4",
                "--out", mlma_t600_off,
            ],
            "mlma load test k600 TANG off",
        )
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", test_bfile,
                "--pheno", test_bfile + ".phen",
                "--grm", test_grm,
                "--fast",
                "--woodbury-basis", "600",
                "--reml-woodbury-solver", "cholesky",
                "--fast-mlma", "2slice",
                "--seed", "7",
                "--threads", "4",
                "--out", mlma_t600_inl,
            ],
            "mlma inline test k600 cholesky",
        )
        compare_mlma("chol_t600_inline_vs_load", mlma_t600_inl + ".mlma", mlma_t600_load + ".mlma", rel_tol=1e-4, abs_tol=1e-6)
        compare_mlma("tang_t600_q8192_vs_off", mlma_t600_q8192 + ".mlma", mlma_t600_off + ".mlma", rel_tol=1e-4, abs_tol=1e-6)
        compare_mlma("tang_t600_hyb_vs_off", mlma_t600_hyb + ".mlma", mlma_t600_off + ".mlma", rel_tol=3e-3, abs_tol=5e-5)
        compare_mlma("tang_t600_1s_vs_off", mlma_t600_1s + ".mlma", mlma_t600_off + ".mlma", rel_tol=5e-3, abs_tol=1e-4)

        # Verify !vi_y_hit reconstruction on TANG across Paths A, B, and C
        neg_phen_path = os.path.join(work, "test_neg.phen")
        with open(test_bfile + ".phen") as fin, open(neg_phen_path, "w") as fout:
            for line in fin:
                ps = line.strip().split()
                if len(ps) >= 3:
                    val = ps[2] if ps[2].upper() in ("NA", "-9") else str(-float(ps[2]))
                    fout.write(f"{ps[0]}\t{ps[1]}\t{val}\n")
        tang_mis_a = os.path.join(work, "c4_tang_mis_a")
        tang_mis_b = os.path.join(work, "c4_tang_mis_b")
        tang_mis_c = os.path.join(work, "c4_tang_mis_c")
        must_run([NEW_BIN, "mlma", "--bfile", test_bfile, "--pheno", neg_phen_path, "--load-reml", chol_t600 + ".reml", "--fast-mlma", "2slice", "--mlma-q-rows", "8192", "--threads", "4", "--out", tang_mis_a], "TANG mismatch path A")
        must_run([NEW_BIN, "mlma", "--bfile", test_bfile, "--pheno", neg_phen_path, "--load-reml", chol_t600 + ".reml", "--fast-mlma", "hybrid", "--mlma-q-rows", "256", "--threads", "4", "--out", tang_mis_b], "TANG mismatch path B")
        must_run([NEW_BIN, "mlma", "--bfile", test_bfile, "--pheno", neg_phen_path, "--load-reml", chol_t600 + ".reml", "--threads", "4", "--out", tang_mis_c], "TANG mismatch path C")
        compare_mlma("tang_mis_a_vs_c", tang_mis_a + ".mlma", tang_mis_c + ".mlma", rel_tol=1e-4, abs_tol=2e-6)
        compare_mlma("tang_mis_b_vs_c", tang_mis_b + ".mlma", tang_mis_c + ".mlma", rel_tol=3e-3, abs_tol=5e-5)

        # 6f. sCholeskyQR & Chebyshev filter dev flags on test (k=600)
        chol_sk = os.path.join(work, "c4_chol_t600_sketched")
        chol_std = os.path.join(work, "c4_chol_t600_standard")
        chol_cheb = os.path.join(work, "c4_chol_t600_cheb")
        must_run(
            [
                NEW_BIN, "reml",
                "--fam", test_bfile + ".fam",
                "--pheno", test_bfile + ".phen",
                "--grm", test_grm,
                "--fast",
                "--woodbury-basis", "600",
                "--reml-woodbury-solver", "cholesky",
                "--reml-qr-mode", "sketched",
                "--seed", "7",
                "--threads", "4",
                "--reml-profile",
                "--out", chol_sk,
            ],
            "reml test k600 sketched qr",
        )
        must_run(
            [
                NEW_BIN, "reml",
                "--fam", test_bfile + ".fam",
                "--pheno", test_bfile + ".phen",
                "--grm", test_grm,
                "--fast",
                "--woodbury-basis", "600",
                "--reml-woodbury-solver", "cholesky",
                "--reml-qr-mode", "standard",
                "--seed", "7",
                "--threads", "4",
                "--reml-profile",
                "--out", chol_std,
            ],
            "reml test k600 standard qr",
        )
        must_run(
            [
                NEW_BIN, "reml",
                "--fam", test_bfile + ".fam",
                "--pheno", test_bfile + ".phen",
                "--grm", test_grm,
                "--fast",
                "--woodbury-basis", "600",
                "--reml-woodbury-solver", "cholesky",
                "--reml-svd-filter", "chebyshev",
                "--seed", "7",
                "--threads", "4",
                "--reml-profile",
                "--out", chol_cheb,
            ],
            "reml test k600 chebyshev",
        )
        compare_hsq("t600_sketched_vs_std", chol_sk + ".hsq", chol_std + ".hsq", rel_tol=2e-4, abs_tol=2e-5)
        compare_hsq("t600_cheb_vs_std", chol_cheb + ".hsq", chol_std + ".hsq", rel_tol=2e-2, abs_tol=1e-3)
        print("  PASS reml_unrotated_cholesky_woodbury")

        # 7. Opt-in --reml-pcg (Woodbury-preconditioned PCG + SLQ/CV AI-REML) on FP16, FP32, and covariates
        pcg_fp16 = os.path.join(work, "c4_pcg_syn_fp16")
        pcg_fp32 = os.path.join(work, "c4_pcg_syn_fp32")
        exact_qcov = os.path.join(work, "c4_exact_syn_qcov")
        pcg_qcov = os.path.join(work, "c4_pcg_syn_qcov")

        log_pcg16 = must_run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", syn_bfile + ".phen",
                "--grm", syn_grm,
                "--fast",
                "--reml-pcg", "80",
                "--seed", "7",
                "--threads", "4",
                "--reml-profile",
                "--out", pcg_fp16,
            ],
            "reml syn fp16 pcg k80",
        )
        kv_pcg16 = extract_reml_profile(log_pcg16)
        assert kv_pcg16["wb_solver"] == "pcg", kv_pcg16
        assert read_reml_magic(pcg_fp16 + ".reml") == b"TANG"
        compare_hsq("pcg_fp16_vs_exact", pcg_fp16 + ".hsq", exact_full + ".hsq", rel_tol=1.5e-2, abs_tol=3e-3)

        log_pcg32 = must_run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", syn_bfile + ".phen",
                "--grm", syn_grm_f32,
                "--reml-pcg", "80",
                "--seed", "7",
                "--threads", "4",
                "--reml-profile",
                "--out", pcg_fp32,
            ],
            "reml syn fp32 pcg k80",
        )
        kv_pcg32 = extract_reml_profile(log_pcg32)
        assert kv_pcg32["wb_solver"] == "pcg", kv_pcg32
        assert read_reml_magic(pcg_fp32 + ".reml") == b"TANG"
        compare_hsq("pcg_fp32_vs_exact", pcg_fp32 + ".hsq", exact_f32 + ".hsq", rel_tol=1.5e-2, abs_tol=3e-3)

        must_run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", syn_bfile + ".phen",
                "--qcovar", qcovar_path,
                "--grm", syn_grm_f32,
                "--threads", "4",
                "--out", exact_qcov,
            ],
            "reml syn fp32 exact qcovar",
        )
        log_pcgq = must_run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", syn_bfile + ".phen",
                "--qcovar", qcovar_path,
                "--grm", syn_grm_f32,
                "--reml-pcg", "80",
                "--seed", "7",
                "--threads", "4",
                "--reml-profile",
                "--out", pcg_qcov,
            ],
            "reml syn fp32 pcg k80 qcovar",
        )
        kv_pcgq = extract_reml_profile(log_pcgq)
        assert kv_pcgq["wb_solver"] == "pcg", kv_pcgq
        compare_hsq("pcg_qcov_vs_exact", pcg_qcov + ".hsq", exact_qcov + ".hsq", rel_tol=1.5e-2, abs_tol=3e-3)

        mlma_pcg_load = os.path.join(work, "c4_mlma_pcg_load")
        mlma_pcg_inl = os.path.join(work, "c4_mlma_pcg_inl")
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", syn_bfile,
                "--pheno", syn_bfile + ".phen",
                "--load-reml", pcg_fp16 + ".reml",
                "--fast-mlma", "adaptive",
                "--threads", "4",
                "--out", mlma_pcg_load,
            ],
            "mlma syn load TANG pcg adaptive",
        )
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", syn_bfile,
                "--pheno", syn_bfile + ".phen",
                "--grm", syn_grm,
                "--fast",
                "--reml-pcg", "80",
                "--seed", "7",
                "--threads", "4",
                "--out", mlma_pcg_inl,
            ],
            "mlma syn inline fast pcg k80",
        )
        compare_mlma("pcg_mlma_load_vs_exact", mlma_pcg_load + ".mlma", mlma_ex + ".mlma", rel_tol=5e-2, abs_tol=2e-3)
        compare_mlma("pcg_mlma_inl_vs_load", mlma_pcg_inl + ".mlma", mlma_pcg_load + ".mlma", rel_tol=1e-4, abs_tol=1e-6)

        bad_reuse = subprocess.run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", syn_bfile + ".phen",
                "--reml-woodbury-reuse", pcg_fp16 + ".reml",
                "--threads", "4",
                "--out", os.path.join(work, "c4_bad_pcg_reuse"),
            ],
            capture_output=True, text=True,
        )
        assert bad_reuse.returncode != 0, "Expected TANG pcg reuse rejection"

        bad_fisher = subprocess.run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", syn_bfile + ".phen",
                "--grm", syn_grm,
                "--reml-pcg", "80",
                "--reml-alg", "1",
                "--threads", "4",
                "--out", os.path.join(work, "c4_bad_pcg_fisher"),
            ],
            capture_output=True, text=True,
        )
        assert bad_fisher.returncode != 0, "Expected --reml-pcg + --reml-alg 1 rejection"

        # Verify zero-cost tr(V^-1 K) tail calibration for --reml-pcg Stage-4 MLMA
        test_ex_reml = os.path.join(work, "c4_test_exact")
        test_ex_mlma = os.path.join(work, "c4_test_exact_mlma")
        test_pcg_reml = os.path.join(work, "c4_test_pcg100")
        test_pcg_mlma = os.path.join(work, "c4_test_pcg100_mlma")
        must_run(
            [
                NEW_BIN, "reml",
                "--fam", test_bfile + ".fam",
                "--pheno", test_bfile + ".phen",
                "--grm", test_grm,
                "--grm-fp16",
                "--threads", "4",
                "--out", test_ex_reml,
            ],
            "reml test exact fp16 for pcg cal",
        )
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", test_bfile,
                "--pheno", test_bfile + ".phen",
                "--load-reml", test_ex_reml + ".reml",
                "--threads", "4",
                "--out", test_ex_mlma,
            ],
            "mlma test exact fp16 for pcg cal",
        )
        log_test_pcg = must_run(
            [
                NEW_BIN, "reml",
                "--fam", test_bfile + ".fam",
                "--pheno", test_bfile + ".phen",
                "--grm", test_grm,
                "--fast",
                "--reml-pcg", "100",
                "--seed", "7",
                "--threads", "4",
                "--out", test_pcg_reml,
            ],
            "reml test pcg k100",
        )
        assert "PCG MLMA tail calibration (tr(V^-1 K))" in log_test_pcg, log_test_pcg
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", test_bfile,
                "--pheno", test_bfile + ".phen",
                "--load-reml", test_pcg_reml + ".reml",
                "--fast-mlma", "adaptive",
                "--threads", "4",
                "--out", test_pcg_mlma,
            ],
            "mlma test pcg k100 adaptive",
        )
        _, rows_ex_t = parse_mlma(test_ex_mlma + ".mlma")
        _, rows_pcg_t = parse_mlma(test_pcg_mlma + ".mlma")
        assert len(rows_ex_t) == len(rows_pcg_t) and len(rows_ex_t) > 0
        se_ratios_t = []
        c2_ex_list = []
        c2_pcg_list = []
        for rt, rc in zip(rows_ex_t, rows_pcg_t):
            assert rt[1] == rc[1]
            if rt[6] in ("NA", "nan") or rc[6] in ("NA", "nan") or rt[7] in ("NA", "nan") or rc[7] in ("NA", "nan"):
                continue
            bt, st = float(rt[6]), float(rt[7])
            bc, sc = float(rc[6]), float(rc[7])
            se_ratios_t.append(sc / st)
            c2_ex_list.append((bt / st) ** 2)
            c2_pcg_list.append((bc / sc) ** 2)
        se_ratios_t.sort()
        med_se_ratio_t = se_ratios_t[len(se_ratios_t) // 2]
        assert 0.99 <= med_se_ratio_t <= 1.01, f"Calibrated PCG SE ratio out of range: {med_se_ratio_t}"
        mx_t = sum(c2_ex_list) / len(c2_ex_list)
        my_t = sum(c2_pcg_list) / len(c2_pcg_list)
        sxx_t = sum((v - mx_t) ** 2 for v in c2_ex_list)
        sxy_t = sum((vx - mx_t) * (vy - my_t) for vx, vy in zip(c2_ex_list, c2_pcg_list))
        chi2_slope_t = sxy_t / sxx_t
        assert 0.97 <= chi2_slope_t <= 1.03, f"Calibrated PCG chi2 OLS slope out of range: {chi2_slope_t}"
        print("  PASS reml_pcg_exact_woodbury_preconditioned")

        # 8. Automatic sample-order alignment for permuted GRMs (--grm-fp16 & --grm-chunked-budget)
        def write_permuted_bfile(src_pfx, dst_pfx, seed=42):
            import random
            with open(src_pfx + ".fam") as f:
                fam_lines = [ln for ln in f if ln.strip()]
            with open(src_pfx + ".bim") as f:
                bim_lines = [ln for ln in f if ln.strip()]
            n_ind = len(fam_lines)
            n_snp = len(bim_lines)
            perm = list(range(n_ind))
            random.Random(seed).shuffle(perm)

            with open(dst_pfx + ".fam", "w") as f:
                for p in perm:
                    f.write(fam_lines[p])
            shutil.copyfile(src_pfx + ".bim", dst_pfx + ".bim")

            in_stride = (n_ind + 3) // 4
            out_stride = (n_ind + 3) // 4
            with open(src_pfx + ".bed", "rb") as fb_in, open(dst_pfx + ".bed", "wb") as fb_out:
                magic = fb_in.read(3)
                assert magic == b"\x6c\x1b\x01", f"Unexpected PLINK magic: {magic!r}"
                fb_out.write(magic)
                for _ in range(n_snp):
                    snp_bytes = fb_in.read(in_stride)
                    assert len(snp_bytes) == in_stride
                    out_buf = bytearray(out_stride)
                    for out_i, src_i in enumerate(perm):
                        geno = (snp_bytes[src_i >> 2] >> ((src_i & 3) * 2)) & 0x3
                        out_buf[out_i >> 2] |= geno << ((out_i & 3) * 2)
                    fb_out.write(out_buf)

        syn_perm_bfile = os.path.join(work, "syn_perm")
        write_permuted_bfile(syn_bfile, syn_perm_bfile, seed=20261128)

        syn_perm_grm = os.path.join(work, "syn_perm_grm")
        syn_perm_grm_f32 = os.path.join(work, "syn_perm_grm_f32")
        must_run(
            [NEW_BIN, "grm", "make", "--bfile", syn_perm_bfile, "--fast", "--threads", "4", "--out", syn_perm_grm],
            "grm make permuted syn fp16",
        )
        must_run(
            [NEW_BIN, "grm", "make", "--bfile", syn_perm_bfile, "--threads", "4", "--out", syn_perm_grm_f32],
            "grm make permuted syn f32",
        )

        perm_wb = os.path.join(work, "perm_wb_k80")
        perm_mlma_wb = os.path.join(work, "perm_mlma_wb_k80")
        must_run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", syn_bfile + ".phen",
                "--grm", syn_perm_grm,
                "--fast",
                "--woodbury-basis", "80",
                "--seed", "7",
                "--threads", "4",
                "--out", perm_wb,
            ],
            "reml permuted syn fast wb k80",
        )
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", syn_bfile,
                "--pheno", syn_bfile + ".phen",
                "--load-reml", perm_wb + ".reml",
                "--fast-mlma", "adaptive",
                "--threads", "4",
                "--out", perm_mlma_wb,
            ],
            "mlma permuted syn load TUN3",
        )
        # k=80 out of n=2003 truncates most of the bulk spectrum (~5-10% p-value jitter even unpermuted)
        compare_mlma("perm_wb_mlma_vs_exact", perm_mlma_wb + ".mlma", mlma_ex + ".mlma", rel_tol=1.5e-1, abs_tol=5e-3)

        perm_pcg = os.path.join(work, "perm_pcg_k80")
        perm_mlma_pcg_load = os.path.join(work, "perm_mlma_pcg_load")
        perm_mlma_pcg_inl = os.path.join(work, "perm_mlma_pcg_inl")
        must_run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", syn_bfile + ".phen",
                "--grm", syn_perm_grm,
                "--fast",
                "--reml-pcg", "80",
                "--seed", "7",
                "--threads", "4",
                "--out", perm_pcg,
            ],
            "reml permuted syn fast pcg k80",
        )
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", syn_bfile,
                "--pheno", syn_bfile + ".phen",
                "--load-reml", perm_pcg + ".reml",
                "--fast-mlma", "adaptive",
                "--threads", "4",
                "--out", perm_mlma_pcg_load,
            ],
            "mlma permuted syn load TANG pcg",
        )
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", syn_bfile,
                "--pheno", syn_bfile + ".phen",
                "--grm", syn_perm_grm,
                "--fast",
                "--reml-pcg", "80",
                "--seed", "7",
                "--threads", "4",
                "--out", perm_mlma_pcg_inl,
            ],
            "mlma permuted syn inline fast pcg k80",
        )
        compare_mlma("perm_pcg_mlma_load_vs_exact", perm_mlma_pcg_load + ".mlma", mlma_ex + ".mlma", rel_tol=5e-2, abs_tol=2e-3)
        compare_mlma("perm_pcg_mlma_inl_vs_load", perm_mlma_pcg_inl + ".mlma", perm_mlma_pcg_load + ".mlma", rel_tol=1e-4, abs_tol=1e-6)

        perm_dense = os.path.join(work, "perm_dense_fp16")
        perm_mlma_dense = os.path.join(work, "perm_mlma_dense_fp16")
        must_run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", syn_bfile + ".phen",
                "--grm", syn_perm_grm,
                "--grm-fp16",
                "--threads", "4",
                "--out", perm_dense,
            ],
            "reml permuted syn dense grm-fp16",
        )
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", syn_bfile,
                "--pheno", syn_bfile + ".phen",
                "--load-reml", perm_dense + ".reml",
                "--threads", "4",
                "--out", perm_mlma_dense,
            ],
            "mlma permuted syn load GOBY dense fp16",
        )
        compare_mlma("perm_dense_fp16_mlma_vs_exact", perm_mlma_dense + ".mlma", mlma_ex + ".mlma", rel_tol=2e-3, abs_tol=5e-4)

        perm_chunked = os.path.join(work, "perm_chunked_f32")
        perm_mlma_chunked = os.path.join(work, "perm_mlma_chunked_f32")
        must_run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--pheno", syn_bfile + ".phen",
                "--grm", syn_perm_grm_f32,
                "--grm-chunked-budget", "0.0005",
                "--woodbury-basis", "80",
                "--seed", "7",
                "--threads", "4",
                "--out", perm_chunked,
            ],
            "reml permuted syn chunked f32",
        )
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", syn_bfile,
                "--pheno", syn_bfile + ".phen",
                "--load-reml", perm_chunked + ".reml",
                "--fast-mlma", "adaptive",
                "--threads", "4",
                "--out", perm_mlma_chunked,
            ],
            "mlma permuted syn load chunked f32",
        )
        compare_mlma("perm_chunked_mlma_vs_exact", perm_mlma_chunked + ".mlma", mlma_ex + ".mlma", rel_tol=1.5e-1, abs_tol=5e-3)

        keep_500 = os.path.join(work, "keep_500.txt")
        with open(syn_bfile + ".fam") as f_in, open(keep_500, "w") as f_out:
            for idx, ln in enumerate(f_in):
                if idx >= 500:
                    break
                ps = ln.strip().split()
                if len(ps) >= 2:
                    f_out.write(f"{ps[0]} {ps[1]}\n")
        perm_keep = os.path.join(work, "perm_keep500")
        perm_mlma_keep = os.path.join(work, "perm_mlma_keep500")
        must_run(
            [
                NEW_BIN, "reml",
                "--fam", syn_bfile + ".fam",
                "--keep", keep_500,
                "--pheno", syn_bfile + ".phen",
                "--grm", syn_perm_grm,
                "--fast",
                "--woodbury-basis", "80",
                "--seed", "7",
                "--threads", "4",
                "--out", perm_keep,
            ],
            "reml permuted + keep 500",
        )
        must_run(
            [
                NEW_BIN, "mlma",
                "--bfile", syn_bfile,
                "--keep", keep_500,
                "--pheno", syn_bfile + ".phen",
                "--load-reml", perm_keep + ".reml",
                "--fast-mlma", "adaptive",
                "--threads", "4",
                "--out", perm_mlma_keep,
            ],
            "mlma permuted + keep 500 load",
        )
        print("  PASS reml_permuted_grm_sample_order")

        print("ALL REML TUNING & TRACK C TESTS PASSED")
    finally:
        if tmp_ctx is not None:
            shutil.rmtree(tmp_ctx.name, ignore_errors=True)


if __name__ == "__main__":
    main()
