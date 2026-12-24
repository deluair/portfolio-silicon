"""Strict FP64 parity and adversarial safety test suite for portfolio-silicon."""

from __future__ import annotations

import pathlib
import struct
import subprocess
import tempfile

import numpy as np
import pytest
from sklearn.covariance import LedoitWolf

from baselines.python.oracle_portfolio import (
    IN_MAGIC,
    load_input_bin,
    parse_output_bin,
    run_oracle,
    solve_lo_gmvp_scipy,
)
from silicon.arm64 import Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    emit_exit,
    emit_print_f64_subroutine,
    emit_print_newline,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_BIN = REPO_ROOT / "data" / "ff49_daily.bin"
ARM_BIN = REPO_ROOT / "dist" / "portfolio_arm64"
CSIMD_BIN = REPO_ROOT / "build" / "portfolio_c_simd"
CSCAL_BIN = REPO_ROOT / "build" / "portfolio_c"


def _run_bin(exe: pathlib.Path, inp: pathlib.Path, out: pathlib.Path, timeout: int = 15) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(exe), str(inp), str(out)],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_full_pipeline_fp64_parity_vs_sklearn_scipy_and_c() -> None:
    inp = load_input_bin(DATA_BIN)
    oracle_as = run_oracle(inp, use_scipy_qp=False)

    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        o_arm_p = tmp / "arm.bin"
        o_simd_p = tmp / "simd.bin"
        o_scal_p = tmp / "scal.bin"

        r_arm = _run_bin(ARM_BIN, DATA_BIN, o_arm_p)
        r_simd = _run_bin(CSIMD_BIN, DATA_BIN, o_simd_p)
        r_scal = _run_bin(CSCAL_BIN, DATA_BIN, o_scal_p)
        assert r_arm.returncode == 0 and r_simd.returncode == 0 and r_scal.returncode == 0

        arm = parse_output_bin(o_arm_p)
        simd = parse_output_bin(o_simd_p)
        scal = parse_output_bin(o_scal_p)

    # 1. Direct sklearn.covariance.LedoitWolf check (Parity Class A: < 1e-13)
    lw_sk = LedoitWolf(assume_centered=False).fit(inp["R"])
    assert abs(arm["delta_full"] - float(lw_sk.shrinkage_)) < 1e-13
    assert np.max(np.abs(arm["Sigma_LW_full"] - lw_sk.covariance_)) < 1e-13
    assert np.max(np.abs(arm["rolling_delta"] - oracle_as["rolling_delta"])) < 1e-13

    # 2. Unconstrained Markowitz + Black-Litterman posterior (Parity Class A: < 1e-13)
    for key in [
        "mu_full",
        "S_full",
        "Sigma_LW_full",
        "w_gmvp_sample",
        "w_tan_sample",
        "w_gmvp_lw",
        "w_tan_lw",
        "pi_bl",
        "mu_bl",
        "Sigma_bl",
        "w_bl",
        "frontier_ret",
        "frontier_vol_sample",
        "frontier_vol_lw",
    ]:
        err = float(np.max(np.abs(arm[key] - oracle_as[key])))
        assert np.isfinite(err) and err < 1e-13, f"{key} max err {err:.3e} >= 1e-13"

    # 3. Long-Only Simplex QP & 25-point Efficient Frontier vs exact KKT oracle (< 1e-12)
    assert arm["kkt_gap_gmvp_full"] < 1e-12
    assert arm["max_kkt_gap_frontier"] < 1e-12
    assert arm["max_kkt_gap_rolling"] < 1e-12
    assert float(np.max(np.abs(arm["w_lo_gmvp_lw"] - oracle_as["w_lo_gmvp_lw"]))) < 1e-12
    assert float(np.max(np.abs(arm["frontier_w_lo_lw"] - oracle_as["frontier_w_lo_lw"]))) < 1e-12
    assert float(np.max(np.abs(arm["frontier_vol_lo_lw"] - oracle_as["frontier_vol_lo_lw"]))) < 1e-13
    # Simplex constraints satisfied strictly
    assert np.all(arm["w_lo_gmvp_lw"] >= -1e-15) and abs(float(np.sum(arm["w_lo_gmvp_lw"])) - 1.0) < 1e-14
    assert np.all(arm["frontier_w_lo_lw"] >= -1e-15)
    assert np.max(np.abs(np.sum(arm["frontier_w_lo_lw"], axis=1) - 1.0)) < 1e-14

    # 4. Independent SciPy SLSQP verification on full-sample LO-GMVP
    w_slsqp, gap_slsqp = solve_lo_gmvp_scipy(oracle_as["Sigma_LW_full"])
    vol_arm = float(np.sqrt(arm["w_lo_gmvp_lw"] @ oracle_as["Sigma_LW_full"] @ arm["w_lo_gmvp_lw"]))
    vol_slsqp = float(np.sqrt(w_slsqp @ oracle_as["Sigma_LW_full"] @ w_slsqp))
    assert gap_slsqp < 1e-10 and abs(vol_arm - vol_slsqp) < 1e-10
    assert float(np.max(np.abs(arm["w_lo_gmvp_lw"] - w_slsqp))) < 1e-6

    # 5. Full 309-window OOS backtest & cross-engine parity (ARM64 vs NEON-C vs Scalar-C vs Oracle)
    assert float(np.max(np.abs(arm["oos_ret"] - oracle_as["oos_ret"]))) < 1e-12
    assert float(np.max(np.abs(arm["oos_summary"] - oracle_as["oos_summary"]))) < 1e-11
    assert float(np.max(np.abs(arm["oos_ret"] - simd["oos_ret"]))) < 1e-13
    assert float(np.max(np.abs(arm["oos_ret"] - scal["oos_ret"]))) < 1e-13
    assert float(np.max(np.abs(arm["w_lo_gmvp_lw"] - simd["w_lo_gmvp_lw"]))) < 1e-13
    assert float(np.max(np.abs(arm["frontier_w_lo_lw"] - simd["frontier_w_lo_lw"]))) < 1e-13


def _make_synthetic_payload(
    T: int = 32,
    N: int = 4,
    T_win: int = 12,
    step: int = 4,
    n_fr: int = 4,
    K: int = 1,
    R: np.ndarray | None = None,
    rf: float = 0.0,
    tau: float = 0.05,
    drisk: float = 2.5,
    tol: float = 1e-13,
    omega_val: float = 1e-4,
    magic: int = IN_MAGIC,
    stride_N: int | None = None,
) -> bytes:
    sn = ((N + 1) // 2) * 2 if stride_N is None else stride_N
    if R is None:
        rng = np.random.default_rng(42)
        R = rng.normal(0.0005, 0.01, size=(T, N))
    R_pad = np.zeros((T, sn), dtype="<f8")
    R_pad[:, :N] = R
    w_mkt = np.zeros(sn, dtype="<f8")
    w_mkt[:N] = 1.0 / N
    P = np.zeros((K, sn), dtype="<f8")
    P[:, 0] = 1.0
    P[:, 1] = -1.0
    Q = np.full(K, 0.0002, dtype="<f8")
    omega = np.full(K, omega_val, dtype="<f8")
    hdr = struct.pack(
        "<8Q4d4Q",
        magic,
        T,
        N,
        T_win,
        step,
        n_fr,
        K,
        0,
        rf,
        tau,
        drisk,
        tol,
        2000,
        sn,
        0,
        0,
    )
    return hdr + R_pad.tobytes() + w_mkt.tobytes() + P.tobytes() + Q.tobytes() + omega.tobytes()


@pytest.mark.parametrize("exe", [ARM_BIN, CSIMD_BIN, CSCAL_BIN])
def test_adversarial_malformed_truncated_nan_singular_inputs(exe: pathlib.Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        out_p = tmp / "out.bin"

        # 1. Bad CLI argc
        r0 = subprocess.run([str(exe)], capture_output=True, timeout=5)
        assert r0.returncode != 0

        # 2. Missing file
        r_miss = _run_bin(exe, tmp / "does_not_exist.bin", out_p, timeout=5)
        assert r_miss.returncode != 0

        # 3. Truncated header (< 128 B)
        p_short = tmp / "short.bin"
        p_short.write_bytes(b"short")
        assert _run_bin(exe, p_short, out_p, timeout=5).returncode != 0

        # 4. Bad magic
        p_magic = tmp / "bad_magic.bin"
        p_magic.write_bytes(_make_synthetic_payload(magic=0xDEADBEEF))
        assert _run_bin(exe, p_magic, out_p, timeout=5).returncode != 0

        # 5. Truncated payload (missing last 8 bytes)
        valid_bytes = _make_synthetic_payload()
        p_trunc = tmp / "trunc.bin"
        p_trunc.write_bytes(valid_bytes[:-8])
        assert _run_bin(exe, p_trunc, out_p, timeout=5).returncode != 0

        # 6. Overflowing header T = 1 << 60
        p_ovf = tmp / "ovf.bin"
        hdr_ovf = struct.pack(
            "<8Q4d4Q", IN_MAGIC, 1 << 60, 4, 12, 4, 4, 1, 0, 0.0, 0.05, 2.5, 1e-13, 2000, 4, 0, 0
        )
        p_ovf.write_bytes(hdr_ovf + b"\x00" * 256)
        assert _run_bin(exe, p_ovf, out_p, timeout=5).returncode != 0

        # 7. NaN in return matrix
        rng = np.random.default_rng(7)
        R_nan = rng.normal(0.0, 0.01, size=(32, 4))
        R_nan[5, 2] = np.nan
        p_nan = tmp / "nan.bin"
        p_nan.write_bytes(_make_synthetic_payload(R=R_nan))
        assert _run_bin(exe, p_nan, out_p, timeout=5).returncode != 0

        # 8. +Inf in return matrix
        R_inf = rng.normal(0.0, 0.01, size=(32, 4))
        R_inf[3, 1] = np.inf
        p_inf = tmp / "inf.bin"
        p_inf.write_bytes(_make_synthetic_payload(R=R_inf))
        assert _run_bin(exe, p_inf, out_p, timeout=5).returncode != 0

        # 9. Non-positive omega_diag
        p_om = tmp / "bad_omega.bin"
        p_om.write_bytes(_make_synthetic_payload(omega_val=0.0))
        assert _run_bin(exe, p_om, out_p, timeout=5).returncode != 0

        # 10. Singular covariance matrix (identical columns => rank-1, Cholesky pivot <= 1e-15)
        col = rng.normal(0.0, 0.01, size=(32, 1))
        R_sing = np.repeat(col, 4, axis=1)
        p_sing = tmp / "singular.bin"
        p_sing.write_bytes(_make_synthetic_payload(R=R_sing))
        assert _run_bin(exe, p_sing, out_p, timeout=5).returncode != 0


def test_decimal_printer_nan_inf_overflow_guards() -> None:
    """Verify raw ARM64 _print_f64 handles nan, inf, -inf, ovf, and finite values with zero hang."""
    asm = Arm64Asm()
    vals = [
        ("v_nan", float("nan")),
        ("v_pinf", float("inf")),
        ("v_ninf", float("-inf")),
        ("v_ovf", 1e20),
        ("v_neg", -0.123456789),
        ("v_pos", 0.002585100),
    ]
    for name, val in vals:
        asm.add_f64_const(name, val)

    asm.label("_main")
    for idx, (name, _) in enumerate(vals):
        asm.ldr_d_lit(0, name)
        asm.bl("_print_f64")
        emit_print_newline(asm, f"nl_{idx}")
    emit_exit(asm, 0)
    emit_print_f64_subroutine(asm)

    code, code_len = asm.assemble()
    with tempfile.TemporaryDirectory() as td:
        bin_p = pathlib.Path(td) / "test_printer"
        emit_macho_arm64(code, code_len, bin_p, identifier="test_printer")
        proc = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=5)
        assert proc.returncode == 0
        lines = proc.stdout.strip().splitlines()
        assert lines == ["nan", "inf", "-inf", "ovf", "-0.123456789", "0.002585100"]
