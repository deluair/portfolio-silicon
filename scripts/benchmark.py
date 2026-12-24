"""Run interleaved benchmarks and dynamic FP64 parity audit for portfolio-silicon.

Compares five engine configurations on the exact same Kenneth French 49 Daily
Industry Portfolios workload (full-sample Ledoit-Wolf + Markowitz +
Black-Litterman + 25-point Long-Only Frontier + 309-window rolling OOS backtest):
  1. dist/portfolio_arm64     (raw ARM64+NEON Mach-O, 4-row blocked, zero libc)
  2. build/portfolio_c_simd   (4-row blocked <arm_neon.h> C, -O3 -mcpu=native)
  3. build/portfolio_c        (4-row blocked pure scalar C, -O3 -mcpu=native)
  4. Python Active-Set        (same-algorithm Python/SciPy Cholesky active-set port)
  5. Python SciPy SLSQP       (independent scikit-learn LedoitWolf + SciPy SLSQP)

Writes data/benchmark_results.json with LF line endings, binary SHA-256 receipts,
wall-clock frequency cross-checks, exact OOS trading dates, and dynamically
computed parity classes (never hardcoded).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import tempfile
import time

# Force single-thread BLAS before importing NumPy/SciPy to prevent thread-pool
# oversubscription on 49x49 matrices (overrides any inherited shell value).
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from baselines.python.oracle_portfolio import load_input_bin, parse_output_bin, run_oracle  # noqa: E402


def classify_parity(max_err: float) -> str:
    if not np.isfinite(max_err):
        return "FAIL"
    if max_err < 1e-13:
        return "A"
    if max_err < 1e-10:
        return "B"
    if max_err < 1e-6:
        return "C"
    return "FAIL"


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_native_once(exe: pathlib.Path, inp_bin: pathlib.Path, out_bin: pathlib.Path) -> dict:
    w0 = time.perf_counter()
    proc = subprocess.run(
        [str(exe), str(inp_bin), str(out_bin)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    wall_ms = (time.perf_counter() - w0) * 1000.0
    res = parse_output_bin(out_bin)
    res["wall_ms"] = wall_ms
    res["stdout"] = proc.stdout.strip()
    return res


def detect_cpu_brand() -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if out:
            return out
    except Exception:
        pass
    return platform.processor() or platform.machine()


def detect_clang_version() -> str:
    try:
        out = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()
        return out
    except Exception:
        return "unknown"


def inspect_binary_disasm(exe: pathlib.Path) -> dict:
    otool_out = subprocess.check_output(["otool", "-tvj", str(exe)], text=True)
    lines = otool_out.splitlines()
    instr_lines = [ln for ln in lines if ln.startswith("0000")]
    neon_2d = sum(1 for ln in instr_lines if ".2d" in ln)
    return {
        "total_bytes": exe.stat().st_size,
        "sha256": sha256_file(exe),
        "instruction_count": len(instr_lines),
        "neon_2d_opcode_count": neon_2d,
    }


def inspect_macho_sections(exe: pathlib.Path) -> dict:
    out = subprocess.check_output(["otool", "-l", str(exe)], text=True)
    text_bytes = 0
    const_bytes = 0
    lines = out.splitlines()
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if s == "sectname __text":
            for nxt in lines[idx : idx + 6]:
                if nxt.strip().startswith("size "):
                    text_bytes = int(nxt.strip().split()[1], 16)
                    break
        elif s == "sectname __const":
            for nxt in lines[idx : idx + 6]:
                if nxt.strip().startswith("size "):
                    const_bytes = int(nxt.strip().split()[1], 16)
                    break
    return {"code_bytes": text_bytes, "rodata_bytes": const_bytes}


def summarize_ms(samples: list[float], n_windows: int) -> dict:
    med = statistics.median(samples)
    mean = statistics.mean(samples)
    sd = statistics.stdev(samples) if len(samples) > 1 else 0.0
    return {
        "reps": len(samples),
        "samples_ms": [round(x, 6) for x in samples],
        "median_ms": round(med, 6),
        "mean_ms": round(mean, 6),
        "min_ms": round(min(samples), 6),
        "max_ms": round(max(samples), 6),
        "stdev_ms": round(sd, 6),
        "windows_per_sec": round(n_windows / (med / 1000.0), 2),
    }


def load_csv_dates(csv_path: pathlib.Path) -> list[str]:
    with csv_path.open("r", encoding="utf-8") as f:
        return [row[0] for i, row in enumerate(csv.reader(f)) if i > 0]


def fmt_iso(yyyymmdd: str) -> str:
    return f"{yyyymmdd[:4]}-{yyyymmdd[4:6]}-{yyyymmdd[6:8]}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run interleaved portfolio-silicon benchmark & parity suite")
    parser.add_argument("--native-reps", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--python-reps", type=int, default=3)
    args = parser.parse_args()

    inp_bin = REPO_ROOT / "data" / "ff49_daily.bin"
    csv_path = REPO_ROOT / "data" / "ff49_daily_2000_2026.csv"
    arm_exe = REPO_ROOT / "dist" / "portfolio_arm64"
    csimd_exe = REPO_ROOT / "build" / "portfolio_c_simd"
    cscal_exe = REPO_ROOT / "build" / "portfolio_c"

    inp = load_input_bin(inp_bin)
    dates = load_csv_dates(csv_path)
    assert len(dates) == inp["T"]
    n_windows = (inp["T"] - inp["T_win"]) // inp["step"]
    n_oos = n_windows * inp["step"]
    oos_start_idx = inp["T_win"]
    oos_end_idx = oos_start_idx + n_oos - 1
    trailing_unused = inp["T"] - (oos_start_idx + n_oos)
    # Monthly dates: day immediately before OOS begins (wealth=1.0) + end date of each 21-day block
    oos_monthly_dates = [dates[oos_start_idx - 1]] + [
        dates[oos_start_idx + (w + 1) * inp["step"] - 1] for w in range(n_windows)
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        out_arm = tmp / "arm.bin"
        out_csimd = tmp / "csimd.bin"
        out_cscal = tmp / "cscal.bin"

        # Warm-up all 3 native binaries so Apple Silicon P-core frequency settles before measurement
        for _ in range(args.warmup):
            run_native_once(arm_exe, inp_bin, out_arm)
            run_native_once(csimd_exe, inp_bin, out_csimd)
            run_native_once(cscal_exe, inp_bin, out_cscal)

        # Interleaved equal-rep native trials (rotating execution order across reps)
        native_samples: dict[str, list[float]] = {
            "arm64_neon": [],
            "c_neon_intrinsics": [],
            "c_scalar_o3": [],
        }
        wall_samples: dict[str, list[float]] = {
            "arm64_neon": [],
            "c_neon_intrinsics": [],
            "c_scalar_o3": [],
        }
        engines = [
            ("arm64_neon", arm_exe, out_arm),
            ("c_neon_intrinsics", csimd_exe, out_csimd),
            ("c_scalar_o3", cscal_exe, out_cscal),
        ]
        last_res: dict[str, dict] = {}
        for r in range(args.native_reps):
            rot = r % 3
            order = engines[rot:] + engines[:rot]
            for key, exe, obin in order:
                res = run_native_once(exe, inp_bin, obin)
                native_samples[key].append(res["elapsed_ms"])
                wall_samples[key].append(res["wall_ms"])
                last_res[key] = res

    # Python oracles: equal-rep timing for BOTH independent SciPy SLSQP and like-for-like Active-Set
    py_slsqp_ms: list[float] = []
    py_as_ms: list[float] = []
    oracle_slsqp = None
    oracle_as = None
    for _ in range(args.python_reps):
        oracle_slsqp = run_oracle(inp, use_scipy_qp=True)
        py_slsqp_ms.append(oracle_slsqp["elapsed_ms"])
        oracle_as = run_oracle(inp, use_scipy_qp=False)
        py_as_ms.append(oracle_as["elapsed_ms"])

    arm = last_res["arm64_neon"]
    csimd = last_res["c_neon_intrinsics"]
    cscal = last_res["c_scalar_o3"]

    def max_abs(a, b) -> float:
        return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))

    parity_vs_sklearn_as = {
        "delta_full_lw": abs(arm["delta_full"] - oracle_as["delta_full"]),
        "Sigma_LW_full": max_abs(arm["Sigma_LW_full"], oracle_as["Sigma_LW_full"]),
        "S_full": max_abs(arm["S_full"], oracle_as["S_full"]),
        "mu_full": max_abs(arm["mu_full"], oracle_as["mu_full"]),
        "w_gmvp_sample": max_abs(arm["w_gmvp_sample"], oracle_as["w_gmvp_sample"]),
        "w_tan_sample": max_abs(arm["w_tan_sample"], oracle_as["w_tan_sample"]),
        "w_gmvp_lw": max_abs(arm["w_gmvp_lw"], oracle_as["w_gmvp_lw"]),
        "w_tan_lw": max_abs(arm["w_tan_lw"], oracle_as["w_tan_lw"]),
        "pi_bl": max_abs(arm["pi_bl"], oracle_as["pi_bl"]),
        "mu_bl": max_abs(arm["mu_bl"], oracle_as["mu_bl"]),
        "Sigma_bl": max_abs(arm["Sigma_bl"], oracle_as["Sigma_bl"]),
        "w_bl": max_abs(arm["w_bl"], oracle_as["w_bl"]),
        "w_lo_gmvp_lw": max_abs(arm["w_lo_gmvp_lw"], oracle_as["w_lo_gmvp_lw"]),
        "frontier_vol_sample": max_abs(arm["frontier_vol_sample"], oracle_as["frontier_vol_sample"]),
        "frontier_vol_lw": max_abs(arm["frontier_vol_lw"], oracle_as["frontier_vol_lw"]),
        "frontier_vol_lo_lw": max_abs(arm["frontier_vol_lo_lw"], oracle_as["frontier_vol_lo_lw"]),
        "frontier_w_lo_lw": max_abs(arm["frontier_w_lo_lw"], oracle_as["frontier_w_lo_lw"]),
        "rolling_delta_309": max_abs(arm["rolling_delta"], oracle_as["rolling_delta"]),
        "oos_ret_25956": max_abs(arm["oos_ret"], oracle_as["oos_ret"]),
        "oos_summary": max_abs(arm["oos_summary"], oracle_as["oos_summary"]),
    }
    parity_vs_scipy_slsqp = {
        "w_lo_gmvp_lw": max_abs(arm["w_lo_gmvp_lw"], oracle_slsqp["w_lo_gmvp_lw"]),
        "frontier_vol_lo_lw": max_abs(arm["frontier_vol_lo_lw"], oracle_slsqp["frontier_vol_lo_lw"]),
        "frontier_w_lo_lw": max_abs(arm["frontier_w_lo_lw"], oracle_slsqp["frontier_w_lo_lw"]),
        "oos_ret_lo_lw": max_abs(arm["oos_ret"][3], oracle_slsqp["oos_ret"][3]),
        "oos_sharpe_lo_lw": abs(float(arm["oos_summary"][3, 2] - oracle_slsqp["oos_summary"][3, 2])),
    }
    parity_vs_neon_c = {
        "Sigma_LW_full": max_abs(arm["Sigma_LW_full"], csimd["Sigma_LW_full"]),
        "w_lo_gmvp_lw": max_abs(arm["w_lo_gmvp_lw"], csimd["w_lo_gmvp_lw"]),
        "frontier_w_lo_lw": max_abs(arm["frontier_w_lo_lw"], csimd["frontier_w_lo_lw"]),
        "rolling_delta_309": max_abs(arm["rolling_delta"], csimd["rolling_delta"]),
        "oos_ret_25956": max_abs(arm["oos_ret"], csimd["oos_ret"]),
        "oos_summary": max_abs(arm["oos_summary"], csimd["oos_summary"]),
    }
    parity_vs_scalar_c = {
        "Sigma_LW_full": max_abs(arm["Sigma_LW_full"], cscal["Sigma_LW_full"]),
        "w_lo_gmvp_lw": max_abs(arm["w_lo_gmvp_lw"], cscal["w_lo_gmvp_lw"]),
        "frontier_w_lo_lw": max_abs(arm["frontier_w_lo_lw"], cscal["frontier_w_lo_lw"]),
        "rolling_delta_309": max_abs(arm["rolling_delta"], cscal["rolling_delta"]),
        "oos_ret_25956": max_abs(arm["oos_ret"], cscal["oos_ret"]),
        "oos_summary": max_abs(arm["oos_summary"], cscal["oos_summary"]),
    }

    lw_max_err = max(
        parity_vs_sklearn_as["delta_full_lw"],
        parity_vs_sklearn_as["Sigma_LW_full"],
        parity_vs_sklearn_as["rolling_delta_309"],
    )
    unc_max_err = max(
        parity_vs_sklearn_as["w_gmvp_sample"],
        parity_vs_sklearn_as["w_tan_sample"],
        parity_vs_sklearn_as["w_gmvp_lw"],
        parity_vs_sklearn_as["w_tan_lw"],
        parity_vs_sklearn_as["mu_bl"],
        parity_vs_sklearn_as["Sigma_bl"],
        parity_vs_sklearn_as["w_bl"],
    )
    qp_exact_max_err = max(
        parity_vs_sklearn_as["w_lo_gmvp_lw"],
        parity_vs_sklearn_as["frontier_w_lo_lw"],
        parity_vs_sklearn_as["frontier_vol_lo_lw"],
    )
    qp_slsqp_vol_err = parity_vs_scipy_slsqp["frontier_vol_lo_lw"]
    qp_slsqp_wt_err = max(
        parity_vs_scipy_slsqp["w_lo_gmvp_lw"],
        parity_vs_scipy_slsqp["frontier_w_lo_lw"],
    )

    arm_bin_info = inspect_binary_disasm(arm_exe)
    arm_bin_info.update(inspect_macho_sections(arm_exe))
    csimd_bin_info = inspect_binary_disasm(csimd_exe)
    cscal_bin_info = inspect_binary_disasm(cscal_exe)

    timings = {
        "arm64_neon": summarize_ms(native_samples["arm64_neon"], n_windows),
        "c_neon_intrinsics": summarize_ms(native_samples["c_neon_intrinsics"], n_windows),
        "c_scalar_o3": summarize_ms(native_samples["c_scalar_o3"], n_windows),
        "python_sklearn_activeset": summarize_ms(py_as_ms, n_windows),
        "python_sklearn_scipy": summarize_ms(py_slsqp_ms, n_windows),
    }

    wall_cross_check = {}
    for key in ["arm64_neon", "c_neon_intrinsics", "c_scalar_o3"]:
        comp_med = timings[key]["median_ms"]
        wall_med = statistics.median(wall_samples[key])
        wall_cross_check[key] = {
            "compute_cntvct_median_ms": round(comp_med, 6),
            "subprocess_wall_median_ms": round(wall_med, 6),
            "launch_and_io_overhead_ms": round(wall_med - comp_med, 6),
        }

    arm_med = timings["arm64_neon"]["median_ms"]
    speedups = {
        "arm64_vs_c_neon": round(timings["c_neon_intrinsics"]["median_ms"] / arm_med, 3),
        "arm64_vs_c_scalar": round(timings["c_scalar_o3"]["median_ms"] / arm_med, 3),
        "arm64_vs_python_activeset": round(timings["python_sklearn_activeset"]["median_ms"] / arm_med, 1),
        "arm64_vs_python_sklearn_scipy": round(timings["python_sklearn_scipy"]["median_ms"] / arm_med, 1),
    }

    strat_names = ["Equal-Weight", "GMVP-Sample", "GMVP-LW", "Long-Only-LW"]
    oos_table = {}
    for i, nm in enumerate(strat_names):
        m, v, s, w = [float(x) for x in arm["oos_summary"][i]]
        oos_table[nm] = {
            "ann_return": round(m, 6),
            "ann_vol": round(v, 6),
            "ann_sharpe": round(s, 6),
            "final_wealth": round(w, 6),
        }

    cum_wealth = {}
    for i, nm in enumerate(strat_names):
        cw = np.cumprod(1.0 + arm["oos_ret"][i])
        step = inp["step"]
        monthly = [1.0] + [round(float(cw[(w + 1) * step - 1]), 6) for w in range(n_windows)]
        cum_wealth[nm] = monthly

    manifest = json.loads((REPO_ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    industries = manifest["industries"]
    bl_tilts = []
    for j, name in enumerate(industries):
        bl_tilts.append(
            {
                "industry": name,
                "pi_ann_pct": round(float(arm["pi_bl"][j] * 25200.0), 4),
                "mu_bl_ann_pct": round(float(arm["mu_bl"][j] * 25200.0), 4),
                "tilt_bps": round(float((arm["mu_bl"][j] - arm["pi_bl"][j]) * 2520000.0), 2),
                "w_lo_gmvp_pct": round(float(arm["w_lo_gmvp_lw"][j] * 100.0), 4),
            }
        )

    out = {
        "hardware": {
            "cpu": detect_cpu_brand(),
            "arch": platform.machine(),
            "os": f"macOS {platform.mac_ver()[0]}",
            "clang": detect_clang_version(),
            "arm64_cntfrq_hz": int(arm["cntfrq_hz"]),
            "c_cntfrq_hz": int(csimd["cntfrq_hz"]),
            "warmup_reps": int(args.warmup),
            "wall_clock_cross_check_ms": wall_cross_check,
        },
        "binary": {
            "path": "dist/portfolio_arm64",
            **arm_bin_info,
            "payload_bytes": arm_bin_info["code_bytes"] + arm_bin_info["rodata_bytes"],
            "c_neon_intrinsics_receipt": csimd_bin_info,
            "c_scalar_o3_receipt": cscal_bin_info,
        },
        "workload": {
            "dataset": "Kenneth French 49 Daily Industry Portfolios (2000-01-03 to 2026-10-30)",
            "T_days": int(inp["T"]),
            "N_assets": int(inp["N"]),
            "T_win": int(inp["T_win"]),
            "step_days": int(inp["step"]),
            "n_windows": int(n_windows),
            "n_oos_days": int(arm["n_oos"]),
            "oos_date_start": fmt_iso(dates[oos_start_idx]),
            "oos_date_end": fmt_iso(dates[oos_end_idx]),
            "trailing_unused_days": int(trailing_unused),
            "rebalancing_convention": "re-estimated every 21 trading days; daily rebalance to fixed target weights inside hold",
            "n_frontier": int(inp["n_frontier"]),
            "K_views": int(inp["K_views"]),
            "rf_ann_pct": round(inp["rf_daily"] * 25200.0, 4),
        },
        "timings_ms": timings,
        "speedups": speedups,
        "kkt_gaps": {
            "arm64_lo_gmvp_full": arm["kkt_gap_gmvp_full"],
            "arm64_frontier_max": arm["max_kkt_gap_frontier"],
            "arm64_rolling_309_max": arm["max_kkt_gap_rolling"],
            "scipy_slsqp_lo_gmvp_full": oracle_slsqp["kkt_gap_gmvp_full"],
            "scipy_slsqp_rolling_309_max": oracle_slsqp["max_kkt_gap_rolling"],
        },
        "parity": {
            "ledoit_wolf_max_abs_err": lw_max_err,
            "ledoit_wolf_parity_class": classify_parity(lw_max_err),
            "unconstrained_and_bl_max_abs_err": unc_max_err,
            "unconstrained_and_bl_parity_class": classify_parity(unc_max_err),
            "qp_vs_same_algo_activeset_port_max_abs_err": qp_exact_max_err,
            "qp_vs_same_algo_activeset_port_parity_class": classify_parity(qp_exact_max_err),
            "qp_vol_vs_scipy_slsqp_max_abs_err": qp_slsqp_vol_err,
            "qp_vol_vs_scipy_slsqp_parity_class": classify_parity(qp_slsqp_vol_err),
            "qp_weights_vs_scipy_slsqp_max_abs_err": qp_slsqp_wt_err,
            "qp_weights_vs_scipy_slsqp_parity_class": classify_parity(qp_slsqp_wt_err),
            "detail_vs_same_algo_activeset_port": parity_vs_sklearn_as,
            "detail_vs_scipy_slsqp": parity_vs_scipy_slsqp,
            "detail_vs_neon_c": parity_vs_neon_c,
            "detail_vs_scalar_c": parity_vs_scalar_c,
        },
        "full_sample": {
            "delta_lw": arm["delta_full"],
            "mu_lw_daily": arm["mu_lw_full"],
            "rolling_delta_min": float(np.min(arm["rolling_delta"])),
            "rolling_delta_mean": float(np.mean(arm["rolling_delta"])),
            "rolling_delta_max": float(np.max(arm["rolling_delta"])),
            "n_active_lo_gmvp": int(np.sum(arm["w_lo_gmvp_lw"] > 1e-10)),
        },
        "frontier": {
            "ret_ann_pct": [round(float(x * 25200.0), 6) for x in arm["frontier_ret"]],
            "vol_sample_ann_pct": [round(float(x * np.sqrt(252.0) * 100.0), 6) for x in arm["frontier_vol_sample"]],
            "vol_lw_ann_pct": [round(float(x * np.sqrt(252.0) * 100.0), 6) for x in arm["frontier_vol_lw"]],
            "vol_lo_lw_ann_pct": [round(float(x * np.sqrt(252.0) * 100.0), 6) for x in arm["frontier_vol_lo_lw"]],
        },
        "oos_backtest": {
            "summary": oos_table,
            "oos_monthly_dates": oos_monthly_dates,
            "cumulative_wealth_monthly": cum_wealth,
            "rolling_delta": [round(float(x), 6) for x in arm["rolling_delta"]],
        },
        "black_litterman_summary": bl_tilts,
    }

    out_path = REPO_ROOT / "data" / "benchmark_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("=== BENCHMARK SUMMARY ===")
    print(
        f"CPU: {out['hardware']['cpu']} | Binary: {arm_bin_info['total_bytes']} B "
        f"({arm_bin_info['code_bytes']}+{arm_bin_info['rodata_bytes']}={out['binary']['payload_bytes']} B payload, "
        f"{arm_bin_info['instruction_count']} insns, {arm_bin_info['neon_2d_opcode_count']} NEON .2d)"
    )
    for k, v in timings.items():
        print(
            f"  {k:26s}: median={v['median_ms']:9.3f} ms  stdev={v['stdev_ms']:7.3f} ms  "
            f"({v['windows_per_sec']:10.1f} win/s, reps={v['reps']})"
        )
    print(
        f"Speedups: vs NEON-C={speedups['arm64_vs_c_neon']}x | vs Scalar-C={speedups['arm64_vs_c_scalar']}x | "
        f"vs Py-ActiveSet={speedups['arm64_vs_python_activeset']}x | vs Py-SLSQP={speedups['arm64_vs_python_sklearn_scipy']}x"
    )
    print(
        f"Parity: LW={out['parity']['ledoit_wolf_parity_class']} ({lw_max_err:.2e}) | "
        f"Unc+BL={out['parity']['unconstrained_and_bl_parity_class']} ({unc_max_err:.2e}) | "
        f"QP-SameAlgo={out['parity']['qp_vs_same_algo_activeset_port_parity_class']} ({qp_exact_max_err:.2e}) | "
        f"QP-Vol-SLSQP={out['parity']['qp_vol_vs_scipy_slsqp_parity_class']} ({qp_slsqp_vol_err:.2e}) | "
        f"QP-Wts-SLSQP={out['parity']['qp_weights_vs_scipy_slsqp_parity_class']} ({qp_slsqp_wt_err:.2e})"
    )


if __name__ == "__main__":
    main()
