"""Generate publication-grade dark editorial figure `assets/portfolio_benchmark.png`.

Reads `data/benchmark_results.json` and `data/manifest.json` 1:1 (zero hardcoded
data values or synthetic date axes).
Layout:
  - Panel A (Left Top):    49-Industry Efficient Frontier (Sample vs Ledoit-Wolf vs Long-Only)
  - Panel B (Left Bottom): 309-Window Out-of-Sample Cumulative Wealth (actual trading dates)
  - Panel C (Right):       Matched Workload Throughput & Latency + FP64 Parity & KKT Audit Box
"""

from __future__ import annotations

import datetime
import json
import os
import pathlib
import tempfile

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

BG = "#0B101B"
PANEL = "#121A2B"
GRID = "#23304A"
TEXT = "#E8EEF7"
MUTED = "#94A3B8"
CYAN = "#38BDF8"
EMERALD = "#34D399"
AMBER = "#FBBF24"
ROSE = "#FB7185"
VIOLET = "#A78BFA"
ORANGE = "#FB923C"


def yyyymmdd_to_decimal_year(s: str) -> float:
    d = datetime.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
    start = datetime.date(d.year, 1, 1)
    end = datetime.date(d.year + 1, 1, 1)
    return d.year + (d - start).days / (end - start).days


def main() -> None:
    bench = json.loads((REPO_ROOT / "data" / "benchmark_results.json").read_text(encoding="utf-8"))
    manifest = json.loads((REPO_ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(15.5, 9.0), dpi=200, facecolor=BG)
    gs = gridspec.GridSpec(
        2,
        2,
        width_ratios=[1.12, 1.08],
        height_ratios=[1.0, 1.05],
        wspace=0.28,
        hspace=0.35,
        left=0.06,
        right=0.97,
        top=0.88,
        bottom=0.095,
    )

    cpu = bench["hardware"]["cpu"]
    n_win = bench["workload"]["n_windows"]
    b_bytes = bench["binary"]["total_bytes"]
    neon_n = bench["binary"]["neon_2d_opcode_count"]
    fig.suptitle(
        "portfolio-silicon  |  Markowitz Frontier, Ledoit-Wolf (2004), Black-Litterman & Rolling Simplex QP in Raw ARM64 NEON",
        color=TEXT,
        fontsize=13.5,
        fontweight="bold",
        x=0.06,
        y=0.958,
        ha="left",
    )
    fig.text(
        0.06,
        0.922,
        f"Kenneth French 49 Daily Industry Portfolios (2000–2026, T={bench['workload']['T_days']:,}, {n_win} windows)  •  "
        f"{cpu}  •  {b_bytes:,} B zero-libc Mach-O ({neon_n} NEON .2d opcodes)",
        color=MUTED,
        fontsize=9.5,
        ha="left",
    )

    # ---------- Panel A (Left Top): Efficient Frontier ----------
    ax_fr = fig.add_subplot(gs[0, 0], facecolor=PANEL)
    fr = bench["frontier"]
    ret = np.array(fr["ret_ann_pct"])
    v_s = np.array(fr["vol_sample_ann_pct"])
    v_lw = np.array(fr["vol_lw_ann_pct"])
    v_lo = np.array(fr["vol_lo_lw_ann_pct"])

    ax_fr.plot(v_s, ret, color=ROSE, lw=2.1, ls="--", label="Unconstrained Sample S")
    ax_fr.plot(v_lw, ret, color=CYAN, lw=2.1, alpha=0.9, label="Unconstrained Ledoit-Wolf (2004)")
    ax_fr.plot(v_lo, ret, color=EMERALD, lw=2.6, label="Long-Only Simplex QP (Ledoit-Wolf)")
    ax_fr.scatter([v_lo[0]], [ret[0]], color=AMBER, s=60, zorder=5, edgecolor=BG, linewidth=1.2)
    ax_fr.annotate(
        f"Long-Only GMVP\n{v_lo[0]:.2f}% vol, {ret[0]:.2f}% ret",
        xy=(v_lo[0], ret[0]),
        xytext=(v_lo[0] + 0.75, ret[0] + 2.35),
        color=AMBER,
        fontsize=8.3,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.1, "connectionstyle": "arc3,rad=0.12"},
    )

    ax_fr.set_title(
        "A. 49-Industry Efficient Frontier (Annualized, Full Sample 2000–2026)",
        color=TEXT,
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax_fr.set_xlabel("Annualized Volatility (%)", color=MUTED, fontsize=9)
    ax_fr.set_ylabel("Annualized Return (%)", color=MUTED, fontsize=9)
    ax_fr.set_xlim(min(v_s) - 0.35, max(v_lo) + 0.45)
    ax_fr.set_ylim(min(ret) - 0.6, max(ret) + 0.7)
    ax_fr.grid(True, color=GRID, lw=0.6, alpha=0.8)
    ax_fr.tick_params(colors=MUTED, labelsize=8.5)
    for sp in ax_fr.spines.values():
        sp.set_color(GRID)
    ax_fr.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8.0)

    # ---------- Panel B (Left Bottom): Cumulative Out-of-Sample Wealth ----------
    ax_w = fig.add_subplot(gs[1, 0], facecolor=PANEL)
    cw = bench["oos_backtest"]["cumulative_wealth_monthly"]
    summ = bench["oos_backtest"]["summary"]
    raw_dates = bench["oos_backtest"]["oos_monthly_dates"]
    years = np.array([yyyymmdd_to_decimal_year(d) for d in raw_dates], dtype=np.float64)

    styles = [
        ("Long-Only-LW", EMERALD, 2.4, "-"),
        ("Equal-Weight", AMBER, 1.9, "-"),
        ("GMVP-LW", CYAN, 2.0, "-"),
        ("GMVP-Sample", ROSE, 1.8, "--"),
    ]
    for nm, col, lw, ls in styles:
        s = summ[nm]
        lbl = f"{nm:12s} (Sharpe {s['ann_sharpe']:.3f}, Vol {s['ann_vol']*100:.1f}%, ${s['final_wealth']:.2f})"
        ax_w.plot(years, cw[nm], color=col, lw=lw, ls=ls, label=lbl)

    oos_s = bench["workload"]["oos_date_start"]
    oos_e = bench["workload"]["oos_date_end"]
    ax_w.set_title(
        f"B. {n_win}-Window OOS Wealth ($1, {oos_s} to {oos_e}, daily rebal.)",
        color=TEXT,
        fontsize=10.3,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax_w.set_xlabel("Actual Trading Date (YYYY)", color=MUTED, fontsize=9)
    ax_w.set_ylabel("Cumulative Wealth ($)", color=MUTED, fontsize=9)
    ax_w.set_xlim(float(years[0]) - 0.3, float(years[-1]) + 0.4)
    ax_w.set_ylim(0.5, max(cw["Equal-Weight"]) * 1.15)
    ax_w.grid(True, color=GRID, lw=0.6, alpha=0.8)
    ax_w.tick_params(colors=MUTED, labelsize=8.5)
    for sp in ax_w.spines.values():
        sp.set_color(GRID)
    ax_w.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=7.6)

    # ---------- Panel C (Right): Matched Workload Throughput & Latency ----------
    ax_b = fig.add_subplot(gs[:, 1], facecolor=PANEL)
    tim = bench["timings_ms"]
    entries = [
        ("Raw ARM64+NEON\n(Zero-libc Mach-O)", tim["arm64_neon"]["median_ms"], tim["arm64_neon"]["windows_per_sec"], EMERALD),
        ("NEON-Intrinsics C\n(4-row blocked, -O3)", tim["c_neon_intrinsics"]["median_ms"], tim["c_neon_intrinsics"]["windows_per_sec"], CYAN),
        ("Scalar C (4-row)\n(-O3 -mcpu=native)", tim["c_scalar_o3"]["median_ms"], tim["c_scalar_o3"]["windows_per_sec"], AMBER),
        ("Python Active-Set\n(same-algo port)", tim["python_sklearn_activeset"]["median_ms"], tim["python_sklearn_activeset"]["windows_per_sec"], ORANGE),
        ("Python SciPy SLSQP\n(independent solver)", tim["python_sklearn_scipy"]["median_ms"], tim["python_sklearn_scipy"]["windows_per_sec"], ROSE),
    ]
    labels = [e[0] for e in entries]
    med_ms = [e[1] for e in entries]
    win_s = [e[2] for e in entries]
    cols = [e[3] for e in entries]
    y_pos = np.arange(len(entries), dtype=float)

    bars = ax_b.barh(y_pos, win_s, color=cols, height=0.52, edgecolor=BG, linewidth=1.0)
    ax_b.set_xscale("log")
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(labels, color=TEXT, fontsize=8.4, fontweight="bold")
    # Extra space below bar 4 exclusively for the Parity & KKT Audit card (zero overlap)
    ax_b.set_ylim(6.75, -0.55)
    ax_b.set_xlim(1.0, max(win_s) * 280.0)
    ax_b.set_xlabel("Rolling Backtest Throughput (windows / sec, log scale)", color=MUTED, fontsize=9.2)
    ax_b.set_title(
        f"C. Matched Full-Pipeline Throughput ({n_win} Windows + Frontier + BL)",
        color=TEXT,
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax_b.grid(True, axis="x", which="major", color=GRID, lw=0.6, alpha=0.8)
    ax_b.tick_params(colors=MUTED, labelsize=8.5)
    for sp in ax_b.spines.values():
        sp.set_color(GRID)

    arm_ms = med_ms[0]
    for bar, ms, ws in zip(bars, med_ms, win_s):
        ratio = ms / arm_ms
        if abs(ratio - 1.0) < 1e-9:
            rel_str = "baseline"
        elif ratio >= 1.0:
            rel_str = f"{ratio:,.2f}x slower"
        else:
            rel_str = f"{1.0/ratio:,.2f}x faster"
        ms_str = f"{ms:,.2f} ms" if ms < 1000.0 else f"{ms/1000.0:,.2f} s"
        ax_b.text(
            ws * 1.25,
            bar.get_y() + bar.get_height() / 2.0,
            f"{ws:,.0f} win/s\n{ms_str} ({rel_str})",
            va="center",
            ha="left",
            color=TEXT,
            fontsize=8.0,
            fontweight="bold",
        )

    par = bench["parity"]
    kkt = bench["kkt_gaps"]
    callout = (
        f"FP64 Parity & KKT Verification ({cpu})\n"
        f"• Ledoit-Wolf vs sklearn     : {par['ledoit_wolf_max_abs_err']:.2e}  (Class {par['ledoit_wolf_parity_class']})\n"
        f"• Unconstrained + BL (SciPy) : {par['unconstrained_and_bl_max_abs_err']:.2e}  (Class {par['unconstrained_and_bl_parity_class']})\n"
        f"• QP vs Active-Set Port      : {par['qp_vs_same_algo_activeset_port_max_abs_err']:.2e}  (Class {par['qp_vs_same_algo_activeset_port_parity_class']})\n"
        f"• QP Vol vs SciPy SLSQP      : {par['qp_vol_vs_scipy_slsqp_max_abs_err']:.2e}  (Class {par['qp_vol_vs_scipy_slsqp_parity_class']})\n"
        f"• QP Wts vs SciPy SLSQP      : {par['qp_weights_vs_scipy_slsqp_max_abs_err']:.2e}  (Class {par['qp_weights_vs_scipy_slsqp_parity_class']})\n"
        f"• Max KKT gap (309 win)      : {kkt['arm64_rolling_309_max']:.2e}  |  Reps: {tim['arm64_neon']['reps']} native / {tim['python_sklearn_scipy']['reps']} Py"
    )
    ax_b.text(
        0.03,
        0.028,
        callout,
        transform=ax_b.transAxes,
        color=TEXT,
        fontsize=7.5,
        family="monospace",
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.52", "facecolor": BG, "edgecolor": VIOLET, "linewidth": 1.0, "alpha": 0.96},
    )

    fig.text(
        0.06,
        0.022,
        f"Source: {manifest['dataset']} ({manifest['source_banner']}). "
        f"Native timing: compute-only CNTVCT_EL0 (allocations outside timer); Python: time.perf_counter() incl. array allocs; "
        f"rf={bench['workload']['rf_ann_pct']:.1f}% ann. constant.",
        color=MUTED,
        fontsize=7.7,
        ha="left",
    )

    out_png = REPO_ROOT / "assets" / "portfolio_benchmark.png"
    fig.savefig(out_png, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_png} ({out_png.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
