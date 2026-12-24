"""Python reference oracles for portfolio-silicon using scikit-learn & SciPy.

Uses:
  - sklearn.covariance.LedoitWolf (independent Ledoit & Wolf 2004 shrinkage oracle)
  - scipy.linalg.cho_factor / cho_solve (independent unconstrained Markowitz & BL oracle)
  - scipy.optimize.minimize (SLSQP) as an independent QP solver
  - Same-algorithm Python/SciPy Cholesky active-set reference port for like-for-like
    timing and bit-level algorithmic parity against the native active-set kernels.
"""

from __future__ import annotations

import argparse
import pathlib
import struct
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

IN_MAGIC = 0x504F525453494C31
OUT_MAGIC = 0x504F52544F555431


def load_input_bin(path: pathlib.Path) -> dict:
    raw = path.read_bytes()
    if len(raw) < 128:
        raise ValueError("Input binary too small for header")
    (
        magic,
        T,
        N,
        T_win,
        step,
        n_frontier,
        K_views,
        flags,
        rf_daily,
        tau,
        delta_risk,
        qp_tol,
        qp_max_iter,
        stride_N,
        _r1,
        _r2,
    ) = struct.unpack("<8Q4d4Q", raw[:128])
    if magic != IN_MAGIC:
        raise ValueError(f"Bad input magic: {magic:#x}")

    off = 128
    R_pad = np.frombuffer(raw, dtype="<f8", count=T * stride_N, offset=off).reshape(T, stride_N)
    off += T * stride_N * 8
    w_mkt = np.frombuffer(raw, dtype="<f8", count=stride_N, offset=off)[:N].copy()
    off += stride_N * 8
    P = np.frombuffer(raw, dtype="<f8", count=K_views * stride_N, offset=off).reshape(K_views, stride_N)[
        :, :N
    ].copy()
    off += K_views * stride_N * 8
    Q = np.frombuffer(raw, dtype="<f8", count=K_views, offset=off).copy()
    off += K_views * 8
    omega_diag = np.frombuffer(raw, dtype="<f8", count=K_views, offset=off).copy()
    off += K_views * 8
    if off != len(raw):
        raise ValueError(f"Payload length mismatch: expected {off}, got {len(raw)}")

    return {
        "T": T,
        "N": N,
        "T_win": T_win,
        "step": step,
        "n_frontier": n_frontier,
        "K_views": K_views,
        "rf_daily": rf_daily,
        "tau": tau,
        "delta_risk": delta_risk,
        "qp_tol": qp_tol,
        "qp_max_iter": qp_max_iter,
        "stride_N": stride_N,
        "R": R_pad[:, :N].copy(),
        "w_mkt": w_mkt,
        "P": P,
        "Q": Q,
        "omega_diag": omega_diag,
    }


def solve_lo_gmvp_scipy(Sigma: np.ndarray) -> tuple[np.ndarray, float]:
    """Solve min 0.5 w' Sigma w s.t. sum(w)=1, w>=0 via SciPy SLSQP + KKT gap."""
    N = Sigma.shape[0]
    w0 = np.full(N, 1.0 / N, dtype=np.float64)
    # Rescale objective by 1/mean(diag(Sigma)) so SLSQP ftol=1e-15 hits tight KKT
    scale = float(np.mean(np.diag(Sigma)))
    inv_scale = 1.0 / scale if scale > 0.0 else 1.0

    def fun(w: np.ndarray) -> float:
        return 0.5 * inv_scale * float(w @ (Sigma @ w))

    def jac(w: np.ndarray) -> np.ndarray:
        return inv_scale * (Sigma @ w)

    res = minimize(
        fun,
        w0,
        jac=jac,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * N,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(N)}],
        options={"ftol": 1e-15, "maxiter": 1000},
    )
    if not res.success:
        raise RuntimeError(f"SLSQP failed on LO-GMVP: {res.message}")
    w = np.maximum(res.x, 0.0)
    w /= np.sum(w)
    g = Sigma @ w
    gap = float(w @ g - np.min(g))
    return w, max(gap, 0.0)


def solve_lo_frontier_scipy(
    Sigma: np.ndarray, mu: np.ndarray, r_target: float, w_init: np.ndarray
) -> tuple[np.ndarray, float]:
    """Solve min 0.5 w' Sigma w s.t. sum(w)=1, mu'w=r_target, w>=0 via SciPy SLSQP."""
    N = Sigma.shape[0]
    scale = float(np.mean(np.diag(Sigma)))
    inv_scale = 1.0 / scale if scale > 0.0 else 1.0
    mu_scale = float(np.max(np.abs(mu)))
    inv_mu = 1.0 / mu_scale if mu_scale > 0.0 else 1.0

    def fun(w: np.ndarray) -> float:
        return 0.5 * inv_scale * float(w @ (Sigma @ w))

    def jac(w: np.ndarray) -> np.ndarray:
        return inv_scale * (Sigma @ w)

    res = minimize(
        fun,
        w_init,
        jac=jac,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * N,
        constraints=[
            {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(N)},
            {
                "type": "eq",
                "fun": lambda w: float(inv_mu * (mu @ w - r_target)),
                "jac": lambda w: inv_mu * mu,
            },
        ],
        options={"ftol": 1e-15, "maxiter": 1000},
    )
    if not res.success:
        raise RuntimeError(f"SLSQP failed on LO-Frontier r={r_target}: {res.message}")
    w = np.maximum(res.x, 0.0)
    w /= np.sum(w)
    # Compute reduced-cost KKT gap using active multipliers
    g = Sigma @ w
    active = w > 1e-10
    if np.sum(active) >= 2:
        A_mat = np.column_stack([np.ones(np.sum(active)), mu[active]])
        lam, *_ = np.linalg.lstsq(A_mat, g[active], rcond=None)
        s = g - lam[0] - lam[1] * mu
        gap = float(max(0.0, -np.min(s), np.max(np.abs(s[active]))))
    else:
        gap = 0.0
    return w, gap


def solve_lo_gmvp_active_set(Sigma: np.ndarray, tol: float = 1e-13) -> tuple[np.ndarray, float]:
    """Same-algorithm Python/SciPy Cholesky active-set reference port for LO-GMVP."""
    N = Sigma.shape[0]
    w = np.full(N, 1.0 / N, dtype=np.float64)
    g = Sigma @ w
    # Fast pairwise SMO warm-up
    for _ in range(1500):
        j = int(np.argmin(g))
        pos = np.where(w > 0.0)[0]
        i = int(pos[np.argmax(g[pos])])
        if g[i] - g[j] <= 1e-10:
            break
        d = Sigma[i, i] + Sigma[j, j] - 2.0 * Sigma[i, j]
        if d <= 0.0:
            break
        alpha = min(w[i], (g[i] - g[j]) / d)
        w[i] -= alpha
        w[j] += alpha
        g += alpha * (Sigma[:, j] - Sigma[:, i])

    active = w > 1e-12
    if not np.any(active):
        active[int(np.argmin(np.diag(Sigma)))] = True
    for _ in range(100):
        idx = np.where(active)[0]
        sub = Sigma[np.ix_(idx, idx)]
        c, low = cho_factor(sub)
        u = cho_solve((c, low), np.ones(len(idx)))
        w_star = u / np.sum(u)
        if np.min(w_star) < -1e-15:
            # Drop blocking constraint along feasible line from w[idx] to w_star
            w_cur = w[idx]
            neg = w_star < 0.0
            ratios = np.where(neg, w_cur / (w_cur - w_star), np.inf)
            k_drop = int(np.argmin(ratios))
            theta = float(ratios[k_drop])
            w[:] = 0.0
            w[idx] = np.maximum(w_cur + theta * (w_star - w_cur), 0.0)
            active[idx[k_drop]] = False
            w[idx[k_drop]] = 0.0
            continue
        w[:] = 0.0
        w[idx] = np.maximum(w_star, 0.0)
        w /= np.sum(w)
        g = Sigma @ w
        lam = float(w @ g)
        inactive = np.where(~active)[0]
        if len(inactive) == 0:
            break
        j_min = int(inactive[np.argmin(g[inactive])])
        if g[j_min] < lam - tol:
            active[j_min] = True
        else:
            break
    g = Sigma @ w
    gap = float(max(0.0, w @ g - np.min(g)))
    return w, gap


def solve_lo_frontier_active_set(
    Sigma: np.ndarray, mu: np.ndarray, r_target: float, w_init: np.ndarray, tol: float = 1e-13
) -> tuple[np.ndarray, float]:
    """Same-algorithm Python/SciPy Cholesky active-set reference port for 2-equality LO frontier QP.

    Centers and scales the return constraint around r_target to prevent determinant
    cancellation when asset expected returns are nearly equal, then independently
    verifies budget, target-return, nonnegativity, and KKT optimality conditions.
    """
    w = w_init.copy()
    active = w > 1e-14
    lam1 = 0.0
    lam2_hat = 0.0
    s_cur = 1.0
    for _ in range(200):
        idx = np.where(active)[0]
        if len(idx) < 2:
            raise RuntimeError("Degenerate active set (< 2 assets) in frontier QP")
        sub = Sigma[np.ix_(idx, idx)]
        mu_diff_a = mu[idx] - r_target
        s_a = float(np.max(np.abs(mu_diff_a)))
        if not (s_a > 0.0):
            raise RuntimeError("Zero return dispersion on active set in frontier QP")
        mu_a = mu_diff_a / s_a
        c_fac, low = cho_factor(sub)
        u = cho_solve((c_fac, low), np.ones(len(idx)))
        v = cho_solve((c_fac, low), mu_a)
        a = float(np.sum(u))
        b = float(np.sum(v))
        c = float(mu_a @ v)
        D = a * c - b * b
        if not (a > 1e-15 and c > 0.0 and D > 1e-30 and D > 1e-15 * a * c):
            raise RuntimeError("Degenerate active set in frontier QP")
        lam1 = c / D
        lam2_hat = -b / D
        s_cur = s_a
        w_star = lam1 * u + lam2_hat * v
        if np.min(w_star) < -1e-14:
            w_cur = w[idx]
            neg = w_star < 0.0
            ratios = np.where(neg, w_cur / (w_cur - w_star), np.inf)
            k_drop = int(np.argmin(ratios))
            theta = float(ratios[k_drop])
            if not (0.0 <= theta <= 1.0 + 1e-12):
                raise RuntimeError("Invalid step length in frontier QP")
            w[:] = 0.0
            w[idx] = np.maximum(w_cur + theta * (w_star - w_cur), 0.0)
            active[idx[k_drop]] = False
            w[idx[k_drop]] = 0.0
            continue
        w[:] = 0.0
        w[idx] = np.maximum(w_star, 0.0)
        g = Sigma @ w
        s = g - lam1 - lam2_hat * ((mu - r_target) / s_cur)
        inactive = np.where(~active)[0]
        if len(inactive) == 0:
            break
        j_min = int(inactive[np.argmin(s[inactive])])
        if s[j_min] < -tol:
            active[j_min] = True
        else:
            break
    g = Sigma @ w
    idx = np.where(active)[0]
    s = g - lam1 - lam2_hat * ((mu - r_target) / s_cur)
    gap = float(max(0.0, -np.min(s), np.max(np.abs(s[idx]))))
    w_sum_err = abs(float(np.sum(w)) - 1.0)
    ret_diff = abs(float(np.sum((mu - r_target) * w)))
    s_global = float(np.max(np.abs(mu - r_target)))
    if not (
        np.all(w >= 0.0)
        and w_sum_err < 1e-10
        and ret_diff < 1e-10
        and s_global > 0.0
        and ret_diff < 1e-10 * s_global
        and gap < 1e-10
    ):
        raise RuntimeError(
            f"Frontier QP failed KKT/primal certification: gap={gap:.2e}, "
            f"sum_err={w_sum_err:.2e}, ret_err={ret_diff:.2e}"
        )
    return w, gap


def run_oracle(inp: dict, use_scipy_qp: bool = True) -> dict:
    R = inp["R"]
    T, N = R.shape
    T_win = inp["T_win"]
    step = inp["step"]
    n_frontier = inp["n_frontier"]
    rf = inp["rf_daily"]
    tau = inp["tau"]
    delta_risk = inp["delta_risk"]
    w_mkt = inp["w_mkt"]
    P = inp["P"]
    Q = inp["Q"]
    omega_diag = inp["omega_diag"]

    t0 = time.perf_counter()

    # Part A: Full-sample analytics
    mu_full = np.mean(R, axis=0)
    X_full = R - mu_full
    S_full = (X_full.T @ X_full) / T
    lw_full = LedoitWolf(assume_centered=False).fit(R)
    delta_full = float(lw_full.shrinkage_)
    Sigma_LW_full = lw_full.covariance_.copy()
    mu_lw_full = float(np.trace(S_full) / N)

    ones = np.ones(N, dtype=np.float64)
    mu_bar = float(np.mean(mu_full))
    mu_scale = float(np.max(np.abs(mu_full - mu_bar)))
    if not (mu_scale > 1e-15):
        raise RuntimeError("Degenerate expected returns: zero dispersion across assets")
    mu_cs = (mu_full - mu_bar) / mu_scale

    cS = cho_factor(S_full)
    uS = cho_solve(cS, ones)
    vS = cho_solve(cS, mu_full - rf)
    vS_cs = cho_solve(cS, mu_cs)
    w_gmvp_sample = uS / np.sum(uS)
    w_tan_sample = vS / np.sum(vS)

    cLW = cho_factor(Sigma_LW_full)
    uLW = cho_solve(cLW, ones)
    vLW = cho_solve(cLW, mu_full - rf)
    vLW_cs = cho_solve(cLW, mu_cs)
    w_gmvp_lw = uLW / np.sum(uLW)
    w_tan_lw = vLW / np.sum(vLW)

    # Black-Litterman posterior (direct & Woodbury equivalent)
    pi_bl = delta_risk * (Sigma_LW_full @ w_mkt)
    A = tau * (Sigma_LW_full @ P.T)
    B = P @ A + np.diag(omega_diag)
    cB = cho_factor(B)
    mu_bl = pi_bl + A @ cho_solve(cB, Q - P @ pi_bl)
    Sigma_bl = (1.0 + tau) * Sigma_LW_full - A @ cho_solve(cB, A.T)
    Sigma_bl = 0.5 * (Sigma_bl + Sigma_bl.T)
    cBL = cho_factor(Sigma_bl)
    z_bl = cho_solve(cBL, mu_bl)
    w_bl = z_bl / np.sum(z_bl)

    # Long-Only GMVP
    if use_scipy_qp:
        w_lo_gmvp_lw, kkt_gap_gmvp_full = solve_lo_gmvp_scipy(Sigma_LW_full)
    else:
        w_lo_gmvp_lw, kkt_gap_gmvp_full = solve_lo_gmvp_active_set(Sigma_LW_full, inp["qp_tol"])

    # Frontier target grid
    r_min = float(mu_full @ w_lo_gmvp_lw)
    i_max = int(np.argmax(mu_full))
    r_max = r_min + 0.92 * (float(mu_full[i_max]) - r_min)
    frontier_ret = np.linspace(r_min, r_max, n_frontier, dtype=np.float64)

    # Analytical unconstrained frontiers (centered & scaled to avoid cancellation)
    aS, bS, cS_val = float(np.sum(uS)), float(np.sum(vS_cs)), float(mu_cs @ vS_cs)
    DS = aS * cS_val - bS * bS
    aL, bL, cL_val = float(np.sum(uLW)), float(np.sum(vLW_cs)), float(mu_cs @ vLW_cs)
    DL = aL * cL_val - bL * bL
    if not (DS > 1e-30 and DS > 1e-15 * aS * cS_val and DL > 1e-30 and DL > 1e-15 * aL * cL_val):
        raise RuntimeError("Degenerate unconstrained Markowitz frontier")

    r_hat = (frontier_ret - mu_bar) / mu_scale
    frontier_vol_sample = np.sqrt((aS * r_hat**2 - 2.0 * bS * r_hat + cS_val) / DS)
    frontier_vol_lw = np.sqrt((aL * r_hat**2 - 2.0 * bL * r_hat + cL_val) / DL)

    frontier_vol_lo_lw = np.zeros(n_frontier, dtype=np.float64)
    frontier_w_lo_lw = np.zeros((n_frontier, N), dtype=np.float64)
    frontier_w_lo_lw[0] = w_lo_gmvp_lw
    frontier_vol_lo_lw[0] = np.sqrt(float(w_lo_gmvp_lw @ (Sigma_LW_full @ w_lo_gmvp_lw)))
    max_kkt_gap_frontier = kkt_gap_gmvp_full

    w_prev = w_lo_gmvp_lw.copy()
    r_prev = r_min
    for m in range(1, n_frontier):
        rt = float(frontier_ret[m])
        theta = (rt - r_prev) / (float(mu_full[i_max]) - r_prev)
        w_feas = (1.0 - theta) * w_prev
        w_feas[i_max] += theta
        if use_scipy_qp:
            wm, gap_m = solve_lo_frontier_scipy(Sigma_LW_full, mu_full, rt, w_feas)
        else:
            wm, gap_m = solve_lo_frontier_active_set(Sigma_LW_full, mu_full, rt, w_feas, inp["qp_tol"])
        frontier_w_lo_lw[m] = wm
        frontier_vol_lo_lw[m] = np.sqrt(float(wm @ (Sigma_LW_full @ wm)))
        max_kkt_gap_frontier = max(max_kkt_gap_frontier, gap_m)
        w_prev = wm
        r_prev = rt

    # Part B: Rolling 309-window OOS backtest
    n_windows = (T - T_win) // step
    n_oos = n_windows * step
    if n_oos < 2:
        raise ValueError(f"Need at least 2 OOS observations for sample std, got {n_oos}")
    rolling_delta = np.zeros(n_windows, dtype=np.float64)
    rolling_kkt_gap = np.zeros(n_windows, dtype=np.float64)
    oos_ret = np.zeros((4, n_oos), dtype=np.float64)
    w_ew = np.full(N, 1.0 / N, dtype=np.float64)

    for w_idx in range(n_windows):
        t_start = w_idx * step
        sub = R[t_start : t_start + T_win]
        Xw = sub - np.mean(sub, axis=0)
        Sw = (Xw.T @ Xw) / T_win
        lww = LedoitWolf(assume_centered=False).fit(sub)
        rolling_delta[w_idx] = float(lww.shrinkage_)
        Slw = lww.covariance_

        u_s = cho_solve(cho_factor(Sw), ones)
        w_s = u_s / np.sum(u_s)
        u_l = cho_solve(cho_factor(Slw), ones)
        w_l = u_l / np.sum(u_l)
        if use_scipy_qp:
            w_lo, gap_w = solve_lo_gmvp_scipy(Slw)
        else:
            w_lo, gap_w = solve_lo_gmvp_active_set(Slw, inp["qp_tol"])
        rolling_kkt_gap[w_idx] = gap_w

        R_hold = R[t_start + T_win : t_start + T_win + step]
        s_off = w_idx * step
        oos_ret[0, s_off : s_off + step] = R_hold @ w_ew
        oos_ret[1, s_off : s_off + step] = R_hold @ w_s
        oos_ret[2, s_off : s_off + step] = R_hold @ w_l
        oos_ret[3, s_off : s_off + step] = R_hold @ w_lo

    oos_summary = np.zeros((4, 4), dtype=np.float64)
    for k in range(4):
        rk = oos_ret[k]
        mean_d = float(np.mean(rk))
        std_d = float(np.std(rk, ddof=1))
        ann_mean = 252.0 * mean_d
        ann_vol = np.sqrt(252.0) * std_d
        if not (ann_vol > 1e-15):
            raise ValueError(f"Degenerate zero-volatility OOS series for strategy {k}")
        ann_sharpe = (ann_mean - 252.0 * rf) / ann_vol
        wealth = float(np.prod(1.0 + rk))
        oos_summary[k] = [ann_mean, ann_vol, ann_sharpe, wealth]

    elapsed_s = time.perf_counter() - t0
    return {
        "T": T,
        "N": N,
        "stride_N": inp["stride_N"],
        "n_frontier": n_frontier,
        "n_windows": n_windows,
        "n_oos": n_oos,
        "K_views": inp["K_views"],
        "elapsed_ms": elapsed_s * 1000.0,
        "delta_full": delta_full,
        "mu_lw_full": mu_lw_full,
        "kkt_gap_gmvp_full": kkt_gap_gmvp_full,
        "max_kkt_gap_frontier": max_kkt_gap_frontier,
        "max_kkt_gap_rolling": float(np.max(rolling_kkt_gap)),
        "mu_full": mu_full,
        "S_full": S_full,
        "Sigma_LW_full": Sigma_LW_full,
        "w_gmvp_sample": w_gmvp_sample,
        "w_tan_sample": w_tan_sample,
        "w_gmvp_lw": w_gmvp_lw,
        "w_tan_lw": w_tan_lw,
        "w_lo_gmvp_lw": w_lo_gmvp_lw,
        "pi_bl": pi_bl,
        "mu_bl": mu_bl,
        "Sigma_bl": Sigma_bl,
        "w_bl": w_bl,
        "frontier_ret": frontier_ret,
        "frontier_vol_sample": frontier_vol_sample,
        "frontier_vol_lw": frontier_vol_lw,
        "frontier_vol_lo_lw": frontier_vol_lo_lw,
        "frontier_w_lo_lw": frontier_w_lo_lw,
        "rolling_delta": rolling_delta,
        "rolling_kkt_gap": rolling_kkt_gap,
        "oos_ret": oos_ret,
        "oos_summary": oos_summary,
    }


def parse_output_bin(path: pathlib.Path) -> dict:
    raw = path.read_bytes()
    if len(raw) < 128:
        raise ValueError("Output binary too short")
    (
        magic,
        T,
        N,
        stride_N,
        n_frontier,
        n_windows,
        n_oos,
        K_views,
        elapsed_ticks,
        cntfrq_hz,
        delta_full,
        mu_lw_full,
        kkt_gap_gmvp_full,
        max_kkt_gap_frontier,
        max_kkt_gap_rolling,
        _res,
    ) = struct.unpack("<10Q5dQ", raw[:128])
    if magic != OUT_MAGIC:
        raise ValueError(f"Bad output magic: {magic:#x}")

    off = 128

    def take(count: int, shape=None) -> np.ndarray:
        nonlocal off
        arr = np.frombuffer(raw, dtype="<f8", count=count, offset=off).copy()
        off += count * 8
        return arr.reshape(shape) if shape is not None else arr

    res = {
        "T": T,
        "N": N,
        "stride_N": stride_N,
        "n_frontier": n_frontier,
        "n_windows": n_windows,
        "n_oos": n_oos,
        "K_views": K_views,
        "elapsed_ticks": elapsed_ticks,
        "cntfrq_hz": cntfrq_hz,
        "elapsed_ms": (elapsed_ticks / cntfrq_hz) * 1000.0 if cntfrq_hz else 0.0,
        "delta_full": delta_full,
        "mu_lw_full": mu_lw_full,
        "kkt_gap_gmvp_full": kkt_gap_gmvp_full,
        "max_kkt_gap_frontier": max_kkt_gap_frontier,
        "max_kkt_gap_rolling": max_kkt_gap_rolling,
        "mu_full": take(N),
        "S_full": take(N * N, (N, N)),
        "Sigma_LW_full": take(N * N, (N, N)),
        "w_gmvp_sample": take(N),
        "w_tan_sample": take(N),
        "w_gmvp_lw": take(N),
        "w_tan_lw": take(N),
        "w_lo_gmvp_lw": take(N),
        "pi_bl": take(N),
        "mu_bl": take(N),
        "Sigma_bl": take(N * N, (N, N)),
        "w_bl": take(N),
        "frontier_ret": take(n_frontier),
        "frontier_vol_sample": take(n_frontier),
        "frontier_vol_lw": take(n_frontier),
        "frontier_vol_lo_lw": take(n_frontier),
        "frontier_w_lo_lw": take(n_frontier * N, (n_frontier, N)),
        "rolling_delta": take(n_windows),
        "rolling_kkt_gap": take(n_windows),
        "oos_ret": take(4 * n_oos, (4, n_oos)),
        "oos_summary": take(16, (4, 4)),
    }
    if off != len(raw):
        raise ValueError(f"Output binary size mismatch: parsed {off}, file {len(raw)}")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Python scikit-learn/SciPy portfolio oracle")
    parser.add_argument("input_bin", type=pathlib.Path)
    parser.add_argument("--active-set", action="store_true", help="Use active-set oracle instead of SLSQP")
    args = parser.parse_args()

    inp = load_input_bin(args.input_bin)
    res_scipy = run_oracle(inp, use_scipy_qp=True)
    res_as = run_oracle(inp, use_scipy_qp=False)

    print(f"SciPy+sklearn oracle: {res_scipy['elapsed_ms']:.2f} ms")
    print(f"Active-set+sklearn oracle: {res_as['elapsed_ms']:.2f} ms")
    print(
        f"Full-sample LW delta*={res_as['delta_full']:.12f}, "
        f"LO-GMVP KKT gap (AS)={res_as['kkt_gap_gmvp_full']:.2e}, (SLSQP)={res_scipy['kkt_gap_gmvp_full']:.2e}"
    )
    print(
        f"SLSQP vs Active-Set max weight diff: LO-GMVP={np.max(np.abs(res_scipy['w_lo_gmvp_lw'] - res_as['w_lo_gmvp_lw'])):.2e}, "
        f"Frontier={np.max(np.abs(res_scipy['frontier_w_lo_lw'] - res_as['frontier_w_lo_lw'])):.2e}, "
        f"FrontierVol={np.max(np.abs(res_scipy['frontier_vol_lo_lw'] - res_as['frontier_vol_lo_lw'])):.2e}"
    )
    print(
        f"Max KKT gap (Active-Set): frontier={res_as['max_kkt_gap_frontier']:.2e}, "
        f"rolling={res_as['max_kkt_gap_rolling']:.2e}"
    )
    names = ["Equal-Weight", "GMVP-Sample", "GMVP-LW", "Long-Only-LW"]
    print("\nOut-of-Sample 309-Window Rolling Backtest (2001-2026):")
    for i, nm in enumerate(names):
        m, v, s, w = res_as["oos_summary"][i]
        print(f"  {nm:14s}: AnnRet={m*100:6.2f}%  AnnVol={v*100:5.2f}%  Sharpe={s:5.3f}  Wealth=${w:6.2f}")


if __name__ == "__main__":
    main()
