"""Download and build the clean Kenneth French 49 Daily Industry Portfolios dataset.

Primary Source:
    Kenneth R. French Data Library (Tuck School of Business, Dartmouth College)
    https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip
    (Created using the 202610 CRSP database, value-weighted daily industry returns)

Academic Citations:
    - Markowitz, H. (1952). Portfolio Selection. Journal of Finance, 7(1), 77-91.
    - Ledoit, O., & Wolf, M. (2004). A Well-Conditioned Estimator for Large-Dimensional
      Covariance Matrices. Journal of Multivariate Analysis, 88(2), 365-411.
    - Black, F., & Litterman, R. (1992). Global Portfolio Optimization. Financial
      Analysts Journal, 48(5), 28-43.

Outputs (all LF-normalized):
    - data/ff49_daily_2000_2026.csv   (clean decimal daily returns, zero -99.99 missing codes)
    - data/ff49_daily.bin            (16-byte-aligned FP64 binary payload for ARM64 & C kernels)
    - data/manifest.json             (pinned SHA-256 checksums and provenance metadata)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import pathlib
import struct
import urllib.request
import zipfile
from datetime import datetime, timezone

import numpy as np

URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip"
MAGIC = 0x504F525453494C31  # "PORTSIL1"
START_DATE = 20000101
END_DATE = 20261031

T_WIN = 252
STEP = 21
N_FRONTIER = 25
K_VIEWS = 3
RF_DAILY = 0.02 / 252.0  # 2.0% annualized risk-free benchmark
TAU = 0.05  # He & Litterman (1999) uncertainty scaling
DELTA_RISK = 2.5  # He & Litterman (1999) market risk-aversion coefficient
QP_TOL = 1e-13
QP_MAX_ITER = 20000


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_ff49_vw_daily(zip_bytes: bytes) -> tuple[list[str], list[int], np.ndarray, str]:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_name = zf.namelist()[0]
        raw_text = zf.read(csv_name).decode("utf-8", errors="replace")

    lines = raw_text.splitlines()
    crsp_banner = lines[0].strip() if lines else ""

    # Locate the first table: "Average Value Weighted Returns -- Daily"
    start_idx = None
    for idx, line in enumerate(lines):
        if "Average Value Weighted Returns -- Daily" in line:
            start_idx = idx + 1
            break
    if start_idx is None:
        raise ValueError("Could not locate 'Average Value Weighted Returns -- Daily' header")

    header_cols = [c.strip() for c in lines[start_idx].split(",")[1:]]
    if len(header_cols) != 49:
        raise ValueError(f"Expected 49 industries, got {len(header_cols)}")

    dates: list[int] = []
    rows: list[list[float]] = []
    for line in lines[start_idx + 1 :]:
        s = line.strip()
        if not s or not s[0].isdigit():
            break
        parts = [p.strip() for p in s.split(",")]
        if len(parts) != 50:
            break
        dt = int(parts[0])
        if dt < START_DATE or dt > END_DATE:
            continue
        vals = [float(x) for x in parts[1:]]
        if any(v <= -99.0 for v in vals):
            raise ValueError(f"Unexpected missing value code (<= -99.0) on date {dt}")
        # Convert percent returns to decimal returns
        dates.append(dt)
        rows.append([v / 100.0 for v in vals])

    arr = np.asarray(rows, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values encountered in parsed returns")
    return header_cols, dates, arr, crsp_banner


def build_bl_inputs(
    industries: list[str], returns: np.ndarray, stride_n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """Construct transparent, economically motivated Black-Litterman views on FF49.

    Views (daily expected excess return scale, expressed cleanly from annualized bps):
      View 1 (Relative): Chips + Softw outperform Coal + Steel by +3.50% annualized
      View 2 (Relative): Drugs + MedEq outperform Autos + Aero by +2.00% annualized
      View 3 (Absolute): Util + Food + Hshld defensive basket yields +7.00% annualized
    View uncertainty Omega_diag is calibrated via He & Litterman (1999) proportional
    to diag(P (tau * Sigma_sample) P') with confidence scaling 1.0.
    """
    idx = {name: i for i, name in enumerate(industries)}
    n = len(industries)

    # Prior equilibrium weights: equal-weight benchmark 1/N (sum = 1.0)
    w_mkt = np.zeros(stride_n, dtype=np.float64)
    w_mkt[:n] = 1.0 / n

    P = np.zeros((K_VIEWS, stride_n), dtype=np.float64)
    # View 1: 0.5 Chips + 0.5 Softw - 0.5 Coal - 0.5 Steel = +3.5% / 252
    P[0, idx["Chips"]] = 0.5
    P[0, idx["Softw"]] = 0.5
    P[0, idx["Coal"]] = -0.5
    P[0, idx["Steel"]] = -0.5

    # View 2: 0.5 Drugs + 0.5 MedEq - 0.5 Autos - 0.5 Aero = +2.0% / 252
    P[1, idx["Drugs"]] = 0.5
    P[1, idx["MedEq"]] = 0.5
    P[1, idx["Autos"]] = -0.5
    P[1, idx["Aero"]] = -0.5

    # View 3: (1/3)(Util + Food + Hshld) = +7.0% / 252
    P[2, idx["Util"]] = 1.0 / 3.0
    P[2, idx["Food"]] = 1.0 / 3.0
    P[2, idx["Hshld"]] = 1.0 / 3.0

    Q = np.array([0.035 / 252.0, 0.020 / 252.0, 0.070 / 252.0], dtype=np.float64)

    # He & Litterman (1999) diagonal uncertainty Omega_kk = (P (tau Sigma_S) P')_kk
    X = returns - returns.mean(axis=0, keepdims=True)
    S = (X.T @ X) / returns.shape[0]
    P_sub = P[:, :n]
    omega_diag = np.diag(P_sub @ (TAU * S) @ P_sub.T).astype(np.float64)
    assert np.all(omega_diag > 0.0)

    view_meta = [
        {
            "id": 1,
            "type": "relative",
            "description": "0.5*Chips + 0.5*Softw - 0.5*Coal - 0.5*Steel = +3.50% ann.",
            "q_daily": float(Q[0]),
            "omega_diag": float(omega_diag[0]),
        },
        {
            "id": 2,
            "type": "relative",
            "description": "0.5*Drugs + 0.5*MedEq - 0.5*Autos - 0.5*Aero = +2.00% ann.",
            "q_daily": float(Q[1]),
            "omega_diag": float(omega_diag[1]),
        },
        {
            "id": 3,
            "type": "absolute",
            "description": "(Util + Food + Hshld)/3 = +7.00% ann.",
            "q_daily": float(Q[2]),
            "omega_diag": float(omega_diag[2]),
        },
    ]
    return w_mkt, P, Q, omega_diag, view_meta


def write_binary_payload(
    out_path: pathlib.Path,
    returns: np.ndarray,
    w_mkt: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    omega_diag: np.ndarray,
) -> dict:
    T, N = returns.shape
    stride_n = ((N + 1) // 2) * 2

    R_pad = np.zeros((T, stride_n), dtype="<f8")
    R_pad[:, :N] = returns

    header = struct.pack(
        "<8Q4d4Q",
        MAGIC,
        T,
        N,
        T_WIN,
        STEP,
        N_FRONTIER,
        K_VIEWS,
        0,  # flags
        RF_DAILY,
        TAU,
        DELTA_RISK,
        QP_TOL,
        QP_MAX_ITER,
        stride_n,
        0,
        0,
    )
    assert len(header) == 128

    payload = (
        header
        + R_pad.tobytes(order="C")
        + np.asarray(w_mkt, dtype="<f8").tobytes(order="C")
        + np.asarray(P, dtype="<f8").tobytes(order="C")
        + np.asarray(Q, dtype="<f8").tobytes(order="C")
        + np.asarray(omega_diag, dtype="<f8").tobytes(order="C")
    )
    out_path.write_bytes(payload)
    return {
        "path": out_path.as_posix(),
        "bytes": len(payload),
        "sha256": sha256_bytes(payload),
        "T": T,
        "N": N,
        "stride_N": stride_n,
        "T_win": T_WIN,
        "step": STEP,
        "n_windows": (T - T_WIN) // STEP,
        "n_frontier": N_FRONTIER,
        "K_views": K_VIEWS,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and pin Kenneth French 49 Daily Industry Portfolios")
    parser.add_argument("--zip-cache", type=pathlib.Path, default=None, help="Optional local zip cache path")
    args = parser.parse_args()

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    data_dir = repo_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    if args.zip_cache is not None and args.zip_cache.exists():
        zip_bytes = args.zip_cache.read_bytes()
    else:
        req = urllib.request.Request(URL, headers={"User-Agent": "portfolio-silicon/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            zip_bytes = resp.read()

    zip_sha256 = sha256_bytes(zip_bytes)
    industries, dates, returns, crsp_banner = parse_ff49_vw_daily(zip_bytes)
    T, N = returns.shape
    stride_n = ((N + 1) // 2) * 2

    # Write clean CSV with LF line endings
    csv_path = data_dir / "ff49_daily_2000_2026.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["date", *industries])
        for dt, row in zip(dates, returns):
            writer.writerow([dt, *[f"{v:.8f}" for v in row]])

    # Build BL inputs and binary payload
    w_mkt, P, Q, omega_diag, view_meta = build_bl_inputs(industries, returns, stride_n)
    bin_path = data_dir / "ff49_daily.bin"
    bin_meta = write_binary_payload(bin_path, returns, w_mkt, P, Q, omega_diag)

    manifest = {
        "dataset": "Kenneth R. French 49 Daily Industry Portfolios (Value-Weighted)",
        "source_url": URL,
        "source_banner": crsp_banner,
        "source_zip_sha256": zip_sha256,
        "fetched_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "date_start": dates[0],
        "date_end": dates[-1],
        "n_days": T,
        "n_industries": N,
        "stride_N": stride_n,
        "industries": industries,
        "missing_values_count": 0,
        "units": "daily decimal return (raw percentage / 100.0)",
        "parameters": {
            "T_win": T_WIN,
            "step": STEP,
            "n_windows": (T - T_WIN) // STEP,
            "n_frontier": N_FRONTIER,
            "K_views": K_VIEWS,
            "rf_daily": RF_DAILY,
            "tau": TAU,
            "delta_risk": DELTA_RISK,
            "qp_tol": QP_TOL,
            "qp_max_iter": QP_MAX_ITER,
        },
        "black_litterman_views": view_meta,
        "citations": [
            "Markowitz, H. (1952). Portfolio Selection. Journal of Finance, 7(1), 77-91.",
            "Ledoit, O., & Wolf, M. (2004). A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices. Journal of Multivariate Analysis, 88(2), 365-411.",
            "Black, F., & Litterman, R. (1992). Global Portfolio Optimization. Financial Analysts Journal, 48(5), 28-43.",
            "French, K. R. (2026). 49 Industry Portfolios Daily. Kenneth R. French Data Library, Tuck School of Business at Dartmouth.",
        ],
        "files": {
            "data/ff49_daily_2000_2026.csv": {
                "bytes": csv_path.stat().st_size,
                "sha256": sha256_file(csv_path),
            },
            "data/ff49_daily.bin": {
                "bytes": bin_meta["bytes"],
                "sha256": bin_meta["sha256"],
            },
        },
    }

    manifest_path = data_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Built dataset: T={T}, N={N} ({dates[0]}..{dates[-1]}), "
        f"windows={bin_meta['n_windows']}, bin={bin_meta['bytes']} B, "
        f"bin_sha256={bin_meta['sha256'][:16]}..."
    )


if __name__ == "__main__":
    main()
