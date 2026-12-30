#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# Resolve a Python environment with the scientific/test stack (system python3 or uv)
if python3 -c "import pytest, numpy, scipy, sklearn, matplotlib" >/dev/null 2>&1; then
    PY_RUN=(python3)
elif command -v uv >/dev/null 2>&1; then
    PY_RUN=(uv run --no-project --with pytest --with numpy --with scipy --with scikit-learn --with matplotlib python3)
else
    echo "ERROR: Python environment missing pytest/numpy/scipy/scikit-learn/matplotlib and uv not found"
    exit 1
fi

echo "=== Gate 1: Pinned Dataset Integrity (READ-ONLY) ==="
"${PY_RUN[@]}" scripts/fetch_data.py --verify

echo "=== Gate 2: Build Raw ARM64+NEON Binary & Matched 4-Row C Baselines ==="
PYTHONPATH=. python3 silicon/build_portfolio.py
mkdir -p build
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/portfolio_c.c -lm -o build/portfolio_c
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/portfolio_c_simd.c -lm -o build/portfolio_c_simd
nm -u dist/portfolio_arm64
codesign -vvv dist/portfolio_arm64

echo "=== Gate 3: Binary Hygiene, Disassembly Safety & Leak Audit ==="
PYTHONPATH=. "${PY_RUN[@]}" -m pytest -q tests/test_binary_hygiene.py

echo "=== Gate 4: Strict FP64 Parity & Adversarial Safety Suite ==="
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=. "${PY_RUN[@]}" -m pytest -q tests/test_parity.py

echo "=== Gate 5: Linter & Local CI Hygiene Guard ==="
if command -v ruff >/dev/null 2>&1; then
    ruff check .
elif command -v uvx >/dev/null 2>&1; then
    uvx ruff check .
else
    echo "ERROR: ruff (or uvx ruff) is required for Gate 5 lint"
    exit 1
fi
if [ -d ".github/workflows" ]; then
    echo "ERROR: .github/workflows must not exist (CI Local rule)"
    exit 1
fi

echo "=== Gate 6: Benchmark JSON, Binary Receipt & Visual Consistency Check ==="
python3 - <<'PY'
import hashlib, json, pathlib, struct

b = json.loads(pathlib.Path("data/benchmark_results.json").read_text(encoding="utf-8"))
arm_bin = pathlib.Path("dist/portfolio_arm64")
actual_sha = hashlib.sha256(arm_bin.read_bytes()).hexdigest()
actual_sz = arm_bin.stat().st_size
assert b["binary"]["sha256"] == actual_sha, (
    f"benchmark_results.json binary sha256 mismatch: {b['binary']['sha256']} != {actual_sha}"
)
assert b["binary"]["total_bytes"] == actual_sz, (
    f"benchmark_results.json binary size mismatch: {b['binary']['total_bytes']} != {actual_sz}"
)

png = pathlib.Path("assets/portfolio_benchmark.png")
assert png.exists() and png.stat().st_size > 20000, "Missing or tiny benchmark PNG"
raw_png = png.read_bytes()
assert raw_png[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG magic"
w, h = struct.unpack(">II", raw_png[16:24])
assert w >= 2000 and h >= 1000, f"Unexpected PNG dimensions: {w}x{h}"

p = b["parity"]
def cls(e):
    return "A" if e < 1e-13 else ("B" if e < 1e-10 else ("C" if e < 1e-6 else "FAIL"))

assert p["ledoit_wolf_parity_class"] == cls(p["ledoit_wolf_max_abs_err"]) == "A"
assert p["unconstrained_and_bl_parity_class"] == cls(p["unconstrained_and_bl_max_abs_err"]) == "A"
assert p["qp_vs_same_algo_activeset_port_parity_class"] == cls(p["qp_vs_same_algo_activeset_port_max_abs_err"]) == "A"
assert p["qp_vol_vs_scipy_slsqp_parity_class"] == cls(p["qp_vol_vs_scipy_slsqp_max_abs_err"]) in ("A", "B")
assert p["qp_weights_vs_scipy_slsqp_parity_class"] == cls(p["qp_weights_vs_scipy_slsqp_max_abs_err"]) in ("A", "B", "C")

n_dates = len(b["oos_backtest"]["oos_monthly_dates"])
for strat, series in b["oos_backtest"]["cumulative_wealth_monthly"].items():
    assert len(series) == n_dates == b["workload"]["n_windows"] + 1, f"Date/wealth mismatch for {strat}"

print(
    f"  OK binary={actual_sz:,} B sha256={actual_sha[:12]}... | {png.name} ({w}x{h}, {png.stat().st_size:,} B) | "
    f"LW={p['ledoit_wolf_parity_class']} Unc+BL={p['unconstrained_and_bl_parity_class']} "
    f"QP-Port={p['qp_vs_same_algo_activeset_port_parity_class']} "
    f"QP-Vol-SLSQP={p['qp_vol_vs_scipy_slsqp_parity_class']} "
    f"QP-Wts-SLSQP={p['qp_weights_vs_scipy_slsqp_parity_class']}"
)
PY

echo "=== ALL 6 GATES PASSED ==="
