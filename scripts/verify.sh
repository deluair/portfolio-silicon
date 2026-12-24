#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== Gate 1: Pinned Dataset Integrity (READ-ONLY) ==="
python3 - <<'PY'
import hashlib, json, pathlib
m = json.loads(pathlib.Path("data/manifest.json").read_text(encoding="utf-8"))
for rel, meta in m["files"].items():
    p = pathlib.Path(rel)
    assert p.exists(), f"Missing {rel}"
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    sz = p.stat().st_size
    assert h == meta["sha256"] and sz == meta["bytes"], f"Mismatch on {rel}: {h} ({sz}) != {meta}"
    print(f"  OK {rel}: {sz:,} B sha256={h[:16]}...")
PY

echo "=== Gate 2: Build Raw ARM64+NEON Binary & Matched C Baselines ==="
PYTHONPATH=. python3 silicon/build_portfolio.py
mkdir -p build
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/portfolio_c.c -lm -o build/portfolio_c
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/portfolio_c_simd.c -lm -o build/portfolio_c_simd
nm -u dist/portfolio_arm64
codesign -vvv dist/portfolio_arm64

echo "=== Gate 3: Binary Hygiene, Disassembly Safety & Leak Audit ==="
PYTHONPATH=. python3 -m pytest -q tests/test_binary_hygiene.py

echo "=== Gate 4: Strict FP64 Parity & Adversarial Safety Suite ==="
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=. python3 -m pytest -q tests/test_parity.py

echo "=== Gate 5: Linter & Local CI Cost Guard ==="
if command -v ruff >/dev/null 2>&1; then
    ruff check .
else
    echo "  ruff not installed; skipping lint"
fi
if [ -d ".github/workflows" ]; then
    echo "ERROR: .github/workflows must not exist (CI Local rule)"
    exit 1
fi
if [ -x "$HOME/dotfiles/bin/gh-actions-cost-guard" ] && gh auth status >/dev/null 2>&1; then
    "$HOME/dotfiles/bin/gh-actions-cost-guard" .
fi

echo "=== Gate 6: Benchmark JSON & Visual Consistency Check ==="
python3 - <<'PY'
import json, pathlib
b = json.loads(pathlib.Path("data/benchmark_results.json").read_text(encoding="utf-8"))
png = pathlib.Path("assets/portfolio_benchmark.png")
assert png.exists() and png.stat().st_size > 20000, "Missing or tiny benchmark PNG"
p = b["parity"]
def cls(e):
    return "A" if e < 1e-13 else ("B" if e < 1e-10 else ("C" if e < 1e-6 else "FAIL"))
assert p["ledoit_wolf_parity_class"] == cls(p["ledoit_wolf_max_abs_err"]) == "A"
assert p["unconstrained_and_bl_parity_class"] == cls(p["unconstrained_and_bl_max_abs_err"]) == "A"
assert p["qp_vs_exact_kkt_oracle_parity_class"] == cls(p["qp_vs_exact_kkt_oracle_max_abs_err"]) == "A"
assert p["qp_vol_vs_scipy_slsqp_parity_class"] == cls(p["qp_vol_vs_scipy_slsqp_max_abs_err"]) in ("A", "B")
print(
    f"  OK benchmark_results.json & {png.name} ({png.stat().st_size:,} B) | "
    f"LW={p['ledoit_wolf_parity_class']} Unc+BL={p['unconstrained_and_bl_parity_class']} "
    f"QP-Exact={p['qp_vs_exact_kkt_oracle_parity_class']} QP-Vol-SLSQP={p['qp_vol_vs_scipy_slsqp_parity_class']}"
)
PY

echo "=== ALL 6 GATES PASSED ==="
