![portfolio-silicon header](assets/header.jpg)

# `portfolio-silicon`

**Markowitz Mean-Variance Frontier, Ledoit-Wolf (2004) Analytical Covariance Shrinkage, Black-Litterman Posterior, and Active-Set No-Short-Sale Simplex QP + 309-Window Rolling Backtest in Raw ARM64+NEON Machine Code.**

`dist/portfolio_arm64` is a **16,636-byte** standalone macOS ARM64 Mach-O executable emitted directly from raw 32-bit AArch64/NEON instruction words in Python (`silicon/build_portfolio.py`) — **zero C compiler, zero assembler, zero linker, zero `libc`/`libm` imports** (`nm -u` exits 0 with empty output; direct XNU `svc #0x80` syscalls and inline SHA-256 `LC_CODE_SIGNATURE`).

On Kenneth R. French's real **49 Daily Industry Portfolios** (`2000-01-03` to `2026-10-30`, `T = 6,748` trading days, `N = 49` assets, zero missing values), a single native invocation computes:
1. Full-sample mean, MLE covariance $S$, and exact **Ledoit-Wolf (2004) scaled-identity analytical shrinkage** ($\delta^*$, $\Sigma_{\text{LW}} = (1 - \delta^*)S + \delta^*\mu I$, matching `sklearn.covariance.LedoitWolf` to **`1.46e-16`**, Parity Class A).
2. Unconstrained Markowitz GMVP & Tangency portfolios for both $S$ and $\Sigma_{\text{LW}}$ plus **Black-Litterman (1992)** posterior returns, covariance, and weights (matching SciPy Cholesky to **`3.71e-14`**, Parity Class A).
3. Exact **No-Short-Sale Simplex QP** ($\min \frac{1}{2} w^\top \Sigma_{\text{LW}} w$ s.t. $\mathbf{1}^\top w = 1, w \ge 0$) and a **25-point Long-Only Efficient Frontier** via NEON pairwise SMO warm-up + exact Active-Set Cholesky KKT polish (max KKT gap **`3.49e-20`**, matching the exact KKT oracle to **`3.61e-15`**, Parity Class A; frontier volatility vs independent SciPy SLSQP **`3.03e-11`**, Parity Class B).
4. A **309-window monthly rolling out-of-sample backtest** (`T_win = 252`, `step = 21`, `6,489` out-of-sample trading days across 2001–2026) comparing Equal-Weight, GMVP-Sample, GMVP-LW, and Long-Only-LW — completing the entire pipeline in **21.04 ms** (`14,689 windows/sec`) on Apple M4.

![portfolio-silicon benchmark](assets/portfolio_benchmark.png)

---

## Primary-Source Dataset & Provenance

- **Source:** Kenneth R. French Data Library, Tuck School of Business at Dartmouth College — `49_Industry_Portfolios_Daily_CSV.zip` (`Average Value Weighted Returns -- Daily`, built from the `202610` CRSP database).
- **Panel:** `2000-01-03` through `2026-10-30` (`T = 6,748` daily observations across `N = 49` US industries, converted from percent to decimal returns, **0** missing `-99.99` codes).
- **Pinned SHA-256 Checksums (`data/manifest.json`, verified read-only by `scripts/verify.sh` Gate 1):**
  - Source ZIP: `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353`
  - `data/ff49_daily_2000_2026.csv` (`3,854,622 B`): `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951`
  - `data/ff49_daily.bin` (`2,700,976 B`, 16-byte aligned `stride_N = 50`): `44051384764fcfe7ee8a181e1aedc6b2e5877ca855e22be67875dda86111de26`

---

## Mathematical Specification

### 1. Ledoit & Wolf (2004) Scaled-Identity Shrinkage
Given centered returns $X \in \mathbb{R}^{T_w \times N}$ ($X_{tj} = R_{tj} - \bar{R}_j$) and MLE sample covariance $S = \frac{1}{T_w} X^\top X$, the target is the scaled identity $F = \mu_{\text{LW}} I_N$ with $\mu_{\text{LW}} = \operatorname{tr}(S) / N$:

$$\delta = \frac{1}{N} \| S - \mu_{\text{LW}} I_N \|_F^2, \qquad \beta_{\text{raw}} = \frac{1}{N T_w} \left( \frac{1}{T_w} \sum_{t=1}^{T_w} \| x_t \|_2^4 - \| S \|_F^2 \right), \qquad \delta^* = \frac{\min(\max(\beta_{\text{raw}}, 0), \delta)}{\delta}$$

$$\Sigma_{\text{LW}} = (1 - \delta^*) S + \delta^* \mu_{\text{LW}} I_N$$

Computing $\sum_t (\|x_t\|_2^2)^2$ inline during the 4-row blocked NEON outer-product pass requires zero extra passes over $X$ and matches `sklearn.covariance.LedoitWolf(assume_centered=False)` to machine precision (`1.46e-16` across all 309 rolling windows).

### 2. Black-Litterman (1992) Posterior (Woodbury Cholesky Form)
With equilibrium prior weights $w_{\text{mkt}} = \frac{1}{N}\mathbf{1}$, risk aversion $\delta_{\text{risk}} = 2.5$, uncertainty scalar $\tau = 0.05$, $K = 3$ linear views $(P, Q)$, and He & Litterman (1999) diagonal view uncertainty $\Omega = \operatorname{diag}(P(\tau S)P^\top)$:

$$\pi = \delta_{\text{risk}} \Sigma_{\text{LW}} w_{\text{mkt}}, \qquad A = \tau \Sigma_{\text{LW}} P^\top, \qquad B = P A + \Omega$$

$$\mu_{\text{BL}} = \pi + A B^{-1} (Q - P\pi), \qquad \Sigma_{\text{BL}} = (1 + \tau) \Sigma_{\text{LW}} - A B^{-1} A^\top$$

Factoring the $3 \times 3$ SPD matrix $B$ via Cholesky avoids inverting $\tau \Sigma_{\text{LW}}$ twice while remaining algebraically identical to the canonical inverse form.

### 3. No-Short-Sale Simplex QP & Efficient Frontier
For Long-Only GMVP ($\min \frac{1}{2} w^\top \Sigma_{\text{LW}} w$ s.t. $\mathbf{1}^\top w = 1, w \ge 0$):
- **Stage A (NEON Pairwise SMO):** Moves mass $\alpha = \min(w_i, (g_i - g_j) / (\Sigma_{ii} + \Sigma_{jj} - 2\Sigma_{ij}))$ from the worst active asset $i$ to the best asset $j$, updating $g \leftarrow g + \alpha(\Sigma_{:,j} - \Sigma_{:,i})$ with 128-bit NEON `fsub.2d` + `fmla.2d`.
- **Stage B (Exact Active-Set Cholesky Polish):** Solves the reduced KKT equality system $\Sigma_{AA} u_A = \mathbf{1}_A$ on active support $A$, drops any blocking variable along the feasible segment, adds the most negative dual violator, and certifies the exact duality gap $w^\top g - \min_k g_k < 10^{-10}$ (achieving **`1.36e-20`** full-sample and **`1.08e-19`** max across 309 windows).
- **25-Point Long-Only Frontier:** Sweeps target returns $r_m$ upward from $\mu_{\text{GMVP-LO}}$ to $\mu_{\text{GMVP-LO}} + 0.92(\max_i \mu_i - \mu_{\text{GMVP-LO}})$, warm-starting from exact feasible convex combinations and solving the 2-equality active-set KKT system on $\Sigma_{AA}$ (`max KKT gap = 3.49e-20`).

---

## Verified ARM64+NEON Machine Code (`otool -tvj dist/portfolio_arm64`)

`dist/portfolio_arm64` contains **2,632** raw 32-bit instructions (`10,528 B` code + `223 B` rodata = `16,636 B` total Mach-O) with **50** genuine 128-bit NEON `.2d` vector opcodes (`fmla.2d`, `fmls.2d`, `fadd.2d`, `fsub.2d`, `fmul.2d`, `dup.2d`, `faddp.2d`). Below is the verbatim `otool -tvj` disassembly of the 4-row blocked rank-1 outer-product inner loop (8 `fmla.2d` = 16 FP64 FMAs per single `ldp`/`stp` of `S[i, j..j+3]`):

| Address | Raw Hex | Disassembled ARM64+NEON Instruction | Role |
| :--- | :--- | :--- | :--- |
| `0x10000289c` | `acc15c16` | `ldp q22, q23, [x0], #0x20` | Load 4x FP64 centered returns row `t` |
| `0x1000028a0` | `acc16438` | `ldp q24, q25, [x1], #0x20` | Load 4x FP64 centered returns row `t+1` |
| `0x1000028a4` | `acc16c5a` | `ldp q26, q27, [x2], #0x20` | Load 4x FP64 centered returns row `t+2` |
| `0x1000028a8` | `acc1747c` | `ldp q28, q29, [x3], #0x20` | Load 4x FP64 centered returns row `t+3` |
| `0x1000028ac` | `4e76ce14` | `fmla.2d v20, v16, v22` | `S[i, j:j+2] += x_t[i] * x_t[j:j+2]` |
| `0x1000028b0` | `4e77ce15` | `fmla.2d v21, v16, v23` | `S[i, j+2:j+4] += x_t[i] * x_t[j+2:j+4]` |
| `0x1000028b4` | `4e78ce34` | `fmla.2d v20, v17, v24` | Row `t+1` fused multiply-accumulate |
| `0x1000028b8` | `4e79ce35` | `fmla.2d v21, v17, v25` | Row `t+1` upper pair FMA |
| `0x1000028bc` | `4e7ace54` | `fmla.2d v20, v18, v26` | Row `t+2` fused multiply-accumulate |
| `0x1000028c0` | `4e7bce55` | `fmla.2d v21, v18, v27` | Row `t+2` upper pair FMA |
| `0x1000028c4` | `4e7cce74` | `fmla.2d v20, v19, v28` | Row `t+3` fused multiply-accumulate |
| `0x1000028c8` | `4e7dce75` | `fmla.2d v21, v19, v29` | Row `t+3` upper pair FMA |
| `0x1000028cc` | `ac8155b4` | `stp q20, q21, [x13], #0x20` | Store 4x FP64 covariance accumulators |
| `0x10000222c` | `d5033fdf` | `isb` | Pipeline barrier before timer read |
| `0x100002230` | `d53be049` | `mrs x9, CNTVCT_EL0` | Hardware virtual timer counter read |
| `0x100002238` | `d53be00a` | `mrs x10, CNTFRQ_EL0` | Dynamic counter frequency read |

**Mach-O & Hardware Notes:**
- **`LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib`:** Apple's `dyld` requires every macOS Mach-O executable to declare `libSystem.B.dylib` in its load commands (`otool -L`). However, `nm -u dist/portfolio_arm64` exits 0 with **zero undefined symbols** — the binary never calls a single `libc` or `libm` routine; all I/O, memory allocation (`SYS_mmap`), and exit paths execute direct XNU `svc #0x80` traps.
- **Transcendental / FP Precision:** This kernel uses **zero** custom transcendental approximations — square roots use hardware IEEE-754 `FSQRT` ($\le 0.5$ ULP correctly rounded), and all dot products/cholesky/QP steps use IEEE-754 FP64 FMA/division.
- **Hardware Counter Resolution (`CNTVCT_EL0` / `CNTFRQ_EL0`):** Apple M1–M3 expose `CNTVCT_EL0` at 24 MHz (~41.7 ns resolution). On Apple M4 under macOS 27, processes stamped with the macOS 14.0 `LC_BUILD_VERSION` (such as `dist/portfolio_arm64`) read `CNTFRQ_EL0 = 24,000,000 Hz` (~41.7 ns), whereas `clang-21` binaries linked against the current SDK read `CNTFRQ_EL0 = 1,000,000,000 Hz` (1.0 ns). All native engines dynamically query `CNTFRQ_EL0` at runtime and convert ticks to milliseconds without hardcoding a clock rate.

---

## Benchmarks & FP64 Parity (Apple M4)

All native benchmarks run **15 interleaved equal-rep trials** (rotating execution order across every rep after 3 warm-ups) with identical input/output binary payloads and compute-only `CNTVCT_EL0` timing (allocations strictly outside the timer). The Python oracle runs **3 repetitions** with `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1` to eliminate BLAS thread-pool oversubscription on $49 \times 49$ matrices (running Python at its fastest honest configuration — 3.3x faster than default multi-threaded BLAS).

### Throughput & Latency (`data/benchmark_results.json`, Apple M4, macOS 27.3.1, Apple clang 21.0.0)

| Engine | Median (ms) | Mean (ms) | Min (ms) | Throughput (win/s) | Relative to ARM64 | Reps |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **NEON-Intrinsics C** (`4-row blocked`, `-O3 -mcpu=native`) | **17.955** | 21.406 | 17.913 | **17,209.3** | **1.17x faster** | 15 |
| **Raw ARM64+NEON** (`dist/portfolio_arm64`, 16.6 KB) | **21.036** | 25.231 | 20.890 | **14,689.3** | 1.00x (baseline) | 15 |
| **Scalar C** (`-O3 -mcpu=native`) | 27.343 | 33.506 | 26.703 | 11,301.0 | 1.30x slower | 15 |
| **Python Oracle** (`scikit-learn` + `SciPy SLSQP`, 1-thread BLAS) | 3,037.676 | 3,068.257 | 2,953.911 | 101.7 | 144.41x slower | 3 |

### Dynamically Computed FP64 Parity Audit

| Verification Target | Reference Oracle | Max Abs Error | Parity Class |
| :--- | :--- | ---: | :---: |
| Ledoit-Wolf $\delta^*$ (full sample + 309 windows) & $\Sigma_{\text{LW}}$ | `sklearn.covariance.LedoitWolf` | `1.46e-16` | **A** (`< 1e-13`) |
| Unconstrained GMVP, Tangency & Black-Litterman ($\pi, \mu_{\text{BL}}, \Sigma_{\text{BL}}, w_{\text{BL}}$) | `scipy.linalg.cho_solve` | `3.71e-14` | **A** (`< 1e-13`) |
| Long-Only GMVP & 25-Point Frontier Weights | Exact KKT Active-Set Oracle | `3.61e-15` | **A** (`< 1e-13`) |
| Long-Only Frontier Volatility (25 targets) | Independent `scipy.optimize` (`SLSQP`) | `3.03e-11` | **B** (`< 1e-10`) |
| 309-Window Out-of-Sample Returns (`25,956` strategy-days) | NEON-C / Exact KKT Oracle | `1.53e-16` / `1.98e-15` | **A** (`< 1e-13`) |
| Full-Sample / Frontier / 309-Window Max KKT Gap | Analytical primal-dual gap | `1.36e-20` / `3.49e-20` / `1.08e-19` | Exact |

---

## Empirical Finance Findings (FF49, 2001–2026)

### 309-Window Out-of-Sample Rolling Backtest (`T_win = 252`, `step = 21`, $r_f = 2.0\%$ ann.)

| Strategy | Ann. Return | Ann. Volatility | Ann. Sharpe | Final Wealth ($1) |
| :--- | ---: | ---: | ---: | ---: |
| **Long-Only-LW** (Simplex QP on $\Sigma_{\text{LW}}$) | 10.56% | 13.61% | **0.629** | $11.94 |
| **GMVP-LW** (Unconstrained $\Sigma_{\text{LW}}$) | 9.08% | **12.28%** | 0.576 | $8.52 |
| **GMVP-Sample** (Unconstrained $S$) | 8.92% | 12.61% | 0.549 | $8.09 |
| **Equal-Weight** ($1/49$) | **11.88%** | 19.50% | 0.506 | **$13.02** |

- **Ledoit-Wolf (2004) Effect:** Shrinking $S$ toward $\mu I$ (rolling $\delta^* \in [0.0147, 0.1062]$, mean $0.0305$) lowers realized out-of-sample annualized volatility from `12.61%` to `12.28%` while raising Sharpe from `0.549` to `0.576`.
- **Jagannathan & Ma (2003) Effect:** Imposing the no-short-sale constraint $w \ge 0$ on $\Sigma_{\text{LW}}$ acts as an implicit shrinkage regularizer, yielding the highest realized out-of-sample Sharpe ratio (**`0.629`**) across all four strategies. Full-sample Long-Only GMVP concentrates in 13 defensive industries led by `Food` (`29.30%`), `Drugs` (`12.30%`), `Beer` (`11.68%`), `Hshld` (`8.47%`), `Guns` (`8.37%`), and `Util` (`7.33%`).
- **Black-Litterman Posterior Tilts:** With the three views (`Chips+Softw` vs `Coal+Steel` $+3.5\%$, `Drugs+MedEq` vs `Autos+Aero` $+2.0\%$, defensive basket $+7.0\%$), posterior expected returns tilt `Drugs` `+94.8 bps`, `Beer` `+50.7 bps`, and `Food` `+37.1 bps`, while shifting cyclical commodities lower (`Coal` `-498.3 bps`, `Autos` `-313.2 bps`, `Steel` `-286.9 bps`) via cross-industry covariance propagation.

---

## Reproducing & Running Local Verification

```bash
# Run all 6 release gates (manifest SHA-256 check, ARM64 rebuild, C builds,
# binary hygiene + reg-31/leak scan, strict FP64 parity + adversarial safety,
# ruff lint + local CI guard, benchmark consistency):
./scripts/verify.sh

# Re-run the full interleaved benchmark and regenerate assets/portfolio_benchmark.png:
python3 scripts/benchmark.py --native-reps 15 --warmup 3 --python-reps 3
python3 scripts/plot_benchmark.py
```

---

## Scope, Limitations & Where We Lose

1. **Where NEON-Intrinsics C Beats Raw ARM64 (`17.96 ms` vs `21.04 ms`, `1.17x` faster):** When given the exact same 4-row blocked NEON algorithm (`baselines/c/portfolio_c_simd.c`), Apple `clang-21 -O3 -mcpu=native` beats our hand-emitted Mach-O binary by ~17% (`17.96 ms` vs `21.04 ms`). The gap comes from clang's global instruction scheduler, aggressive inlining of `_dot_neon` inside the $N = 49$ Cholesky and SMO loops (eliminating function call overhead on 309 windows), and loop-unrolled address arithmetic. Raw ARM64 still beats scalar `-O3` C by `1.30x` and Python `scikit-learn`/SciPy by `144.4x` while requiring zero compiler toolchain and fitting in `16.6 KB`.
2. **Platform & ABI Scope:** `dist/portfolio_arm64` targets macOS ARM64 (Apple Silicon) via Mach-O load commands and direct XNU `svc #0x80` syscall numbers. It is not portable to Linux ARM64 or x86-64 without replacing the Mach-O container and syscall ABI.
3. **Fixed Scratchpad Bounds:** The pre-allocated anonymous `SYS_mmap` scratchpad caps problem dimensions at `N <= 128`, `stride_N <= 128`, `K_views <= 16`, `n_frontier <= 64`, `T <= 100,000`, and rejects out-of-range, truncated, non-finite, or non-SPD inputs with deterministic non-zero exit codes.
4. **Shrinkage Target & Economic Assumptions:** This kernel implements Ledoit & Wolf's (2004) analytical scaled-identity target ($F = \mu I$, matching `sklearn.covariance.LedoitWolf`), not constant-correlation shrinkage (Ledoit & Wolf 2004 *JPM*) or nonlinear eigenvalue shrinkage (Ledoit & Wolf 2020 *AoS*). The 309-window rolling backtest measures gross daily returns without transaction costs, turnover penalties, or bid-ask spreads.
5. **SciPy `SLSQP` vs Exact KKT Active-Set:** Independent `scipy.optimize.minimize(..., method="SLSQP")` terminates at quadratic objective tolerance `ftol=1e-15`, which yields `~2e-12` KKT gaps and `~3.88e-8` weight differences versus the exact active-set Cholesky KKT solution (`1.36e-20` KKT gap), while agreeing on portfolio volatility to `3.03e-11` (Class B).

---

## References

- Markowitz, H. (1952). Portfolio Selection. *The Journal of Finance*, 7(1), 77–91.
- Black, F., & Litterman, R. (1992). Global Portfolio Optimization. *Financial Analysts Journal*, 48(5), 28–43.
- He, G., & Litterman, R. (1999). The Intuition Behind Black-Litterman Model Portfolios. *Goldman Sachs Investment Management Research*.
- Jagannathan, R., & Ma, T. (2003). Risk Reduction in Large Portfolios: Why Imposing the Wrong Constraints Helps. *The Journal of Finance*, 58(4), 1651–1683.
- Ledoit, O., & Wolf, M. (2004). A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices. *Journal of Multivariate Analysis*, 88(2), 365–411.
- French, K. R. (2026). *49 Industry Portfolios Daily*. Kenneth R. French Data Library, Tuck School of Business at Dartmouth.
