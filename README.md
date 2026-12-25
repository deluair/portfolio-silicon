![portfolio-silicon header](assets/header.jpg)

# `portfolio-silicon`

**Markowitz Mean-Variance Frontier, Ledoit-Wolf (2004) Analytical Covariance Shrinkage, Black-Litterman Posterior, and Active-Set No-Short-Sale Simplex QP + 309-Window Rolling Backtest in Raw ARM64+NEON Machine Code.**

`dist/portfolio_arm64` is a **16,636-byte** standalone macOS ARM64 Mach-O executable emitted directly from raw 32-bit AArch64/NEON instruction words in Python (`silicon/build_portfolio.py`) — **zero C compiler, zero assembler, zero linker, zero `libc`/`libm` imports** (`nm -u` exits 0 with empty output; direct XNU `svc #0x80` syscalls and inline SHA-256 `LC_CODE_SIGNATURE`).

On Kenneth R. French's real **49 Daily Industry Portfolios** (`2000-01-03` to `2026-10-30`, `T = 6,748` trading days, `N = 49` assets, zero missing values), a single native invocation computes:
1. Full-sample mean, MLE covariance $S$, and exact **Ledoit-Wolf (2004) scaled-identity analytical shrinkage** ($\delta^*$, $\Sigma_{\text{LW}} = (1 - \delta^*)S + \delta^*\mu I$, matching `sklearn.covariance.LedoitWolf` to **`1.67e-16`**, Parity Class A).
2. Unconstrained Markowitz GMVP & Tangency portfolios for both $S$ and $\Sigma_{\text{LW}}$ plus **Black-Litterman (1992)** posterior returns, covariance, and weights (matching SciPy Cholesky to **`3.11e-15`**, Parity Class A).
3. Exact **No-Short-Sale Simplex QP** ($\min \frac{1}{2} w^\top \Sigma_{\text{LW}} w$ s.t. $\mathbf{1}^\top w = 1, w \ge 0$) and a **25-point Long-Only Efficient Frontier** via NEON pairwise SMO warm-up + centered-and-scaled Active-Set Cholesky KKT polish (max KKT gap **`3.57e-20`**; matching our same-algorithm Python/SciPy active-set port to **`6.35e-16`**, Parity Class A; matching independent `scipy.optimize` `SLSQP` to **`1.94e-11`** on frontier volatility, Parity Class B, and **`5.74e-8`** on weights, Parity Class C).
4. A **309-window rolling out-of-sample backtest** (`T_win = 252`, `step = 21`, `6,489` out-of-sample trading days from **`2001-01-02` through `2026-10-21`**, leaving `7` trailing days outside the complete 21-day block grid; weights re-estimated every 21 trading days with **daily rebalancing back to target weights** inside each 21-day hold) comparing Equal-Weight, GMVP-Sample, GMVP-LW, and Long-Only-LW — completing the entire pipeline in **14.80 ms** (`20,878 windows/sec`) on Apple M5 Max.

![portfolio-silicon benchmark](assets/portfolio_benchmark.png)

---

## Primary-Source Dataset & Provenance

- **Source:** Kenneth R. French Data Library, Tuck School of Business at Dartmouth College — `49_Industry_Portfolios_Daily_CSV.zip` (`Average Value Weighted Returns -- Daily`, built from the `202610` CRSP database).
- **Panel:** `2000-01-03` through `2026-10-30` (`T = 6,748` daily observations across `N = 49` US industries, converted from percent to decimal returns, **0** missing `-99.99` codes).
- **Pinned SHA-256 Checksums (`data/manifest.json`, verified read-only by `scripts/verify.sh` Gate 1; `scripts/fetch_data.py` refuses to overwrite pins on upstream changes unless `--update-pin` is passed explicitly):**
  - Source ZIP: `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353`
  - `data/ff49_daily_2000_2026.csv` (`3,854,622 B`): `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951`
  - `data/ff49_daily.bin` (`2,700,976 B`, 16-byte aligned `stride_N = 50`): `44051384764fcfe7ee8a181e1aedc6b2e5877ca855e22be67875dda86111de26`

---

## Mathematical Specification

### 1. Ledoit & Wolf (2004) Scaled-Identity Shrinkage
Given centered returns $X \in \mathbb{R}^{T_w \times N}$ ($X_{tj} = R_{tj} - \bar{R}_j$) and MLE sample covariance $S = \frac{1}{T_w} X^\top X$, the target is the scaled identity $F = \mu_{\text{LW}} I_N$ with $\mu_{\text{LW}} = \operatorname{tr}(S) / N$:

$$\delta = \frac{1}{N} \| S - \mu_{\text{LW}} I_N \|_F^2, \qquad \beta_{\text{raw}} = \frac{1}{N T_w} \left( \frac{1}{T_w} \sum_{t=1}^{T_w} \| x_t \|_2^4 - \| S \|_F^2 \right), \qquad \delta^* = \frac{\min(\max(\beta_{\text{raw}}, 0), \delta)}{\delta}$$

$$\Sigma_{\text{LW}} = (1 - \delta^*) S + \delta^* \mu_{\text{LW}} I_N$$

Computing $\sum_t (\|x_t\|_2^2)^2$ inline during the 4-row blocked NEON centering pass strictly excludes padding columns `N..stride_N-1`, requires zero extra passes over $X$, and matches `sklearn.covariance.LedoitWolf(assume_centered=False)` to machine precision (`1.67e-16` across full sample and all 309 rolling windows).

### 2. Black-Litterman (1992) Posterior (Woodbury Cholesky Form)
With equilibrium prior weights $w_{\text{mkt}} = \frac{1}{N}\mathbf{1}$, risk aversion $\delta_{\text{risk}} = 2.5$, uncertainty scalar $\tau = 0.05$, $K = 3$ linear views $(P, Q)$, and He & Litterman (1999) diagonal view uncertainty $\Omega = \operatorname{diag}(P(\tau S)P^\top)$:

$$\pi = \delta_{\text{risk}} \Sigma_{\text{LW}} w_{\text{mkt}}, \qquad A = \tau \Sigma_{\text{LW}} P^\top, \qquad B = P A + \Omega$$

$$\mu_{\text{BL}} = \pi + A B^{-1} (Q - P\pi), \qquad \Sigma_{\text{BL}} = (1 + \tau) \Sigma_{\text{LW}} - A B^{-1} A^\top$$

Factoring the $3 \times 3$ SPD matrix $B$ via Cholesky avoids inverting $\tau \Sigma_{\text{LW}}$ twice while remaining algebraically identical to the canonical inverse form.

### 3. No-Short-Sale Simplex QP & Efficient Frontier
For Long-Only GMVP ($\min \frac{1}{2} w^\top \Sigma_{\text{LW}} w$ s.t. $\mathbf{1}^\top w = 1, w \ge 0$):
- **Stage A (NEON Pairwise SMO):** Moves mass $\alpha = \min(w_i, (g_i - g_j) / (\Sigma_{ii} + \Sigma_{jj} - 2\Sigma_{ij}))$ from the worst active asset $i$ to the best asset $j$, updating $g \leftarrow g + \alpha(\Sigma_{:,j} - \Sigma_{:,i})$ with 128-bit NEON `fsub.2d` + `fmla.2d`.
- **Stage B (Exact Active-Set Cholesky Polish):** Solves the reduced KKT equality system $\Sigma_{AA} u_A = \mathbf{1}_A$ on active support $A$, drops any blocking variable along the feasible segment, adds the most negative dual violator, and independently certifies $w \ge 0$, $|\mathbf{1}^\top w - 1| < 10^{-10}$, and duality gap $w^\top g - \min_k g_k < 10^{-10}$ (achieving **`1.36e-20`** full-sample and **`1.08e-19`** max across 309 windows).
- **25-Point Long-Only Frontier:** Sweeps target returns $r_m$ upward from $\mu_{\text{GMVP-LO}}$ to $\mu_{\text{GMVP-LO}} + 0.92(\max_i \mu_i - \mu_{\text{GMVP-LO}})$, centering and scaling the active return constraint $\hat{\mu}_A = (\mu_A - r_m) / \max_{r \in A} |\mu_r - r_m|$ to prevent determinant cancellation when expected returns are nearly equal, and independently certifies $w \ge 0$, budget $|\mathbf{1}^\top w - 1| < 10^{-10}$, target return (both absolute and scaled), and reduced-cost KKT gap $< 10^{-10}$ (`max KKT gap = 3.57e-20`).

---

## Verified ARM64+NEON Machine Code (`otool -tvj dist/portfolio_arm64`)

`dist/portfolio_arm64` contains **2,888** raw 32-bit instructions: **`11,552 B`** `__text` code + **`231 B`** `__const` rodata = **`11,783 B`** payload (**`16,636 B`** signed Mach-O file including headers, page alignment, and inline SHA-256 `LC_CODE_SIGNATURE`; SHA-256 `59ac0620c3ed...`). It emits **130** genuine 128-bit NEON `.2d` vector opcodes (`fmla.2d`, `fmls.2d`, `fadd.2d`, `fsub.2d`, `fmul.2d`, `dup.2d`, `faddp.2d`, `movi.2d`; zero `eor.16b`). Below is the verbatim `otool -tvj` disassembly of the 4-row blocked rank-1 outer-product inner loop (8 indexed `fmla.2d` = 16 FP64 FMAs per single `ldp`/`stp` of `S[i, j..j+3]`, bottom-tested single branch):

| Address | Raw Hex | Disassembled ARM64+NEON Instruction | Role |
| :--- | :--- | :--- | :--- |
| `0x100002af0` | `ad4055b4` | `ldp q20, q21, [x13]` | Load 4x FP64 covariance accumulators |
| `0x100002af4` | `acc15c16` | `ldp q22, q23, [x0], #0x20` | Load 4x FP64 centered returns row `t` |
| `0x100002af8` | `acc16438` | `ldp q24, q25, [x1], #0x20` | Load 4x FP64 centered returns row `t+1` |
| `0x100002afc` | `acc16c5a` | `ldp q26, q27, [x2], #0x20` | Load 4x FP64 centered returns row `t+2` |
| `0x100002b00` | `acc1747c` | `ldp q28, q29, [x3], #0x20` | Load 4x FP64 centered returns row `t+3` |
| `0x100002b04` | `4fd012d4` | `fmla.2d v20, v22, v16[0]` | `S[i, j:j+2] += x_t[i] * x_t[j:j+2]` |
| `0x100002b08` | `4fd012f5` | `fmla.2d v21, v23, v16[0]` | `S[i, j+2:j+4] += x_t[i] * x_t[j+2:j+4]` |
| `0x100002b0c` | `4fd11314` | `fmla.2d v20, v24, v17[0]` | Row `t+1` indexed fused multiply-accumulate |
| `0x100002b10` | `4fd11335` | `fmla.2d v21, v25, v17[0]` | Row `t+1` upper pair FMA |
| `0x100002b14` | `4fd21354` | `fmla.2d v20, v26, v18[0]` | Row `t+2` indexed fused multiply-accumulate |
| `0x100002b18` | `4fd21375` | `fmla.2d v21, v27, v18[0]` | Row `t+2` upper pair FMA |
| `0x100002b1c` | `4fd31394` | `fmla.2d v20, v28, v19[0]` | Row `t+3` indexed fused multiply-accumulate |
| `0x100002b20` | `4fd313b5` | `fmla.2d v21, v29, v19[0]` | Row `t+3` upper pair FMA |
| `0x100002b24` | `ac8155b4` | `stp q20, q21, [x13], #0x20` | Store 4x FP64 covariance accumulators |
| `0x100002b28` | `f10011ce` | `subs x14, x14, #0x4` | Decrement remaining 4-wide count |
| `0x100002b2c` | `54fffe22` | `b.hs 0x100002af0` | Bottom-tested single loop branch |
| `0x1000023a0` | `d5033fdf` | `isb` | Pipeline barrier before timer read |
| `0x1000023a4` | `d53be049` | `mrs x9, CNTVCT_EL0` | Hardware virtual timer counter read |
| `0x1000023ac` | `d53be00a` | `mrs x10, CNTFRQ_EL0` | Dynamic counter frequency read |

**Mach-O & Hardware Notes:**
- **`LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib`:** Apple's `dyld` requires every macOS Mach-O executable to declare `libSystem.B.dylib` in its load commands (`otool -L`). However, `nm -u dist/portfolio_arm64` exits 0 with **zero undefined symbols** — the binary never calls a single `libc` or `libm` routine; all I/O, memory allocation (`SYS_mmap`), and exit paths execute direct XNU `svc #0x80` traps.
- **Transcendental / FP Precision:** This kernel uses **zero** custom transcendental approximations — square roots use hardware IEEE-754 `FSQRT` ($\le 0.5$ ULP correctly rounded), and all dot products, Cholesky solves, and QP steps use IEEE-754 FP64 FMA/division.
- **Hardware Counter Resolution & Wall-Clock Cross-Check (`CNTVCT_EL0` / `CNTFRQ_EL0`):** Under macOS 27 on Apple M5 Max, processes stamped with the macOS 14.0 `LC_BUILD_VERSION` (`dist/portfolio_arm64`) read `CNTFRQ_EL0 = 24,000,000 Hz` (~41.7 ns resolution), whereas `clang-21` binaries linked against the current SDK read `CNTFRQ_EL0 = 1,000,000,000 Hz` (1.0 ns). All native engines query `CNTFRQ_EL0` dynamically at runtime. Subprocess `time.perf_counter()` wall-clock cross-checks recorded in `data/benchmark_results.json` confirm consistent process-launch + I/O overhead across both clock domains (`3.49 ms` for ARM64 at 24 MHz vs `3.65 ms` and `3.63 ms` for the 1 GHz C binaries).

---

## Benchmarks & FP64 Parity (Apple M5 Max)

All native benchmarks run **15 interleaved equal-rep trials** (rotating execution order across every rep after **8 warm-up passes** so P-core frequency settles before measurement; residual stdev `0.04–0.10 ms`) with identical 4-row blocked outer-product algorithms, identical input/output binary payloads, and compute-only `CNTVCT_EL0` timing (allocations strictly outside the timer). Both Python configurations run **3 repetitions** via `time.perf_counter()` (which includes NumPy/SciPy array allocations inside the function call) with `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1` explicitly enforced to avoid BLAS thread-pool contention on $49 \times 49$ matrices.

### Throughput & Latency (`data/benchmark_results.json`, Apple M5 Max, macOS 27.3.1, Apple clang 21.0.0)

| Engine | Median (ms) | Mean (ms) | Stdev (ms) | Min (ms) | Throughput (win/s) | Relative to ARM64 | Reps |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Raw ARM64+NEON** (`dist/portfolio_arm64`, `16.6 KB`, 130 `.2d` ops) | **14.800** | 14.822 | 0.065 | 14.769 | **20,877.7** | **1.00x (baseline)** | 15 |
| **NEON-Intrinsics C** (`4-row blocked`, `-O3 -mcpu=native`, 467 `.2d` ops) | **15.952** | 15.953 | 0.044 | 15.904 | **19,370.6** | **1.08x slower** | 15 |
| **Scalar C** (`4-row blocked`, `-O3 -mcpu=native`, clang auto-vec 427 `.2d` ops) | **17.745** | 17.747 | 0.096 | 17.630 | **17,413.2** | **1.20x slower** | 15 |
| **Python Active-Set** (`sklearn` + `SciPy` same-algorithm port, 1-thread BLAS) | 195.198 | 195.134 | 5.335 | 189.766 | 1,583.0 | 13.19x slower | 3 |
| **Python SciPy SLSQP** (independent `sklearn` + `SciPy SLSQP`, 1-thread BLAS) | 2,391.338 | 2,386.116 | 13.815 | 2,370.452 | 129.2 | 161.57x slower | 3 |

### Lower-Tail Two-Sided Audit Receipt (Apple M5 Max, Dec 25, 2026)

| Audit Field | Verified Value |
| :--- | :--- |
| **`arm64_ms`** | **`14.800 ms`** (`stdev = 0.065 ms`, 15 interleaved reps; pre-fix live M5 Max baseline was `19.171 ms`) |
| **`fair_c_ms`** | **`15.952 ms`** (`stdev = 0.044 ms`, Apple clang 21.0.0 `-O3 -mcpu=native`, strict IEEE-754) |
| **`live_ratio`** (`fair_c / arm64`) | **`1.078x`** (pre-fix live M5 Max was `0.833x`; isolated `movi.2d #0` fix alone moved quiet runs from `0.832x` to `1.048x`) |
| **`prior_ratio`** | **`0.830x`** (`15.779 ms / 19.011 ms` on Apple M5) |
| **`asm_handicap_found`** | **`YES`** — (1) `57` `eor.16b v, v, v` zeroing ops did not break register dependencies on Apple Silicon, stalling every Cholesky `j`-iteration behind the prior 10-cycle `fdiv d1, d1, d2` (`roll_chol` dropped `6.75 ms -> 3.63 ms`, `-46%`, from `movi.2d #0` alone); (2) top-tested double-branch hot loops; (3) `~1.8M` redundant `mul` row-offset calculations + `bl _dot_neon` call overhead in Cholesky/matvec; (4) redundant `dup.2d` vs indexed `fmla.2d`/`fmls.2d` |
| **`c_ffast_math_check`** | **`CLEAN`** — both C baselines compile with `-O3 -mcpu=native -Wall -Wextra -Werror` (zero `-ffast-math`, zero `frecpe`/`frsqrte`); ARM64 vs NEON-C max abs error is `0.0` on `Sigma_LW_full` & `w_lo_gmvp_lw` and `1.53e-16` across all 25,956 OOS returns |
| **`verdict`** | **`FIXED_TO_PARITY_PLUS`** (`0.830x LLVM_WINS -> 1.078x ARM64_EDGE`, strict IEEE-754 FP64 Class A parity preserved, `scripts/verify.sh` 6/6 gates PASS) |

### Dynamically Computed FP64 Parity Audit

| Verification Target | Reference Oracle | Max Abs Error | Parity Class |
| :--- | :--- | ---: | :---: |
| Ledoit-Wolf $\delta^*$ (full sample + 309 windows) & $\Sigma_{\text{LW}}$ | Independent `sklearn.covariance.LedoitWolf` | `1.67e-16` | **A** (`< 1e-13`) |
| Unconstrained GMVP, Tangency & Black-Litterman ($\pi, \mu_{\text{BL}}, \Sigma_{\text{BL}}, w_{\text{BL}}$) | Independent `scipy.linalg.cho_solve` | `3.11e-15` | **A** (`< 1e-13`) |
| Long-Only GMVP & 25-Point Frontier Weights | Same-algorithm Python/SciPy active-set port | `6.35e-16` | **A** (`< 1e-13`) |
| Long-Only Frontier Volatility (25 targets) | Independent `scipy.optimize` (`SLSQP`) | `1.94e-11` | **B** (`< 1e-10`) |
| Long-Only GMVP & 25-Point Frontier Weights | Independent `scipy.optimize` (`SLSQP`) | `5.74e-8` (GMVP & frontier) | **C** (`< 1e-6`) |
| 309-Window Out-of-Sample Returns (`25,956` strategy-days) | NEON-C / Scalar-C / Active-Set Port | `1.53e-16` / `1.64e-15` / `5.34e-16` | **A** (`< 1e-13`) |
| Full-Sample / Frontier / 309-Window Max KKT Gap | Analytical primal-dual gap | `1.36e-20` / `3.57e-20` / `1.08e-19` | Exact |

---

## Empirical Finance Findings (FF49, `2001-01-02` to `2026-10-21`)

### 309-Window Rolling Out-of-Sample Backtest (`T_win = 252`, `step = 21`, daily rebalancing to target weights, constant $r_f = 2.0\%$ ann.)

| Strategy | Ann. Return | Ann. Volatility | Ann. Sharpe | Final Wealth ($1) |
| :--- | ---: | ---: | ---: | ---: |
| **Long-Only-LW** (Simplex QP on $\Sigma_{\text{LW}}$) | 10.56% | 13.61% | **0.629** | $11.94 |
| **GMVP-LW** (Unconstrained $\Sigma_{\text{LW}}$) | 9.08% | **12.28%** | 0.576 | $8.52 |
| **GMVP-Sample** (Unconstrained $S$) | 8.92% | 12.61% | 0.549 | $8.09 |
| **Equal-Weight** ($1/49$) | **11.88%** | 19.50% | 0.506 | **$13.02** |

- **Ledoit-Wolf (2004) Effect:** Shrinking $S$ toward $\mu I$ (rolling $\delta^* \in [0.0147, 0.1062]$, mean $0.0305$) lowers realized out-of-sample annualized volatility from `12.61%` (`GMVP-Sample`) to `12.28%` (`GMVP-LW`) and raises point-estimate Sharpe from `0.549` to `0.576`.
- **No-Short-Sale Constraint vs Jagannathan & Ma (2003):** On this 49-industry panel, imposing $w \ge 0$ on $\Sigma_{\text{LW}}$ **raised** realized volatility to `13.61%` (above both unconstrained `GMVP-LW` at `12.28%` and `GMVP-Sample` at `12.61%`). The higher point-estimate Sharpe ratio (`0.629`) comes from higher realized mean return (`10.56%` vs `9.08%`), not from variance reduction. Full-sample Long-Only GMVP concentrates in 13 defensive industries led by `Food` (`29.30%`), `Drugs` (`12.30%`), `Beer` (`11.68%`), `Hshld` (`8.47%`), `Guns` (`8.37%`), and `Util` (`7.33%`). Note that the `0.03–0.08` Sharpe differences across strategies are point estimates without standard errors or formal Jobson-Korkie-Memmel / Ledoit-Wolf (2008) Sharpe-difference hypothesis tests.
- **Black-Litterman Posterior Tilts:** With the three views (`Chips+Softw` vs `Coal+Steel` $+3.5\%$, `Drugs+MedEq` vs `Autos+Aero` $+2.0\%$, defensive basket $+7.0\%$), the largest positive expected-return tilts are `Drugs` (`+94.8 bps`), `MedEq` (`+71.4 bps`), `Beer` (`+50.7 bps`), `Hshld` (`+46.1 bps`), and `Food` (`+37.1 bps`), while cyclical commodities tilt down (`Coal` `-498.3 bps`, `Autos` `-313.2 bps`, `Steel` `-286.9 bps`, `Mines` `-250.4 bps`). Notably, `Chips` tilts down **`-23.3 bps`** despite its bullish relative view (`View 1`) because its high covariance with cyclical industries propagates the negative cross-industry adjustment from `Coal`, `Steel`, and `Autos`.

---

## Reproducing & Running Local Verification

```bash
# Run all 6 release gates (pinned manifest SHA-256 check, ARM64 rebuild,
# 4-row blocked C builds, binary hygiene + reg-31/leak scan, strict FP64 parity
# + deterministic exit-code adversarial tests, ruff lint + zero-workflow guard,
# benchmark/binary receipt consistency):
./scripts/verify.sh

# Re-run the full interleaved benchmark and regenerate assets/portfolio_benchmark.png:
python3 scripts/benchmark.py --native-reps 15 --warmup 8 --python-reps 3
python3 scripts/plot_benchmark.py
```

---

## Scope, Limitations & Where We Lose

1. **Raw ARM64 vs. Compiled C (`14.80 ms` ARM64 vs `15.95 ms` NEON-C and `17.75 ms` Scalar-C):** Prior to the Dec 25, 2026 two-sided microarchitectural audit, raw ARM64 trailed NEON-C (`19.01 ms` vs `15.78 ms`, `0.83x`) because `eor.16b v, v, v` did not break register dependencies on Apple Silicon (stalling Cholesky iterations on the preceding `fdiv`), compounded by top-tested double-branch loops and redundant `mul`/call overhead. Replacing `eor.16b` with `movi.2d #0`, converting Cholesky and matvec to zero-spill leaf routines with running row pointers, and using indexed `fmla.2d`/`fmls.2d` + bottom-tested loops moved raw ARM64 to `14.80 ms` (`1.08x` faster than NEON-C, `1.20x` faster than auto-vec Scalar C, `13.2x` faster than Python/SciPy active-set, and `161.6x` faster than independent `sklearn` + `SciPy SLSQP`) inside the exact same `16,636 B` binary. Even so, ~99% of the end-to-end gain over SciPy comes from the active-set QP algorithm and native NEON vectorization rather than raw assembly.
2. **Platform & ABI Scope:** `dist/portfolio_arm64` targets macOS ARM64 (Apple Silicon) via Mach-O load commands and direct XNU `svc #0x80` syscall numbers. It is not portable to Linux ARM64 or x86-64 without replacing the Mach-O container and syscall ABI.
3. **Fixed Scratchpad Bounds & Deterministic Exit Codes:** The pre-allocated anonymous `SYS_mmap` scratchpad caps problem dimensions at `N <= 128`, `stride_N <= 128`, `K_views <= 16`, `n_frontier <= 64`, `T <= 100,000`, and requires `n_oos >= 2`. All three native binaries reject invalid/adversarial inputs with matching deterministic exit codes: `1` (bad argc), `2` (I/O or `<128 B` header), `3` (bad magic/bounds/size/`n_oos < 2`/NaN/Inf/non-positive parameter), `4`/`5` (output open/write), `6` (allocation failure), `11` (non-SPD Cholesky pivot `<= 1e-15` or degenerate zero-dispersion returns), `12` (LO-GMVP KKT/primal failure), `13` (LO-Frontier infeasible/degenerate or primal/dual KKT failure), and `14` (zero-volatility OOS series). Note that the `1e-10` KKT guard and `1e-15` Cholesky pivot floor are absolute tolerances calibrated to daily return scale rather than covariance-norm-relative thresholds.
4. **Backtest & Economic Conventions:**
   - **Daily rebalancing inside 21-day holds:** Portfolio weights are re-estimated every `step = 21` trading days on the trailing `T_win = 252`-day window and applied to each daily return inside the 21-day hold (`r_{p,t} = R_t w`), which represents **costless daily rebalancing to fixed target weights** rather than monthly buy-and-hold drift.
   - **Sample coverage:** Out-of-sample returns span `2001-01-02` through `2026-10-21` (`6,489` trading days across `309` complete 21-day blocks); the final `7` trading days (`2026-10-22` to `2026-10-30`) are excluded.
   - **Frictions, leverage, risk-free rate & inference:** Backtest metrics are gross returns without transaction costs, turnover penalties, bid-ask spreads, short-borrowing fees, or margin/leverage constraints on unconstrained `GMVP-Sample` and `GMVP-LW`; Sharpe ratios use a constant `2.0%` annualized risk-free rate over `2001–2026` (rather than historical T-bill rates) and are reported without standard errors or formal Sharpe-difference tests.
   - **Shrinkage target:** Implements Ledoit & Wolf's (2004) analytical scaled-identity target ($F = \mu I$, matching `sklearn.covariance.LedoitWolf`), not constant-correlation (Ledoit & Wolf 2004 *JPM*) or nonlinear eigenvalue shrinkage (Ledoit & Wolf 2020 *AoS*).
5. **Independent SciPy `SLSQP` vs Active-Set Port:** Independent `scipy.optimize.minimize(..., method="SLSQP")` terminates at quadratic objective tolerance `ftol=1e-15`, yielding `~2.5e-12` to `8.7e-12` KKT gaps and up to `5.74e-8` weight differences (Class C) versus the exact active-set Cholesky KKT solution (`1.36e-20` KKT gap), while agreeing on frontier portfolio volatility to `1.94e-11` (Class B).

---

## References

- Markowitz, H. (1952). Portfolio Selection. *The Journal of Finance*, 7(1), 77–91.
- Black, F., & Litterman, R. (1992). Global Portfolio Optimization. *Financial Analysts Journal*, 48(5), 28–43.
- He, G., & Litterman, R. (1999). The Intuition Behind Black-Litterman Model Portfolios. *Goldman Sachs Investment Management Research*.
- Jagannathan, R., & Ma, T. (2003). Risk Reduction in Large Portfolios: Why Imposing the Wrong Constraints Helps. *The Journal of Finance*, 58(4), 1651–1683.
- Ledoit, O., & Wolf, M. (2004). A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices. *Journal of Multivariate Analysis*, 88(2), 365–411.
- French, K. R. (2026). *49 Industry Portfolios Daily*. Kenneth R. French Data Library, Tuck School of Business at Dartmouth.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (portfolio-silicon):** **Modest ARM64 edge (`1.078×` vs matched NEON-C / LLVM after removing `eor.16b` zero-idiom stalls and Cholesky overhead), yet Rust / C (LLVM) with explicit NEON intrinsics remains the pragmatic production choice.** Once the Apple Silicon `eor.16b` false-dependency handicap is fixed (`movi.2d #0`), raw ARM64+NEON edges out matched NEON-C (`14.80 ms` vs `15.95 ms`, `1.078×`) and auto-vec Scalar C (`17.75 ms`, `1.20×`) because our SMO update avoids pointer-alias reloads on `sc->g` and leaf Cholesky eliminates stack spills; still, >99% of the `161.6×` win over SciPy SLSQP comes from active-set QP + native NEON, which Rust/C (`rustc -C opt-level=3 -C target-cpu=native` / `clang -O3 -mcpu=native`) delivers with compile-time safety, `x86_64`/Linux portability, and trivial multi-core scaling.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar C (`-O3 -mcpu=native`, auto-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`309-window Ledoit-Wolf + Black-Litterman + 25-pt Frontier QP`) | **`14.80 ms`** (`1.00×`) | `15.95 ms` (**`1.078×`**) | `17.75 ms` (`1.20×`) | 2,391.3 ms (SLSQP) (`161.6×` vs SciPy SLSQP; `13.2×` vs Py active-set) |
| **Binary Footprint & Imports** | **`16,636 B`**, `198` NEON/Q ops (`130` `.2d`), **`0` libc/libm imports** | `50,848 B` (`clang`/LLVM; same backend as `rustc`) | `50,728 B` (`427` auto-vec `.2d` ops, `libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.
