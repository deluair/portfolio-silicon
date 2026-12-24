/*
 * NEON-intrinsics C baseline (<arm_neon.h>, -O3 -mcpu=native) for portfolio-silicon.
 *
 * Uses explicit 128-bit float64x2_t NEON SIMD with 4-row blocked outer-product
 * covariance accumulation, 4-wide unrolled matvec/Cholesky dots, and vectorized
 * SMO gradient updates — matching the exact blocking and timer boundaries of
 * dist/portfolio_arm64 (allocations strictly OUTSIDE timer).
 */

#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define IN_MAGIC  0x504F525453494C31ULL
#define OUT_MAGIC 0x504F52544F555431ULL

typedef struct {
    uint64_t magic;
    uint64_t T;
    uint64_t N;
    uint64_t T_win;
    uint64_t step;
    uint64_t n_frontier;
    uint64_t K_views;
    uint64_t flags;
    double rf_daily;
    double tau;
    double delta_risk;
    double qp_tol;
    uint64_t qp_max_iter;
    uint64_t stride_N;
    uint64_t reserved1;
    uint64_t reserved2;
} InHeader;

typedef struct {
    uint64_t magic;
    uint64_t T;
    uint64_t N;
    uint64_t stride_N;
    uint64_t n_frontier;
    uint64_t n_windows;
    uint64_t n_oos;
    uint64_t K_views;
    uint64_t elapsed_ticks;
    uint64_t cntfrq_hz;
    double delta_full;
    double mu_lw_full;
    double kkt_gap_gmvp_full;
    double max_kkt_gap_frontier;
    double max_kkt_gap_rolling;
    uint64_t reserved;
} OutHeader;

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v));
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
}

static inline double dot_neon(const double *a, const double *b, size_t n) {
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    size_t k = 0;
    for (; k + 4 <= n; k += 4) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + k), vld1q_f64(b + k));
        acc1 = vfmaq_f64(acc1, vld1q_f64(a + k + 2), vld1q_f64(b + k + 2));
    }
    for (; k + 2 <= n; k += 2) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + k), vld1q_f64(b + k));
    }
    double s = vaddvq_f64(vaddq_f64(acc0, acc1));
    if (k < n) s += a[k] * b[k];
    return s;
}

static int chol_factor_neon(const double *A, double *L, size_t m, size_t ld) {
    for (size_t i = 0; i < m; i++) {
        const double *Ai = A + i * ld;
        double *Li = L + i * ld;
        for (size_t j = 0; j < i; j++) {
            const double *Lj = L + j * ld;
            double s = dot_neon(Li, Lj, j);
            Li[j] = (Ai[j] - s) / Lj[j];
        }
        double s = dot_neon(Li, Li, i);
        double diag = Ai[i] - s;
        if (!(diag > 1e-15)) {
            return -1;
        }
        Li[i] = sqrt(diag);
        for (size_t j = i + 1; j < m; j++) {
            Li[j] = 0.0;
        }
    }
    return 0;
}

static void chol_solve_neon(const double *L, size_t m, size_t ld, const double *b, double *x) {
    for (size_t i = 0; i < m; i++) {
        const double *Li = L + i * ld;
        double s = b[i] - dot_neon(Li, x, i);
        x[i] = s / Li[i];
    }
    for (size_t ii = m; ii > 0; ii--) {
        size_t i = ii - 1;
        double xi = x[i] / L[i * ld + i];
        x[i] = xi;
        const double *Li = L + i * ld;
        float64x2_t vxi = vdupq_n_f64(xi);
        size_t k = 0;
        for (; k + 2 <= i; k += 2) {
            float64x2_t vx = vld1q_f64(x + k);
            float64x2_t vl = vld1q_f64(Li + k);
            vst1q_f64(x + k, vfmsq_f64(vx, vl, vxi));
        }
        if (k < i) x[k] -= Li[k] * xi;
    }
}

static void matvec_neon(const double *A, const double *x, double *y, size_t N, size_t stride_N) {
    for (size_t i = 0; i < N; i++) {
        y[i] = dot_neon(A + i * stride_N, x, N);
    }
}

static void cov_and_lw_neon(
    const double *R,
    size_t T_rows,
    size_t N,
    size_t stride_N,
    double *mu,
    double *x_buf0,
    double *x_buf1,
    double *x_buf2,
    double *x_buf3,
    double *S,
    double *Slw,
    double *out_delta,
    double *out_mu_lw
) {
    double inv_T = 1.0 / (double)T_rows;
    memset(mu, 0, stride_N * sizeof(double));
    memset(x_buf0, 0, stride_N * sizeof(double));
    memset(x_buf1, 0, stride_N * sizeof(double));
    memset(x_buf2, 0, stride_N * sizeof(double));
    memset(x_buf3, 0, stride_N * sizeof(double));

    for (size_t t = 0; t < T_rows; t++) {
        const double *Rt = R + t * stride_N;
        size_t j = 0;
        for (; j + 2 <= N; j += 2) {
            vst1q_f64(mu + j, vaddq_f64(vld1q_f64(mu + j), vld1q_f64(Rt + j)));
        }
        if (j < N) mu[j] += Rt[j];
    }
    float64x2_t v_inv_T = vdupq_n_f64(inv_T);
    size_t j_ms = 0;
    for (; j_ms + 2 <= N; j_ms += 2) {
        vst1q_f64(mu + j_ms, vmulq_f64(vld1q_f64(mu + j_ms), v_inv_T));
    }
    if (j_ms < N) mu[j_ms] *= inv_T;
    for (size_t j = N; j < stride_N; j++) mu[j] = 0.0;

    memset(S, 0, N * stride_N * sizeof(double));
    double beta_raw = 0.0;

    /* 4-row blocked NEON outer-product accumulation (excludes padding columns N..stride_N-1) */
    size_t t = 0;
    for (; t + 3 < T_rows; t += 4) {
        const double *R0 = R + t * stride_N;
        const double *R1 = R + (t + 1) * stride_N;
        const double *R2 = R + (t + 2) * stride_N;
        const double *R3 = R + (t + 3) * stride_N;
        float64x2_t vn0 = vdupq_n_f64(0.0);
        float64x2_t vn1 = vdupq_n_f64(0.0);
        float64x2_t vn2 = vdupq_n_f64(0.0);
        float64x2_t vn3 = vdupq_n_f64(0.0);
        size_t j = 0;
        for (; j + 2 <= N; j += 2) {
            float64x2_t vm = vld1q_f64(mu + j);
            float64x2_t d0 = vsubq_f64(vld1q_f64(R0 + j), vm);
            float64x2_t d1 = vsubq_f64(vld1q_f64(R1 + j), vm);
            float64x2_t d2 = vsubq_f64(vld1q_f64(R2 + j), vm);
            float64x2_t d3 = vsubq_f64(vld1q_f64(R3 + j), vm);
            vst1q_f64(x_buf0 + j, d0);
            vst1q_f64(x_buf1 + j, d1);
            vst1q_f64(x_buf2 + j, d2);
            vst1q_f64(x_buf3 + j, d3);
            vn0 = vfmaq_f64(vn0, d0, d0);
            vn1 = vfmaq_f64(vn1, d1, d1);
            vn2 = vfmaq_f64(vn2, d2, d2);
            vn3 = vfmaq_f64(vn3, d3, d3);
        }
        double n0 = vaddvq_f64(vn0);
        double n1 = vaddvq_f64(vn1);
        double n2 = vaddvq_f64(vn2);
        double n3 = vaddvq_f64(vn3);
        if (j < N) {
            double mj = mu[j];
            double d0 = R0[j] - mj; x_buf0[j] = d0; n0 += d0 * d0;
            double d1 = R1[j] - mj; x_buf1[j] = d1; n1 += d1 * d1;
            double d2 = R2[j] - mj; x_buf2[j] = d2; n2 += d2 * d2;
            double d3 = R3[j] - mj; x_buf3[j] = d3; n3 += d3 * d3;
        }
        beta_raw += n0 * n0 + n1 * n1 + n2 * n2 + n3 * n3;

        for (size_t i = 0; i < N; i++) {
            float64x2_t xi0 = vdupq_n_f64(x_buf0[i]);
            float64x2_t xi1 = vdupq_n_f64(x_buf1[i]);
            float64x2_t xi2 = vdupq_n_f64(x_buf2[i]);
            float64x2_t xi3 = vdupq_n_f64(x_buf3[i]);
            double *Si = S + i * stride_N;
            size_t jj = i & ~(size_t)1;
            for (; jj + 4 <= stride_N; jj += 4) {
                float64x2_t s0 = vld1q_f64(Si + jj);
                float64x2_t s1 = vld1q_f64(Si + jj + 2);
                s0 = vfmaq_f64(s0, xi0, vld1q_f64(x_buf0 + jj));
                s1 = vfmaq_f64(s1, xi0, vld1q_f64(x_buf0 + jj + 2));
                s0 = vfmaq_f64(s0, xi1, vld1q_f64(x_buf1 + jj));
                s1 = vfmaq_f64(s1, xi1, vld1q_f64(x_buf1 + jj + 2));
                s0 = vfmaq_f64(s0, xi2, vld1q_f64(x_buf2 + jj));
                s1 = vfmaq_f64(s1, xi2, vld1q_f64(x_buf2 + jj + 2));
                s0 = vfmaq_f64(s0, xi3, vld1q_f64(x_buf3 + jj));
                s1 = vfmaq_f64(s1, xi3, vld1q_f64(x_buf3 + jj + 2));
                vst1q_f64(Si + jj, s0);
                vst1q_f64(Si + jj + 2, s1);
            }
            for (; jj < stride_N; jj += 2) {
                float64x2_t s0 = vld1q_f64(Si + jj);
                s0 = vfmaq_f64(s0, xi0, vld1q_f64(x_buf0 + jj));
                s0 = vfmaq_f64(s0, xi1, vld1q_f64(x_buf1 + jj));
                s0 = vfmaq_f64(s0, xi2, vld1q_f64(x_buf2 + jj));
                s0 = vfmaq_f64(s0, xi3, vld1q_f64(x_buf3 + jj));
                vst1q_f64(Si + jj, s0);
            }
        }
    }
    for (; t < T_rows; t++) {
        const double *R0 = R + t * stride_N;
        float64x2_t vn0 = vdupq_n_f64(0.0);
        size_t j = 0;
        for (; j + 2 <= N; j += 2) {
            float64x2_t d0 = vsubq_f64(vld1q_f64(R0 + j), vld1q_f64(mu + j));
            vst1q_f64(x_buf0 + j, d0);
            vn0 = vfmaq_f64(vn0, d0, d0);
        }
        double n0 = vaddvq_f64(vn0);
        if (j < N) {
            double d0 = R0[j] - mu[j];
            x_buf0[j] = d0;
            n0 += d0 * d0;
        }
        beta_raw += n0 * n0;
        for (size_t i = 0; i < N; i++) {
            float64x2_t xi0 = vdupq_n_f64(x_buf0[i]);
            double *Si = S + i * stride_N;
            size_t jj = i & ~(size_t)1;
            for (; jj < stride_N; jj += 2) {
                float64x2_t s0 = vld1q_f64(Si + jj);
                s0 = vfmaq_f64(s0, xi0, vld1q_f64(x_buf0 + jj));
                vst1q_f64(Si + jj, s0);
            }
        }
    }

    double trace_S = 0.0;
    for (size_t i = 0; i < N; i++) {
        double *Si = S + i * stride_N;
        for (size_t j = i; j < N; j++) {
            double val = Si[j] * inv_T;
            Si[j] = val;
            S[j * stride_N + i] = val;
        }
        for (size_t j = N; j < stride_N; j++) Si[j] = 0.0;
        trace_S += Si[i];
    }
    double mu_lw = trace_S / (double)N;

    float64x2_t v_draw = vdupq_n_f64(0.0);
    for (size_t i = 0; i < N; i++) {
        const double *Si = S + i * stride_N;
        for (size_t j = 0; j < stride_N; j += 2) {
            float64x2_t sv = vld1q_f64(Si + j);
            v_draw = vfmaq_f64(v_draw, sv, sv);
        }
    }
    double delta_raw = vaddvq_f64(v_draw);
    double delta_centered = delta_raw;
    for (size_t i = 0; i < N; i++) {
        double d = S[i * stride_N + i];
        delta_centered += (d - mu_lw) * (d - mu_lw) - d * d;
    }
    if (delta_centered < 0.0) delta_centered = 0.0;

    double delta = delta_centered / (double)N;
    double beta = (beta_raw * inv_T - delta_raw) / ((double)N * (double)T_rows);
    if (beta < 0.0) beta = 0.0;
    if (beta > delta) beta = delta;
    double shr = (delta > 0.0) ? (beta / delta) : 0.0;

    float64x2_t v_om = vdupq_n_f64(1.0 - shr);
    double diag_add = shr * mu_lw;
    for (size_t i = 0; i < N; i++) {
        const double *Si = S + i * stride_N;
        double *Li = Slw + i * stride_N;
        for (size_t j = 0; j < stride_N; j += 2) {
            vst1q_f64(Li + j, vmulq_f64(vld1q_f64(Si + j), v_om));
        }
        Li[i] += diag_add;
        for (size_t j = N; j < stride_N; j++) Li[j] = 0.0;
    }
    *out_delta = shr;
    *out_mu_lw = mu_lw;
}

typedef struct {
    double *g;
    double *subA;
    double *subL;
    double *ones;
    double *u;
    double *v;
    double *mu_a;
    double *w_star;
    uint8_t *active;
    size_t *idx;
} QPScratch;

static int solve_lo_gmvp_neon(
    const double *Sigma,
    size_t N,
    size_t stride_N,
    double tol,
    uint64_t max_iter,
    double *w,
    double *out_gap,
    QPScratch *sc
) {
    double inv_N = 1.0 / (double)N;
    for (size_t i = 0; i < N; i++) w[i] = inv_N;
    for (size_t i = N; i < stride_N; i++) w[i] = 0.0;
    matvec_neon(Sigma, w, sc->g, N, stride_N);

    uint64_t smo_iters = max_iter < 2000 ? max_iter : 2000;
    for (uint64_t it = 0; it < smo_iters; it++) {
        size_t j_min = 0;
        double g_min = sc->g[0];
        size_t i_max = 0;
        double g_max = -1e300;
        for (size_t k = 0; k < N; k++) {
            double gk = sc->g[k];
            if (gk < g_min) { g_min = gk; j_min = k; }
            if (w[k] > 0.0 && gk > g_max) { g_max = gk; i_max = k; }
        }
        if (g_max - g_min <= 1e-10) break;
        double d = Sigma[i_max * stride_N + i_max] + Sigma[j_min * stride_N + j_min]
                   - 2.0 * Sigma[i_max * stride_N + j_min];
        if (!(d > 0.0)) break;
        double alpha = (g_max - g_min) / d;
        if (alpha > w[i_max]) alpha = w[i_max];
        w[i_max] -= alpha;
        w[j_min] += alpha;
        const double *Sj = Sigma + j_min * stride_N;
        const double *Si = Sigma + i_max * stride_N;
        float64x2_t va = vdupq_n_f64(alpha);
        for (size_t k = 0; k < stride_N; k += 2) {
            float64x2_t vg = vld1q_f64(sc->g + k);
            float64x2_t vd = vsubq_f64(vld1q_f64(Sj + k), vld1q_f64(Si + k));
            vst1q_f64(sc->g + k, vfmaq_f64(vg, va, vd));
        }
    }

    size_t n_act = 0;
    for (size_t k = 0; k < N; k++) {
        if (w[k] > 1e-12) { sc->active[k] = 1; n_act++; }
        else { sc->active[k] = 0; w[k] = 0.0; }
    }
    if (n_act == 0) {
        size_t best = 0;
        double best_d = Sigma[0];
        for (size_t k = 1; k < N; k++) {
            if (Sigma[k * stride_N + k] < best_d) { best_d = Sigma[k * stride_N + k]; best = k; }
        }
        sc->active[best] = 1;
        w[best] = 1.0;
    }

    for (size_t it = 0; it < 200; it++) {
        size_t m = 0;
        for (size_t k = 0; k < N; k++) if (sc->active[k]) sc->idx[m++] = k;
        if (m == 0) return -1;
        for (size_t r = 0; r < m; r++) {
            size_t ir = sc->idx[r];
            sc->ones[r] = 1.0;
            for (size_t c = 0; c < m; c++) {
                sc->subA[r * m + c] = Sigma[ir * stride_N + sc->idx[c]];
            }
        }
        if (chol_factor_neon(sc->subA, sc->subL, m, m) != 0) return -1;
        chol_solve_neon(sc->subL, m, m, sc->ones, sc->u);
        double sum_u = 0.0;
        for (size_t r = 0; r < m; r++) sum_u += sc->u[r];
        if (!(sum_u > 0.0)) return -1;
        double inv_su = 1.0 / sum_u;
        double min_ws = 1e300;
        for (size_t r = 0; r < m; r++) {
            sc->w_star[r] = sc->u[r] * inv_su;
            if (sc->w_star[r] < min_ws) min_ws = sc->w_star[r];
        }
        if (min_ws < -1e-15) {
            double best_theta = 1e300;
            size_t drop_r = 0;
            for (size_t r = 0; r < m; r++) {
                if (sc->w_star[r] < 0.0) {
                    double wc = w[sc->idx[r]];
                    double ratio = wc / (wc - sc->w_star[r]);
                    if (ratio < best_theta) { best_theta = ratio; drop_r = r; }
                }
            }
            for (size_t r = 0; r < m; r++) {
                size_t k = sc->idx[r];
                double val = w[k] + best_theta * (sc->w_star[r] - w[k]);
                w[k] = val > 0.0 ? val : 0.0;
            }
            sc->active[sc->idx[drop_r]] = 0;
            w[sc->idx[drop_r]] = 0.0;
            continue;
        }
        for (size_t k = 0; k < stride_N; k++) w[k] = 0.0;
        double wsum = 0.0;
        for (size_t r = 0; r < m; r++) {
            double val = sc->w_star[r] > 0.0 ? sc->w_star[r] : 0.0;
            w[sc->idx[r]] = val;
            wsum += val;
        }
        double inv_ws = 1.0 / wsum;
        for (size_t r = 0; r < m; r++) w[sc->idx[r]] *= inv_ws;
        matvec_neon(Sigma, w, sc->g, N, stride_N);
        double lam = dot_neon(w, sc->g, N);
        int found = 0;
        size_t j_add = 0;
        double g_add = lam - tol;
        for (size_t k = 0; k < N; k++) {
            if (!sc->active[k] && sc->g[k] < g_add) {
                g_add = sc->g[k];
                j_add = k;
                found = 1;
            }
        }
        if (found) sc->active[j_add] = 1;
        else break;
    }

    matvec_neon(Sigma, w, sc->g, N, stride_N);
    double wg = dot_neon(w, sc->g, N);
    double wsum_chk = 0.0;
    double gmin = sc->g[0];
    for (size_t k = 0; k < N; k++) {
        if (!(w[k] >= 0.0)) return -1;
        wsum_chk += w[k];
        if (sc->g[k] < gmin) gmin = sc->g[k];
    }
    if (!(fabs(wsum_chk - 1.0) < 1e-10)) return -1;
    double gap = wg - gmin;
    if (gap < 0.0) gap = 0.0;
    *out_gap = gap;
    return (gap < 1e-10) ? 0 : -1;
}

static int solve_lo_frontier_neon(
    const double *Sigma,
    const double *mu,
    size_t N,
    size_t stride_N,
    double r_target,
    double tol,
    double *w,
    double *out_gap,
    QPScratch *sc
) {
    for (size_t k = 0; k < N; k++) {
        if (w[k] > 1e-14) sc->active[k] = 1;
        else { sc->active[k] = 0; w[k] = 0.0; }
    }
    for (size_t k = N; k < stride_N; k++) w[k] = 0.0;
    double lam1 = 0.0, lam2_hat = 0.0, s_cur = 1.0;

    for (size_t it = 0; it < 200; it++) {
        size_t m = 0;
        for (size_t k = 0; k < N; k++) if (sc->active[k]) sc->idx[m++] = k;
        if (m < 2) return -1;
        double s_a = 0.0;
        for (size_t r = 0; r < m; r++) {
            double d = fabs(mu[sc->idx[r]] - r_target);
            if (d > s_a) s_a = d;
        }
        if (!(s_a > 0.0)) return -1;
        double inv_sa = 1.0 / s_a;
        for (size_t r = 0; r < m; r++) {
            size_t ir = sc->idx[r];
            sc->ones[r] = 1.0;
            sc->mu_a[r] = (mu[ir] - r_target) * inv_sa;
            for (size_t c = 0; c < m; c++) {
                sc->subA[r * m + c] = Sigma[ir * stride_N + sc->idx[c]];
            }
        }
        if (chol_factor_neon(sc->subA, sc->subL, m, m) != 0) return -1;
        chol_solve_neon(sc->subL, m, m, sc->ones, sc->u);
        chol_solve_neon(sc->subL, m, m, sc->mu_a, sc->v);
        double a = 0.0, b = 0.0, c = 0.0;
        for (size_t r = 0; r < m; r++) {
            a += sc->u[r];
            b += sc->v[r];
            c += sc->mu_a[r] * sc->v[r];
        }
        double D = a * c - b * b;
        if (!(a > 1e-15) || !(c > 0.0) || !(D > 1e-30) || !(D > 1e-15 * a * c)) return -1;
        lam1 = c / D;
        lam2_hat = -b / D;
        s_cur = s_a;
        double min_ws = 1e300;
        for (size_t r = 0; r < m; r++) {
            sc->w_star[r] = lam1 * sc->u[r] + lam2_hat * sc->v[r];
            if (sc->w_star[r] < min_ws) min_ws = sc->w_star[r];
        }
        if (min_ws < -1e-14) {
            double best_theta = 1e300;
            size_t drop_r = 0;
            for (size_t r = 0; r < m; r++) {
                if (sc->w_star[r] < 0.0) {
                    double wc = w[sc->idx[r]];
                    double ratio = wc / (wc - sc->w_star[r]);
                    if (ratio < best_theta) { best_theta = ratio; drop_r = r; }
                }
            }
            if (!(best_theta >= 0.0 && best_theta <= 1.0 + 1e-12)) return -1;
            for (size_t r = 0; r < m; r++) {
                size_t k = sc->idx[r];
                double val = w[k] + best_theta * (sc->w_star[r] - w[k]);
                w[k] = val > 0.0 ? val : 0.0;
            }
            sc->active[sc->idx[drop_r]] = 0;
            w[sc->idx[drop_r]] = 0.0;
            continue;
        }
        for (size_t k = 0; k < stride_N; k++) w[k] = 0.0;
        for (size_t r = 0; r < m; r++) {
            double val = sc->w_star[r] > 0.0 ? sc->w_star[r] : 0.0;
            w[sc->idx[r]] = val;
        }
        matvec_neon(Sigma, w, sc->g, N, stride_N);
        int found = 0;
        size_t j_add = 0;
        double s_add = -tol;
        double inv_scur = 1.0 / s_cur;
        for (size_t k = 0; k < N; k++) {
            if (!sc->active[k]) {
                double sk = sc->g[k] - lam1 - lam2_hat * ((mu[k] - r_target) * inv_scur);
                if (sk < s_add) { s_add = sk; j_add = k; found = 1; }
            }
        }
        if (found) sc->active[j_add] = 1;
        else break;
    }

    matvec_neon(Sigma, w, sc->g, N, stride_N);
    double gap = 0.0;
    double w_sum = 0.0;
    double ret_diff = 0.0;
    double s_global = 0.0;
    double inv_scur = 1.0 / s_cur;
    for (size_t k = 0; k < N; k++) {
        if (!(w[k] >= 0.0)) return -1;
        w_sum += w[k];
        double md = mu[k] - r_target;
        ret_diff += md * w[k];
        double amd = fabs(md);
        if (amd > s_global) s_global = amd;
        double sk = sc->g[k] - lam1 - lam2_hat * (md * inv_scur);
        if (sc->active[k]) {
            double a_sk = fabs(sk);
            if (a_sk > gap) gap = a_sk;
        } else {
            if (-sk > gap) gap = -sk;
        }
    }
    *out_gap = gap;
    if (!(fabs(w_sum - 1.0) < 1e-10)) return -1;
    if (!(fabs(ret_diff) < 1e-10)) return -1;
    if (!(s_global > 0.0) || !(fabs(ret_diff) < 1e-10 * s_global)) return -1;
    return (gap < 1e-10) ? 0 : -1;
}

static void copy_unpadded_mat(const double *src, double *dst, size_t N, size_t stride_N) {
    for (size_t i = 0; i < N; i++) {
        memcpy(dst + i * N, src + i * stride_N, N * sizeof(double));
    }
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <input.bin> <output.bin>\n", argv[0]);
        return 1;
    }

    FILE *fp = fopen(argv[1], "rb");
    if (!fp) return 2;
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsz < (long)sizeof(InHeader)) { fclose(fp); return 2; }
    uint8_t *inbuf = NULL;
    if (posix_memalign((void **)&inbuf, 64, (size_t)fsz) != 0) { fclose(fp); return 6; }
    if (fread(inbuf, 1, (size_t)fsz, fp) != (size_t)fsz) { free(inbuf); fclose(fp); return 2; }
    fclose(fp);

    InHeader hdr;
    memcpy(&hdr, inbuf, sizeof(InHeader));
    if (hdr.magic != IN_MAGIC || hdr.T < 4 || hdr.T > 100000 || hdr.N < 2 || hdr.N > 128 ||
        hdr.T_win < 2 || hdr.T_win >= hdr.T || hdr.step < 1 || hdr.step > hdr.T - hdr.T_win ||
        hdr.n_frontier < 2 || hdr.n_frontier > 64 || hdr.K_views < 1 || hdr.K_views > 16 ||
        hdr.stride_N < hdr.N || hdr.stride_N > 128 || (hdr.stride_N & 1ULL) ||
        hdr.qp_max_iter < 1 || hdr.qp_max_iter > 1000000 || hdr.flags != 0) {
        free(inbuf);
        return 3;
    }
    if (!isfinite(hdr.rf_daily) || !isfinite(hdr.tau) || !(hdr.tau > 0.0) ||
        !isfinite(hdr.delta_risk) || !(hdr.delta_risk > 0.0) ||
        !isfinite(hdr.qp_tol) || !(hdr.qp_tol > 0.0)) {
        free(inbuf);
        return 3;
    }

    size_t T = (size_t)hdr.T, N = (size_t)hdr.N, S_N = (size_t)hdr.stride_N;
    size_t T_win = (size_t)hdr.T_win, step = (size_t)hdr.step;
    size_t n_fr = (size_t)hdr.n_frontier, K = (size_t)hdr.K_views;
    size_t elems_R = T * S_N;
    size_t elems_bl = S_N + K * S_N + 2 * K;
    size_t expected = sizeof(InHeader) + (elems_R + elems_bl) * sizeof(double);
    if ((size_t)fsz != expected) { free(inbuf); return 3; }

    const double *payload = (const double *)(inbuf + sizeof(InHeader));
    for (size_t i = 0; i < elems_R + elems_bl; i++) {
        if (!isfinite(payload[i])) { free(inbuf); return 3; }
    }
    const double *R = payload;
    const double *w_mkt = R + elems_R;
    const double *P = w_mkt + S_N;
    const double *Q = P + K * S_N;
    const double *omega_diag = Q + K;
    for (size_t k = 0; k < K; k++) {
        if (!(omega_diag[k] > 0.0)) { free(inbuf); return 3; }
    }

    size_t n_windows = (T - T_win) / step;
    size_t n_oos = n_windows * step;
    if (n_oos < 2) { free(inbuf); return 3; }
    size_t out_doubles =
        9 * N + 3 * N * N + 4 * n_fr + n_fr * N + 2 * n_windows + 4 * n_oos + 16;
    size_t out_bytes = sizeof(OutHeader) + out_doubles * sizeof(double);
    uint8_t *outbuf = (uint8_t *)calloc(1, out_bytes);

    /* Allocate all compute buffers OUTSIDE the timer */
    double *mu_buf = (double *)calloc(S_N, sizeof(double));
    double *mu_cs = (double *)calloc(S_N, sizeof(double));
    double *x_buf0 = (double *)calloc(S_N, sizeof(double));
    double *x_buf1 = (double *)calloc(S_N, sizeof(double));
    double *x_buf2 = (double *)calloc(S_N, sizeof(double));
    double *x_buf3 = (double *)calloc(S_N, sizeof(double));
    double *S_pad = (double *)calloc(N * S_N, sizeof(double));
    double *Slw_pad = (double *)calloc(N * S_N, sizeof(double));
    double *L_pad = (double *)calloc(N * S_N, sizeof(double));
    double *ones_N = (double *)calloc(S_N, sizeof(double));
    double *rhs_N = (double *)calloc(S_N, sizeof(double));
    double *u_vec = (double *)calloc(S_N, sizeof(double));
    double *v_vec = (double *)calloc(S_N, sizeof(double));
    double *v_raw = (double *)calloc(S_N, sizeof(double));
    double *w_tmp = (double *)calloc(S_N, sizeof(double));
    double *w_s_buf = (double *)calloc(S_N, sizeof(double));
    double *w_l_buf = (double *)calloc(S_N, sizeof(double));
    double *w_lo_buf = (double *)calloc(S_N, sizeof(double));
    double *w_ew = (double *)calloc(S_N, sizeof(double));
    double *A_bl = (double *)calloc(N * K, sizeof(double));
    double *B_bl = (double *)calloc(K * K, sizeof(double));
    double *LB_bl = (double *)calloc(K * K, sizeof(double));
    double *Ppi = (double *)calloc(K, sizeof(double));
    double *Bx = (double *)calloc(K, sizeof(double));
    double *BY = (double *)calloc(K * N, sizeof(double));
    double *Sbl_pad = (double *)calloc(N * S_N, sizeof(double));

    QPScratch sc;
    sc.g = (double *)calloc(S_N, sizeof(double));
    sc.subA = (double *)calloc(N * N, sizeof(double));
    sc.subL = (double *)calloc(N * N, sizeof(double));
    sc.ones = (double *)calloc(N, sizeof(double));
    sc.u = (double *)calloc(N, sizeof(double));
    sc.v = (double *)calloc(N, sizeof(double));
    sc.mu_a = (double *)calloc(N, sizeof(double));
    sc.w_star = (double *)calloc(N, sizeof(double));
    sc.active = (uint8_t *)calloc(N, 1);
    sc.idx = (size_t *)calloc(N, sizeof(size_t));

    if (!outbuf || !mu_buf || !mu_cs || !x_buf0 || !x_buf1 || !x_buf2 || !x_buf3 ||
        !S_pad || !Slw_pad || !L_pad || !ones_N || !rhs_N || !u_vec || !v_vec || !v_raw ||
        !w_tmp || !w_s_buf || !w_l_buf || !w_lo_buf || !w_ew || !A_bl || !B_bl || !LB_bl ||
        !Ppi || !Bx || !BY || !Sbl_pad || !sc.g || !sc.subA || !sc.subL || !sc.ones ||
        !sc.u || !sc.v || !sc.mu_a || !sc.w_star || !sc.active || !sc.idx) {
        return 6;
    }

    double *p = (double *)(outbuf + sizeof(OutHeader));
    double *out_mu_full = p; p += N;
    double *out_S_full = p; p += N * N;
    double *out_Slw_full = p; p += N * N;
    double *out_w_gmvp_s = p; p += N;
    double *out_w_tan_s = p; p += N;
    double *out_w_gmvp_lw = p; p += N;
    double *out_w_tan_lw = p; p += N;
    double *out_w_lo_gmvp = p; p += N;
    double *out_pi_bl = p; p += N;
    double *out_mu_bl = p; p += N;
    double *out_S_bl = p; p += N * N;
    double *out_w_bl = p; p += N;
    double *out_fr_ret = p; p += n_fr;
    double *out_fr_vol_s = p; p += n_fr;
    double *out_fr_vol_lw = p; p += n_fr;
    double *out_fr_vol_lo = p; p += n_fr;
    double *out_fr_w_lo = p; p += n_fr * N;
    double *out_roll_delta = p; p += n_windows;
    double *out_roll_gap = p; p += n_windows;
    double *out_oos_ret = p; p += 4 * n_oos;
    double *out_oos_sum = p; p += 16;

    /* ==================== START COMPUTE-ONLY TIMER ==================== */
    uint64_t t0 = read_cntvct();

    for (size_t i = 0; i < N; i++) {
        ones_N[i] = 1.0;
        w_ew[i] = 1.0 / (double)N;
    }

    double delta_full = 0.0, mu_lw_full = 0.0;
    cov_and_lw_neon(R, T, N, S_N, mu_buf, x_buf0, x_buf1, x_buf2, x_buf3, S_pad, Slw_pad, &delta_full, &mu_lw_full);
    memcpy(out_mu_full, mu_buf, N * sizeof(double));
    copy_unpadded_mat(S_pad, out_S_full, N, S_N);
    copy_unpadded_mat(Slw_pad, out_Slw_full, N, S_N);

    /* Centered & scaled expected returns for cancellation-free unconstrained frontier */
    double mu_bar = 0.0;
    for (size_t i = 0; i < N; i++) mu_bar += mu_buf[i];
    mu_bar /= (double)N;
    double mu_scale = 0.0;
    for (size_t i = 0; i < N; i++) {
        double d = fabs(mu_buf[i] - mu_bar);
        if (d > mu_scale) mu_scale = d;
    }
    if (!(mu_scale > 1e-15)) return 11;
    double inv_mu_scale = 1.0 / mu_scale;
    for (size_t i = 0; i < N; i++) mu_cs[i] = (mu_buf[i] - mu_bar) * inv_mu_scale;

    if (chol_factor_neon(S_pad, L_pad, N, S_N) != 0) return 11;
    chol_solve_neon(L_pad, N, S_N, ones_N, u_vec);
    for (size_t i = 0; i < N; i++) rhs_N[i] = mu_buf[i] - hdr.rf_daily;
    chol_solve_neon(L_pad, N, S_N, rhs_N, v_vec);
    chol_solve_neon(L_pad, N, S_N, mu_cs, v_raw);
    double sum_uS = 0.0, sum_vS = 0.0, bS = 0.0;
    for (size_t i = 0; i < N; i++) {
        sum_uS += u_vec[i];
        sum_vS += v_vec[i];
        bS += v_raw[i];
    }
    double cS = dot_neon(mu_cs, v_raw, N);
    if (!(sum_uS > 1e-15) || !(fabs(sum_vS) > 1e-15)) return 11;
    for (size_t i = 0; i < N; i++) {
        out_w_gmvp_s[i] = u_vec[i] / sum_uS;
        out_w_tan_s[i] = v_vec[i] / sum_vS;
    }
    double aS = sum_uS;
    double DS = aS * cS - bS * bS;
    if (!(cS > 0.0) || !(DS > 1e-30) || !(DS > 1e-15 * aS * cS)) return 11;

    if (chol_factor_neon(Slw_pad, L_pad, N, S_N) != 0) return 11;
    chol_solve_neon(L_pad, N, S_N, ones_N, u_vec);
    chol_solve_neon(L_pad, N, S_N, rhs_N, v_vec);
    chol_solve_neon(L_pad, N, S_N, mu_cs, v_raw);
    double sum_uL = 0.0, sum_vL = 0.0, bL = 0.0;
    for (size_t i = 0; i < N; i++) {
        sum_uL += u_vec[i];
        sum_vL += v_vec[i];
        bL += v_raw[i];
    }
    double cL = dot_neon(mu_cs, v_raw, N);
    if (!(sum_uL > 1e-15) || !(fabs(sum_vL) > 1e-15)) return 11;
    for (size_t i = 0; i < N; i++) {
        out_w_gmvp_lw[i] = u_vec[i] / sum_uL;
        out_w_tan_lw[i] = v_vec[i] / sum_vL;
    }
    double aL = sum_uL;
    double DL = aL * cL - bL * bL;
    if (!(cL > 0.0) || !(DL > 1e-30) || !(DL > 1e-15 * aL * cL)) return 11;

    /* Black-Litterman Posterior */
    matvec_neon(Slw_pad, w_mkt, out_pi_bl, N, S_N);
    for (size_t i = 0; i < N; i++) out_pi_bl[i] *= hdr.delta_risk;

    for (size_t i = 0; i < N; i++) {
        const double *Si = Slw_pad + i * S_N;
        for (size_t k = 0; k < K; k++) {
            A_bl[i * K + k] = hdr.tau * dot_neon(Si, P + k * S_N, N);
        }
    }
    for (size_t r = 0; r < K; r++) {
        const double *Pr = P + r * S_N;
        Ppi[r] = Q[r] - dot_neon(Pr, out_pi_bl, N);
        for (size_t c = 0; c < K; c++) {
            double s = 0.0;
            for (size_t j = 0; j < N; j++) s += Pr[j] * A_bl[j * K + c];
            if (r == c) s += omega_diag[r];
            B_bl[r * K + c] = s;
        }
    }
    if (chol_factor_neon(B_bl, LB_bl, K, K) != 0) return 11;
    chol_solve_neon(LB_bl, K, K, Ppi, Bx);
    for (size_t i = 0; i < N; i++) {
        double s = out_pi_bl[i];
        for (size_t k = 0; k < K; k++) s += A_bl[i * K + k] * Bx[k];
        out_mu_bl[i] = s;
    }
    for (size_t j = 0; j < N; j++) {
        for (size_t k = 0; k < K; k++) Ppi[k] = A_bl[j * K + k];
        chol_solve_neon(LB_bl, K, K, Ppi, Bx);
        for (size_t k = 0; k < K; k++) BY[k * N + j] = Bx[k];
    }
    for (size_t i = 0; i < N; i++) {
        for (size_t j = 0; j < N; j++) {
            double s = (1.0 + hdr.tau) * Slw_pad[i * S_N + j];
            for (size_t k = 0; k < K; k++) s -= A_bl[i * K + k] * BY[k * N + j];
            Sbl_pad[i * S_N + j] = s;
        }
    }
    for (size_t i = 0; i < N; i++) {
        for (size_t j = i; j < N; j++) {
            double sym = 0.5 * (Sbl_pad[i * S_N + j] + Sbl_pad[j * S_N + i]);
            Sbl_pad[i * S_N + j] = sym;
            Sbl_pad[j * S_N + i] = sym;
        }
    }
    copy_unpadded_mat(Sbl_pad, out_S_bl, N, S_N);
    if (chol_factor_neon(Sbl_pad, L_pad, N, S_N) != 0) return 11;
    chol_solve_neon(L_pad, N, S_N, out_mu_bl, u_vec);
    double sum_zbl = 0.0;
    for (size_t i = 0; i < N; i++) sum_zbl += u_vec[i];
    if (!(fabs(sum_zbl) > 1e-15)) return 11;
    for (size_t i = 0; i < N; i++) out_w_bl[i] = u_vec[i] / sum_zbl;

    /* Long-Only GMVP */
    double kkt_gap_gmvp_full = 0.0;
    if (solve_lo_gmvp_neon(Slw_pad, N, S_N, hdr.qp_tol, hdr.qp_max_iter, w_tmp, &kkt_gap_gmvp_full, &sc) != 0) {
        return 12;
    }
    memcpy(out_w_lo_gmvp, w_tmp, N * sizeof(double));

    double r_min = dot_neon(mu_buf, w_tmp, N);
    size_t i_max = 0;
    double mu_max = mu_buf[0];
    for (size_t i = 1; i < N; i++) {
        if (mu_buf[i] > mu_max) { mu_max = mu_buf[i]; i_max = i; }
    }
    double r_max = r_min + 0.92 * (mu_max - r_min);
    if (!(mu_max - r_min > 0.0)) return 13;
    double max_kkt_gap_fr = kkt_gap_gmvp_full;

    for (size_t m = 0; m < n_fr; m++) {
        double rt = r_min + (r_max - r_min) * ((double)m / (double)(n_fr - 1));
        out_fr_ret[m] = rt;
        double rh = (rt - mu_bar) * inv_mu_scale;
        out_fr_vol_s[m] = sqrt((aS * rh * rh - 2.0 * bS * rh + cS) / DS);
        out_fr_vol_lw[m] = sqrt((aL * rh * rh - 2.0 * bL * rh + cL) / DL);
    }
    memcpy(out_fr_w_lo, w_tmp, N * sizeof(double));
    matvec_neon(Slw_pad, w_tmp, sc.g, N, S_N);
    out_fr_vol_lo[0] = sqrt(dot_neon(w_tmp, sc.g, N));

    double r_prev = r_min;
    for (size_t m = 1; m < n_fr; m++) {
        double rt = out_fr_ret[m];
        double denom = mu_max - r_prev;
        if (!(denom > 0.0)) return 13;
        double theta = (rt - r_prev) / denom;
        double omt = 1.0 - theta;
        for (size_t i = 0; i < N; i++) w_tmp[i] *= omt;
        w_tmp[i_max] += theta;
        double gap_m = 0.0;
        if (solve_lo_frontier_neon(Slw_pad, mu_buf, N, S_N, rt, hdr.qp_tol, w_tmp, &gap_m, &sc) != 0) {
            return 13;
        }
        if (gap_m > max_kkt_gap_fr) max_kkt_gap_fr = gap_m;
        memcpy(out_fr_w_lo + m * N, w_tmp, N * sizeof(double));
        matvec_neon(Slw_pad, w_tmp, sc.g, N, S_N);
        out_fr_vol_lo[m] = sqrt(dot_neon(w_tmp, sc.g, N));
        r_prev = rt;
    }

    /* Part B: Rolling Out-of-Sample Backtest */
    double max_kkt_gap_roll = 0.0;
    for (size_t w_idx = 0; w_idx < n_windows; w_idx++) {
        size_t t_start = w_idx * step;
        double d_w = 0.0, mu_lw_w = 0.0;
        cov_and_lw_neon(R + t_start * S_N, T_win, N, S_N, mu_buf, x_buf0, x_buf1, x_buf2, x_buf3, S_pad, Slw_pad, &d_w, &mu_lw_w);
        out_roll_delta[w_idx] = d_w;

        if (chol_factor_neon(S_pad, L_pad, N, S_N) != 0) return 11;
        chol_solve_neon(L_pad, N, S_N, ones_N, u_vec);
        double su = 0.0;
        for (size_t i = 0; i < N; i++) su += u_vec[i];
        double inv_su = 1.0 / su;
        for (size_t i = 0; i < N; i++) w_s_buf[i] = u_vec[i] * inv_su;
        for (size_t i = N; i < S_N; i++) w_s_buf[i] = 0.0;

        if (chol_factor_neon(Slw_pad, L_pad, N, S_N) != 0) return 11;
        chol_solve_neon(L_pad, N, S_N, ones_N, u_vec);
        su = 0.0;
        for (size_t i = 0; i < N; i++) su += u_vec[i];
        inv_su = 1.0 / su;
        for (size_t i = 0; i < N; i++) w_l_buf[i] = u_vec[i] * inv_su;
        for (size_t i = N; i < S_N; i++) w_l_buf[i] = 0.0;

        double gap_w = 0.0;
        if (solve_lo_gmvp_neon(Slw_pad, N, S_N, hdr.qp_tol, hdr.qp_max_iter, w_lo_buf, &gap_w, &sc) != 0) {
            return 12;
        }
        out_roll_gap[w_idx] = gap_w;
        if (gap_w > max_kkt_gap_roll) max_kkt_gap_roll = gap_w;

        size_t oos_off = w_idx * step;
        for (size_t s = 0; s < step; s++) {
            const double *Rt = R + (t_start + T_win + s) * S_N;
            out_oos_ret[0 * n_oos + oos_off + s] = dot_neon(Rt, w_ew, N);
            out_oos_ret[1 * n_oos + oos_off + s] = dot_neon(Rt, w_s_buf, N);
            out_oos_ret[2 * n_oos + oos_off + s] = dot_neon(Rt, w_l_buf, N);
            out_oos_ret[3 * n_oos + oos_off + s] = dot_neon(Rt, w_lo_buf, N);
        }
    }

    for (size_t k = 0; k < 4; k++) {
        const double *rk = out_oos_ret + k * n_oos;
        double sum = 0.0, wealth = 1.0;
        for (size_t t = 0; t < n_oos; t++) {
            sum += rk[t];
            wealth *= (1.0 + rk[t]);
        }
        double mean_d = sum / (double)n_oos;
        double sse = 0.0;
        for (size_t t = 0; t < n_oos; t++) {
            double d = rk[t] - mean_d;
            sse += d * d;
        }
        double std_d = sqrt(sse / (double)(n_oos - 1));
        double ann_mean = 252.0 * mean_d;
        double ann_vol = sqrt(252.0) * std_d;
        if (!(ann_vol > 1e-15)) return 14;
        double ann_sharpe = (ann_mean - 252.0 * hdr.rf_daily) / ann_vol;
        out_oos_sum[k * 4 + 0] = ann_mean;
        out_oos_sum[k * 4 + 1] = ann_vol;
        out_oos_sum[k * 4 + 2] = ann_sharpe;
        out_oos_sum[k * 4 + 3] = wealth;
    }

    uint64_t t1 = read_cntvct();
    /* ==================== STOP COMPUTE-ONLY TIMER ==================== */

    uint64_t freq = read_cntfrq();
    OutHeader oh;
    memset(&oh, 0, sizeof(oh));
    oh.magic = OUT_MAGIC;
    oh.T = T;
    oh.N = N;
    oh.stride_N = S_N;
    oh.n_frontier = n_fr;
    oh.n_windows = n_windows;
    oh.n_oos = n_oos;
    oh.K_views = K;
    oh.elapsed_ticks = t1 - t0;
    oh.cntfrq_hz = freq;
    oh.delta_full = delta_full;
    oh.mu_lw_full = mu_lw_full;
    oh.kkt_gap_gmvp_full = kkt_gap_gmvp_full;
    oh.max_kkt_gap_frontier = max_kkt_gap_fr;
    oh.max_kkt_gap_rolling = max_kkt_gap_roll;
    memcpy(outbuf, &oh, sizeof(OutHeader));

    FILE *fo = fopen(argv[2], "wb");
    if (!fo) return 4;
    if (fwrite(outbuf, 1, out_bytes, fo) != out_bytes) { fclose(fo); return 5; }
    fclose(fo);

    double ms = ((double)(t1 - t0) / (double)freq) * 1000.0;
    printf("portfolio_c_simd ticks=%llu ms=%.6f delta=%.9f kkt_gmvp=%.3e sharpe_lo=%.6f\n",
           (unsigned long long)(t1 - t0), ms, delta_full, kkt_gap_gmvp_full, out_oos_sum[3 * 4 + 2]);
    return 0;
}
