"""Raw ARM64+NEON Mach-O builder for portfolio-silicon.

Generates standalone executable `dist/portfolio_arm64` directly from raw 32-bit
AArch64/NEON machine-code words (zero clang, zero assembler, zero linker,
zero libc/libm imports; direct XNU `svc #0x80` syscalls and inline SHA-256
LC_CODE_SIGNATURE).

Computes in one native ARM64+NEON run:
  1. Full-sample mean, MLE covariance S, and exact Ledoit-Wolf (2004)
     scaled-identity analytical shrinkage (delta*, Sigma_LW).
  2. Unconstrained Markowitz GMVP & Tangency weights (Sample & Ledoit-Wolf).
  3. Black-Litterman (1992) posterior expected returns, covariance & weights.
  4. Exact No-Short-Sale Simplex QP (Long-Only GMVP & 25-point Efficient
     Frontier) via NEON pairwise SMO warm-up + exact Active-Set Cholesky
     KKT polish (runtime primal & dual KKT guard < 1e-10; achieves < 1e-19
     on FF49; absolute tolerances calibrated to daily return scale alongside
     a 1e-15 Cholesky pivot floor).
  5. Monthly rolling-window out-of-sample backtest across 309 windows
     (T_win=252, step=21) comparing Equal-Weight, GMVP-Sample, GMVP-LW,
     and Long-Only-LW.
"""

from __future__ import annotations

import json
import pathlib

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_f64_subroutine,
    emit_print_newline,
    emit_print_u64_subroutine,
    emit_write_file_subroutine,
    emit_write_literal,
)

IN_MAGIC = 0x504F525453494C31
OUT_MAGIC = 0x504F52544F555431

# Context struct offsets from X19 (workspace base)
CTX_IN_PTR = 0
CTX_IN_SIZE = 8
CTX_T = 16
CTX_N = 24
CTX_TWIN = 32
CTX_STEP = 40
CTX_NFR = 48
CTX_K = 56
CTX_STRIDE = 64
CTX_QP_MAXITER = 72
CTX_NWIN = 80
CTX_NOOS = 88
CTX_RF = 96
CTX_TAU = 104
CTX_DRISK = 112
CTX_QPTOL = 120
CTX_R_PTR = 128
CTX_WMKT_PTR = 136
CTX_P_PTR = 144
CTX_Q_PTR = 152
CTX_OMEGA_PTR = 160
CTX_OUT_PTR = 168
CTX_OUT_BYTES = 176
CTX_OUT_PATH = 184
CTX_T0 = 192
CTX_T1 = 200
CTX_CNTFRQ = 208
CTX_DELTA_FULL = 216
CTX_MULW_FULL = 224
CTX_KKT_GMVP = 232
CTX_KKT_FR = 240
CTX_KKT_ROLL = 248
CTX_AS = 256
CTX_BS = 264
CTX_CS = 272
CTX_DS = 280
CTX_AL = 288
CTX_BL = 296
CTX_CL = 304
CTX_DL = 312

# Output array pointers stored in CTX
CTX_O_MU = 320
CTX_O_S = 328
CTX_O_SLW = 336
CTX_O_WGMVP_S = 344
CTX_O_WTAN_S = 352
CTX_O_WGMVP_LW = 360
CTX_O_WTAN_LW = 368
CTX_O_WLO_GMVP = 376
CTX_O_PI_BL = 384
CTX_O_MU_BL = 392
CTX_O_S_BL = 400
CTX_O_W_BL = 408
CTX_O_FR_RET = 416
CTX_O_FR_VS = 424
CTX_O_FR_VLW = 432
CTX_O_FR_VLO = 440
CTX_O_FR_WLO = 448
CTX_O_ROLL_D = 456
CTX_O_ROLL_G = 464
CTX_O_OOS_R = 472
CTX_O_OOS_SUM = 480
CTX_MUBAR = 488
CTX_MUSCALE = 496

# Fixed scratch buffer offsets from X19 (all 64-byte aligned, N <= 128, K <= 16)
SCR_MU = 0x001000
SCR_X0 = 0x001400
SCR_X1 = 0x001800
SCR_X2 = 0x001C00
SCR_X3 = 0x002000
SCR_ONES = 0x002400
SCR_RHS = 0x002800
SCR_U = 0x002C00
SCR_V = 0x003000
SCR_VRAW = 0x003400
SCR_WTMP = 0x003800
SCR_WS = 0x003C00
SCR_WL = 0x004000
SCR_WLO = 0x004400
SCR_WEW = 0x004800
SCR_G = 0x004C00
SCR_QP_ONES = 0x005000
SCR_QP_U = 0x005400
SCR_QP_V = 0x005800
SCR_QP_MUA = 0x005C00
SCR_QP_WSTAR = 0x006000
SCR_QP_ACT = 0x006400
SCR_QP_IDX = 0x006800
SCR_BL_PPI = 0x006C00
SCR_BL_BX = 0x007000
SCR_BL_B = 0x007400
SCR_BL_LB = 0x007C00
SCR_BL_A = 0x008400
SCR_BL_BY = 0x00C400
SCR_MU_CS = 0x010400
SCR_S_PAD = 0x020000
SCR_SLW_PAD = 0x040000
SCR_L_PAD = 0x060000
SCR_SBL_PAD = 0x080000
SCR_SUBA = 0x0A0000
SCR_SUBL = 0x0C0000
OUT_BASE_OFF = 0x100000


def _ptr_from_ctx(asm: Arm64Asm, dst: int, off: int) -> None:
    """Compute dst = X19 + off (never touches SP/XZR)."""
    if off < 4096:
        asm.add_imm(dst, 19, off)
    elif (off & 0xFFF) == 0 and (off >> 12) < 4096:
        asm.add_imm(dst, 19, off >> 12, shift12=True)
    else:
        asm.mov_imm64(dst, off)
        asm.add(dst, 19, dst)


def _zero_qwords(asm: Arm64Asm, ptr_reg: int, n_doubles_reg: int, tmp_p: int, tmp_c: int, tag: str) -> None:
    """Zero `n_doubles_reg` FP64 entries using NEON 16-byte stores + scalar tail."""
    asm.mov(tmp_p, ptr_reg)
    asm.mov(tmp_c, n_doubles_reg)
    asm.movi_2d_zero(0)
    l2 = f"_z2_{tag}"
    l1 = f"_z1_{tag}"
    ld = f"_zd_{tag}"
    asm.subs_imm(tmp_c, tmp_c, 2)
    asm.b_cond("lo", l1)
    asm.label(l2)
    asm.str_q_post(0, tmp_p, 16)
    asm.subs_imm(tmp_c, tmp_c, 2)
    asm.b_cond("hs", l2)
    asm.label(l1)
    asm.tbz(tmp_c, 0, ld)
    asm.str_d(0, tmp_p, 0)
    asm.label(ld)


def emit_dot_neon(asm: Arm64Asm) -> None:
    """_dot_neon(x0=a, x1=b, x2=n) -> d0 = sum_{k=0}^{n-1} a[k]*b[k].

    4-wide unrolled 128-bit NEON `.2d` FMLA with zero-cycle `movi.2d #0`,
    bottom-tested single-branch loop, and branch-free 2-wide/scalar tails.
    Clobbers x0-x3, v0-v5. Preserves x9-x28, FP, LR.
    """
    asm.label("_dot_neon")
    asm.movi_2d_zero(0)  # acc0 (rename zero; breaks Apple Silicon dependency chains)
    asm.movi_2d_zero(1)  # acc1

    asm.subs_imm(3, 2, 4)
    asm.b_cond("lo", "_dot_rem2")
    asm.label("_dot_loop4")
    asm.ldp_q_post(2, 3, 0, 32)
    asm.ldp_q_post(4, 5, 1, 32)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 3, 5)
    asm.subs_imm(3, 3, 4)
    asm.b_cond("hs", "_dot_loop4")

    asm.label("_dot_rem2")
    asm.tbz(2, 1, "_dot_tail")
    asm.ldr_q_post(2, 0, 16)
    asm.ldr_q_post(4, 1, 16)
    asm.fmla_2d(0, 2, 4)

    asm.label("_dot_tail")
    asm.fadd_2d(0, 0, 1)
    asm.faddp_d(0, 0)
    asm.tbz(2, 0, "_dot_done")
    asm.ldr_d(2, 0, 0)
    asm.ldr_d(4, 1, 0)
    asm.fmadd_d(0, 2, 4, 0)
    asm.label("_dot_done")
    asm.ret()


def emit_matvec_neon(asm: Arm64Asm) -> None:
    """_matvec_neon(x0=A, x1=x, x2=y, x3=N, x4=ld) -> y[i] = dot(A[i,:], x[:]) for i=0..N-1.

    Leaf routine with inlined 4-wide NEON dot (exact IEEE-754 order as _dot_neon).
    Preserves x19-x29, FP, LR, v8-v15.
    """
    asm.label("_matvec_neon")
    asm.cbz(3, "_mv_done")
    asm.lsl_imm(4, 4, 3)  # row stride bytes = ld * 8
    asm.movz(5, 0)  # i = 0

    asm.label("_mv_loop")
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.mov(9, 0)  # Ai_ptr
    asm.mov(10, 1)  # x_ptr
    asm.subs_imm(11, 3, 4)
    asm.b_cond("lo", "_mv_rem2")
    asm.label("_mv_d4")
    asm.ldp_q_post(2, 3, 9, 32)
    asm.ldp_q_post(4, 5, 10, 32)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 3, 5)
    asm.subs_imm(11, 11, 4)
    asm.b_cond("hs", "_mv_d4")

    asm.label("_mv_rem2")
    asm.tbz(3, 1, "_mv_tail")
    asm.ldr_q_post(2, 9, 16)
    asm.ldr_q_post(4, 10, 16)
    asm.fmla_2d(0, 2, 4)

    asm.label("_mv_tail")
    asm.fadd_2d(0, 0, 1)
    asm.faddp_d(0, 0)
    asm.tbz(3, 0, "_mv_store")
    asm.ldr_d(2, 9, 0)
    asm.ldr_d(4, 10, 0)
    asm.fmadd_d(0, 2, 4, 0)

    asm.label("_mv_store")
    asm.str_d_reg_lsl3(0, 2, 5)
    asm.add(0, 0, 4)
    asm.add_imm(5, 5, 1)
    asm.cmp(5, 3)
    asm.b_cond("lo", "_mv_loop")

    asm.label("_mv_done")
    asm.ret()


def emit_chol_factor_neon(asm: Arm64Asm) -> None:
    """_chol_factor_neon(x0=A, x1=L, x2=m, x3=ld) -> x0=0 on success, exits 11 on non-SPD pivot.

    Leaf routine (zero stack spills, zero multiplies) with inlined 4-wide NEON dot
    (exact IEEE-754 order as _dot_neon) and `movi.2d #0` rename zeros so Cholesky
    dot iterations never stall on the prior iteration's `fdiv`.
    Pivot guard uses ordered `fcmp_d` + `b.gt` against 1e-15 (rejects NaN & <= 1e-15).
    """
    asm.label("_chol_factor_neon")
    asm.cbz(2, "_cf_ok")
    asm.mov(4, 1)  # x4 = L_base
    asm.lsl_imm(3, 3, 3)  # x3 = ld_bytes = ld * 8
    asm.movz(5, 0)  # x5 = i = 0

    asm.label("_cf_i_loop")
    asm.cbz(5, "_cf_diag")
    asm.movz(6, 0)  # x6 = j = 0
    asm.mov(7, 4)  # x7 = Lj = L_base

    asm.label("_cf_j_loop")
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.mov(9, 1)  # Li_ptr
    asm.mov(10, 7)  # Lj_ptr
    asm.subs_imm(11, 6, 4)
    asm.b_cond("lo", "_cf_j_rem2")
    asm.label("_cf_j_d4")
    asm.ldp_q_post(2, 3, 9, 32)
    asm.ldp_q_post(4, 5, 10, 32)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 3, 5)
    asm.subs_imm(11, 11, 4)
    asm.b_cond("hs", "_cf_j_d4")

    asm.label("_cf_j_rem2")
    asm.tbz(6, 1, "_cf_j_tail")
    asm.ldr_q_post(2, 9, 16)
    asm.ldr_q_post(4, 10, 16)
    asm.fmla_2d(0, 2, 4)

    asm.label("_cf_j_tail")
    asm.fadd_2d(0, 0, 1)
    asm.faddp_d(0, 0)
    asm.tbz(6, 0, "_cf_j_upd")
    asm.ldr_d(2, 9, 0)
    asm.ldr_d(4, 10, 0)
    asm.fmadd_d(0, 2, 4, 0)

    asm.label("_cf_j_upd")
    asm.ldr_d_reg_lsl3(1, 0, 6)  # Ai[j]
    asm.fsub_d(1, 1, 0)
    asm.ldr_d_reg_lsl3(2, 7, 6)  # Lj[j]
    asm.fdiv_d(1, 1, 2)
    asm.str_d_reg_lsl3(1, 1, 6)  # Li[j]
    asm.add(7, 7, 3)  # Lj += ld_bytes
    asm.add_imm(6, 6, 1)
    asm.cmp(6, 5)
    asm.b_cond("lo", "_cf_j_loop")

    asm.label("_cf_diag")
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.mov(9, 1)  # Li_ptr (single load per element for self-dot)
    asm.subs_imm(11, 5, 4)
    asm.b_cond("lo", "_cf_d_rem2")
    asm.label("_cf_d_d4")
    asm.ldp_q_post(2, 3, 9, 32)
    asm.fmla_2d(0, 2, 2)
    asm.fmla_2d(1, 3, 3)
    asm.subs_imm(11, 11, 4)
    asm.b_cond("hs", "_cf_d_d4")

    asm.label("_cf_d_rem2")
    asm.tbz(5, 1, "_cf_d_tail")
    asm.ldr_q_post(2, 9, 16)
    asm.fmla_2d(0, 2, 2)

    asm.label("_cf_d_tail")
    asm.fadd_2d(0, 0, 1)
    asm.faddp_d(0, 0)
    asm.tbz(5, 0, "_cf_d_chk")
    asm.ldr_d(2, 9, 0)
    asm.fmadd_d(0, 2, 2, 0)

    asm.label("_cf_d_chk")
    asm.ldr_d_reg_lsl3(1, 0, 5)  # Ai[i]
    asm.fsub_d(1, 1, 0)  # diag = Ai[i] - dot
    asm.ldr_d_lit(2, "c_eps_chol")
    asm.fcmp_d(1, 2)
    asm.b_cond("gt", "_cf_pivot_ok")
    emit_exit(asm, 11)

    asm.label("_cf_pivot_ok")
    asm.fsqrt_d(1, 1)
    asm.str_d_reg_lsl3(1, 1, 5)  # Li[i]

    # Zero upper triangle Li[i+1..m-1] via 16-byte stores + scalar tail
    asm.add_imm(6, 5, 1)
    asm.sub(11, 2, 6)  # rem = m - (i + 1)
    asm.cbz(11, "_cf_next_i")
    asm.add(12, 1, 6, shift_lsl=3)
    asm.movi_2d_zero(0)
    asm.subs_imm(9, 11, 2)
    asm.b_cond("lo", "_cf_zu_1")
    asm.label("_cf_zu_2")
    asm.str_q_post(0, 12, 16)
    asm.subs_imm(9, 9, 2)
    asm.b_cond("hs", "_cf_zu_2")
    asm.label("_cf_zu_1")
    asm.tbz(11, 0, "_cf_next_i")
    asm.str_d(0, 12, 0)

    asm.label("_cf_next_i")
    asm.add(0, 0, 3)  # Ai += ld_bytes
    asm.add(1, 1, 3)  # Li += ld_bytes
    asm.add_imm(5, 5, 1)
    asm.cmp(5, 2)
    asm.b_cond("lo", "_cf_i_loop")

    asm.label("_cf_ok")
    asm.movz(0, 0)
    asm.ret()


def emit_chol_solve_neon(asm: Arm64Asm) -> None:
    """_chol_solve_neon(x0=L, x1=m, x2=ld, x3=b, x4=x) -> solves L L^T x = b.

    Leaf routine (zero stack spills, zero multiplies): forward substitution uses
    inlined 4-wide NEON dot; back substitution uses 4-wide indexed NEON FMLS.2D.
    """
    asm.label("_chol_solve_neon")
    asm.cbz(1, "_cs_done")
    asm.lsl_imm(2, 2, 3)  # x2 = ld_bytes = ld * 8
    asm.mov(5, 0)  # x5 = Li = L
    asm.movz(6, 0)  # x6 = i = 0

    # Forward: L y = b
    asm.label("_cs_fwd")
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.mov(9, 5)  # Li_ptr
    asm.mov(10, 4)  # x_ptr
    asm.subs_imm(11, 6, 4)
    asm.b_cond("lo", "_cs_fwd_rem2")
    asm.label("_cs_fwd_d4")
    asm.ldp_q_post(2, 3, 9, 32)
    asm.ldp_q_post(4, 5, 10, 32)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 3, 5)
    asm.subs_imm(11, 11, 4)
    asm.b_cond("hs", "_cs_fwd_d4")

    asm.label("_cs_fwd_rem2")
    asm.tbz(6, 1, "_cs_fwd_tail")
    asm.ldr_q_post(2, 9, 16)
    asm.ldr_q_post(4, 10, 16)
    asm.fmla_2d(0, 2, 4)

    asm.label("_cs_fwd_tail")
    asm.fadd_2d(0, 0, 1)
    asm.faddp_d(0, 0)
    asm.tbz(6, 0, "_cs_fwd_upd")
    asm.ldr_d(2, 9, 0)
    asm.ldr_d(4, 10, 0)
    asm.fmadd_d(0, 2, 4, 0)

    asm.label("_cs_fwd_upd")
    asm.ldr_d_reg_lsl3(1, 3, 6)  # b[i]
    asm.fsub_d(1, 1, 0)
    asm.ldr_d_reg_lsl3(2, 5, 6)  # Li[i]
    asm.fdiv_d(1, 1, 2)
    asm.str_d_reg_lsl3(1, 4, 6)  # x[i]
    asm.add(5, 5, 2)  # Li += ld_bytes
    asm.add_imm(6, 6, 1)
    asm.cmp(6, 1)
    asm.b_cond("lo", "_cs_fwd")

    # Backward: L^T x = y (x5 already equals L + m*ld_bytes, x6 == m)
    asm.label("_cs_bwd")
    asm.sub_imm(6, 6, 1)  # i = ii - 1
    asm.sub(5, 5, 2)  # Li -= ld_bytes
    asm.ldr_d_reg_lsl3(0, 4, 6)  # x[i]
    asm.ldr_d_reg_lsl3(1, 5, 6)  # Li[i]
    asm.fdiv_d(0, 0, 1)  # xi in d0 (v0[0])
    asm.str_d_reg_lsl3(0, 4, 6)
    asm.cbz(6, "_cs_done")

    asm.mov(9, 4)  # x_ptr
    asm.mov(10, 5)  # Li_ptr
    asm.subs_imm(11, 6, 4)
    asm.b_cond("lo", "_cs_bwd_rem2")
    asm.label("_cs_bwd_v4")
    asm.ldp_q(2, 3, 9, 0)
    asm.ldp_q_post(4, 5, 10, 32)
    asm.fmls_2d_elem0(2, 4, 0)
    asm.fmls_2d_elem0(3, 5, 0)
    asm.stp_q_post(2, 3, 9, 32)
    asm.subs_imm(11, 11, 4)
    asm.b_cond("hs", "_cs_bwd_v4")

    asm.label("_cs_bwd_rem2")
    asm.tbz(6, 1, "_cs_bwd_tail")
    asm.ldr_q(2, 9, 0)
    asm.ldr_q_post(4, 10, 16)
    asm.fmls_2d_elem0(2, 4, 0)
    asm.str_q_post(2, 9, 16)

    asm.label("_cs_bwd_tail")
    asm.tbz(6, 0, "_cs_bwd")
    asm.ldr_d(2, 9, 0)
    asm.ldr_d(4, 10, 0)
    asm.fmsub_d(2, 4, 0, 2)
    asm.str_d(2, 9, 0)
    asm.b("_cs_bwd")

    asm.label("_cs_done")
    asm.ret()


def emit_cov_and_lw_neon(asm: Arm64Asm) -> None:
    """_cov_and_lw_neon(x0=R_base, x1=T_rows) -> d0=delta*, d1=mu_lw.

    Reads N, stride_N from CTX (X19). Writes:
      - SCR_MU[0..stride_N-1]
      - SCR_S_PAD[N x stride_N]
      - SCR_SLW_PAD[N x stride_N]

    Uses 4-row blocked 128-bit NEON `.2d` rank-1 outer product accumulation
    (8 NEON FMAs per single S[i, j..j+3] pair load/store!) + exact Ledoit-Wolf
    (2004) scaled-identity analytical shrinkage matching sklearn to <1e-15.
    """
    asm.label("_cov_and_lw_neon")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)
    asm.stp_pre(28, 29, SP, -16)  # save x28, reuse x29 only as saved reg (no frame ptr use)

    asm.mov(20, 0)  # R_base
    asm.mov(21, 1)  # T_rows
    asm.ldr(22, 19, CTX_N)  # N
    asm.ldr(23, 19, CTX_STRIDE)  # stride_N (even)
    asm.lsl_imm(24, 23, 3)  # row_bytes = stride_N * 8

    # 1. Zero SCR_MU[0..stride_N-1], SCR_X0..X3 padding tails, and SCR_S_PAD[0..N*stride_N-1]
    _ptr_from_ctx(asm, 25, SCR_MU)
    _zero_qwords(asm, 25, 23, 9, 10, "mu")
    _ptr_from_ctx(asm, 26, SCR_S_PAD)
    asm.mul(11, 22, 23)
    _zero_qwords(asm, 26, 11, 9, 10, "spad")

    # Zero SCR_X0..SCR_X3 padding lanes [N..stride_N-1] so padding never enters outer product
    _ptr_from_ctx(asm, 28, SCR_X0)
    asm.movi_2d_zero(0)
    asm.mov(9, 22)
    asm.label("_cov_zx_pad")
    asm.cmp(9, 23)
    asm.b_cond("hs", "_cov_mean_init")
    asm.add_imm(10, 28, 1024)
    asm.add_imm(11, 28, 2048)
    asm.add_imm(12, 28, 3072)
    asm.str_d_reg_lsl3(0, 28, 9)
    asm.str_d_reg_lsl3(0, 10, 9)
    asm.str_d_reg_lsl3(0, 11, 9)
    asm.str_d_reg_lsl3(0, 12, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_cov_zx_pad")

    # 2. Mean pass: accumulate R[t, 0..N-1] into SCR_MU (strictly excludes padding cols N..stride_N-1)
    asm.label("_cov_mean_init")
    asm.movz(9, 0)  # t = 0
    asm.mov(10, 20)  # Rt = R_base
    asm.label("_cov_mean_t")
    asm.mov(11, 25)  # mu_p
    asm.mov(12, 10)  # Rt_p
    asm.subs_imm(13, 22, 2)  # rem - 2 (N >= 2)
    asm.label("_cov_mean_j")
    asm.ldr_q(0, 11, 0)
    asm.ldr_q_post(1, 12, 16)
    asm.fadd_2d(0, 0, 1)
    asm.str_q_post(0, 11, 16)
    asm.subs_imm(13, 13, 2)
    asm.b_cond("hs", "_cov_mean_j")
    asm.tbz(22, 0, "_cov_mean_next")
    asm.ldr_d(0, 11, 0)
    asm.ldr_d(1, 12, 0)
    asm.fadd_d(0, 0, 1)
    asm.str_d(0, 11, 0)
    asm.label("_cov_mean_next")
    asm.add(10, 10, 24)
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 21)
    asm.b_cond("lo", "_cov_mean_t")

    asm.label("_cov_mean_scale")
    asm.ucvtf_d_x(8, 21)  # d8 = (double)T_rows
    asm.ldr_d_lit(9, "c_one")
    asm.fdiv_d(9, 9, 8)  # d9 = inv_T = 1.0 / T_rows
    asm.dup_2d_elem0(10, 9)  # v10 = {inv_T, inv_T}
    asm.mov(11, 25)
    asm.mov(13, 23)
    asm.label("_cov_ms_j")
    asm.ldr_q(0, 11, 0)
    asm.fmul_2d(0, 0, 10)
    asm.str_q_post(0, 11, 16)
    asm.subs_imm(13, 13, 2)
    asm.b_cond("ne", "_cov_ms_j")
    # Zero mu[N..stride_N-1]
    asm.movi_2d_zero(0)
    asm.mov(9, 22)
    asm.label("_cov_ms_p2")
    asm.cmp(9, 23)
    asm.b_cond("hs", "_cov_outer_init")
    asm.str_d_reg_lsl3(0, 25, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_cov_ms_p2")

    # 3. 4-row blocked NEON outer product + beta_raw accumulation (d15 = beta_raw)
    asm.label("_cov_outer_init")
    asm.movi_2d_zero(15)  # d15 = beta_raw = 0.0
    asm.movz(27, 0)  # t = 0
    _ptr_from_ctx(asm, 28, SCR_X0)  # X0 base; X1=X0+1024, X2=X0+2048, X3=X0+3072

    asm.label("_cov_t4_loop")
    asm.add_imm(9, 27, 4)
    asm.cmp(9, 21)
    asm.b_cond("hi", "_cov_t1_loop")

    # Center 4 rows R[t..t+3] into SCR_X0..SCR_X3 and compute norm2^2 for each
    asm.mul(9, 27, 24)
    asm.add(0, 20, 9)  # R0
    asm.add(1, 0, 24)  # R1
    asm.add(2, 1, 24)  # R2
    asm.add(3, 2, 24)  # R3
    asm.mov(4, 28)  # X0
    asm.add_imm(5, 28, 1024)  # X1
    asm.add_imm(6, 28, 2048)  # X2
    asm.add_imm(7, 28, 3072)  # X3
    asm.mov(10, 25)  # mu

    asm.movi_2d_zero(11)  # vn0
    asm.movi_2d_zero(12)  # vn1
    asm.movi_2d_zero(13)  # vn2
    asm.movi_2d_zero(14)  # vn3

    asm.subs_imm(11, 22, 2)  # rem - 2 (N >= 2)
    asm.label("_cov_c4_j")
    asm.ldr_q_post(0, 10, 16)  # vm = mu[j..j+1]
    asm.ldr_q_post(1, 0, 16)
    asm.ldr_q_post(2, 1, 16)
    asm.ldr_q_post(3, 2, 16)
    asm.ldr_q_post(4, 3, 16)
    asm.fsub_2d(1, 1, 0)
    asm.fsub_2d(2, 2, 0)
    asm.fsub_2d(3, 3, 0)
    asm.fsub_2d(4, 4, 0)
    asm.str_q_post(1, 4, 16)
    asm.str_q_post(2, 5, 16)
    asm.str_q_post(3, 6, 16)
    asm.str_q_post(4, 7, 16)
    asm.fmla_2d(11, 1, 1)
    asm.fmla_2d(12, 2, 2)
    asm.fmla_2d(13, 3, 3)
    asm.fmla_2d(14, 4, 4)
    asm.subs_imm(11, 11, 2)
    asm.b_cond("hs", "_cov_c4_j")

    asm.faddp_d(11, 11)
    asm.faddp_d(12, 12)
    asm.faddp_d(13, 13)
    asm.faddp_d(14, 14)
    asm.tbz(22, 0, "_cov_c4_norms")
    asm.ldr_d(0, 10, 0)
    asm.ldr_d(1, 0, 0)
    asm.ldr_d(2, 1, 0)
    asm.ldr_d(3, 2, 0)
    asm.ldr_d(4, 3, 0)
    asm.fsub_d(1, 1, 0)
    asm.fsub_d(2, 2, 0)
    asm.fsub_d(3, 3, 0)
    asm.fsub_d(4, 4, 0)
    asm.str_d(1, 4, 0)
    asm.str_d(2, 5, 0)
    asm.str_d(3, 6, 0)
    asm.str_d(4, 7, 0)
    asm.fmadd_d(11, 1, 1, 11)
    asm.fmadd_d(12, 2, 2, 12)
    asm.fmadd_d(13, 3, 3, 13)
    asm.fmadd_d(14, 4, 4, 14)

    asm.label("_cov_c4_norms")
    asm.fmadd_d(15, 11, 11, 15)
    asm.fmadd_d(15, 12, 12, 15)
    asm.fmadd_d(15, 13, 13, 15)
    asm.fmadd_d(15, 14, 14, 15)

    # Outer product: for i = 0..N-1, j = (i & ~1)..stride_N-1 (4-wide bottom-tested, indexed FMLA)
    asm.movz(9, 0)  # i = 0
    asm.mov(10, 26)  # Si = SCR_S_PAD
    asm.add_imm(5, 28, 1024)  # X1
    asm.add_imm(6, 28, 2048)  # X2
    asm.add_imm(7, 28, 3072)  # X3

    asm.label("_cov_o4_i")
    asm.ldr_d_reg_lsl3(16, 28, 9)  # x0[i] in v16[0]
    asm.ldr_d_reg_lsl3(17, 5, 9)  # x1[i] in v17[0]
    asm.ldr_d_reg_lsl3(18, 6, 9)  # x2[i] in v18[0]
    asm.ldr_d_reg_lsl3(19, 7, 9)  # x3[i] in v19[0]

    # j_start = i & ~1, rem = stride_N - j_start (even, >= 2)
    asm.lsr_imm(11, 9, 1)
    asm.lsl_imm(11, 11, 1)  # j_start
    asm.lsl_imm(12, 11, 3)  # j_bytes
    asm.sub(11, 23, 11)  # rem = stride_N - j_start
    asm.add(13, 10, 12)  # Si + j
    asm.add(0, 28, 12)  # X0 + j
    asm.add(1, 5, 12)  # X1 + j
    asm.add(2, 6, 12)  # X2 + j
    asm.add(3, 7, 12)  # X3 + j

    asm.subs_imm(14, 11, 4)
    asm.b_cond("lo", "_cov_o4_j2")
    asm.label("_cov_o4_j4")
    asm.ldp_q(20, 21, 13, 0)  # s0, s1
    asm.ldp_q_post(22, 23, 0, 32)  # x0
    asm.ldp_q_post(24, 25, 1, 32)  # x1
    asm.ldp_q_post(26, 27, 2, 32)  # x2
    asm.ldp_q_post(28, 29, 3, 32)  # x3
    asm.fmla_2d_elem0(20, 22, 16)
    asm.fmla_2d_elem0(21, 23, 16)
    asm.fmla_2d_elem0(20, 24, 17)
    asm.fmla_2d_elem0(21, 25, 17)
    asm.fmla_2d_elem0(20, 26, 18)
    asm.fmla_2d_elem0(21, 27, 18)
    asm.fmla_2d_elem0(20, 28, 19)
    asm.fmla_2d_elem0(21, 29, 19)
    asm.stp_q_post(20, 21, 13, 32)
    asm.subs_imm(14, 14, 4)
    asm.b_cond("hs", "_cov_o4_j4")

    asm.label("_cov_o4_j2")
    asm.tbz(11, 1, "_cov_o4_next_i")
    asm.ldr_q(20, 13, 0)
    asm.ldr_q(22, 0, 0)
    asm.ldr_q(24, 1, 0)
    asm.ldr_q(26, 2, 0)
    asm.ldr_q(28, 3, 0)
    asm.fmla_2d_elem0(20, 22, 16)
    asm.fmla_2d_elem0(20, 24, 17)
    asm.fmla_2d_elem0(20, 26, 18)
    asm.fmla_2d_elem0(20, 28, 19)
    asm.str_q(20, 13, 0)

    asm.label("_cov_o4_next_i")
    asm.add(10, 10, 24)
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 22)
    asm.b_cond("lo", "_cov_o4_i")

    asm.add_imm(27, 27, 4)
    asm.b("_cov_t4_loop")

    # Remainder rows t = t .. T_rows - 1 (1 row at a time)
    asm.label("_cov_t1_loop")
    asm.cmp(27, 21)
    asm.b_cond("hs", "_cov_scale_mirror")
    asm.mul(9, 27, 24)
    asm.add(0, 20, 9)  # R0
    asm.mov(4, 28)  # X0
    asm.mov(10, 25)  # mu
    asm.movi_2d_zero(11)
    asm.subs_imm(11, 22, 2)  # rem - 2 (N >= 2)
    asm.label("_cov_c1_j")
    asm.ldr_q_post(0, 10, 16)
    asm.ldr_q_post(1, 0, 16)
    asm.fsub_2d(1, 1, 0)
    asm.str_q_post(1, 4, 16)
    asm.fmla_2d(11, 1, 1)
    asm.subs_imm(11, 11, 2)
    asm.b_cond("hs", "_cov_c1_j")
    asm.faddp_d(11, 11)
    asm.tbz(22, 0, "_cov_c1_norm")
    asm.ldr_d(0, 10, 0)
    asm.ldr_d(1, 0, 0)
    asm.fsub_d(1, 1, 0)
    asm.str_d(1, 4, 0)
    asm.fmadd_d(11, 1, 1, 11)
    asm.label("_cov_c1_norm")
    asm.fmadd_d(15, 11, 11, 15)

    asm.movz(9, 0)
    asm.mov(10, 26)
    asm.label("_cov_o1_i")
    asm.ldr_d_reg_lsl3(16, 28, 9)
    asm.lsr_imm(11, 9, 1)
    asm.lsl_imm(11, 11, 1)
    asm.lsl_imm(12, 11, 3)
    asm.sub(11, 23, 11)  # rem = stride_N - j_start (even, >= 2)
    asm.add(13, 10, 12)
    asm.add(0, 28, 12)
    asm.label("_cov_o1_j")
    asm.ldr_q(20, 13, 0)
    asm.ldr_q_post(22, 0, 16)
    asm.fmla_2d_elem0(20, 22, 16)
    asm.str_q_post(20, 13, 16)
    asm.subs_imm(11, 11, 2)
    asm.b_cond("ne", "_cov_o1_j")
    asm.add(10, 10, 24)
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 22)
    asm.b_cond("lo", "_cov_o1_i")

    asm.add_imm(27, 27, 1)
    asm.b("_cov_t1_loop")

    # 4. Scale S by inv_T (d9), mirror upper -> lower triangle, compute trace_S (d11)
    asm.label("_cov_scale_mirror")
    asm.movi_2d_zero(11)  # d11 = trace_S = 0.0
    asm.movi_2d_zero(7)  # zero
    asm.movz(9, 0)  # i = 0
    asm.mov(10, 26)  # Si = SCR_S_PAD
    asm.label("_cov_sm_i")
    asm.mov(11, 9)  # j = i
    asm.mov(12, 10)  # Sj = Si
    asm.label("_cov_sm_j")
    asm.ldr_d_reg_lsl3(0, 10, 11)
    asm.fmul_d(0, 0, 9)  # val = Si[j] * inv_T
    asm.str_d_reg_lsl3(0, 10, 11)
    asm.str_d_reg_lsl3(0, 12, 9)  # Mirror S[j, i] = val (running Sj pointer, zero mul!)
    asm.add(12, 12, 24)
    asm.add_imm(11, 11, 1)
    asm.cmp(11, 22)
    asm.b_cond("lo", "_cov_sm_j")
    asm.label("_cov_sm_pad")
    asm.cmp(11, 23)
    asm.b_cond("hs", "_cov_sm_tr")
    asm.str_d_reg_lsl3(7, 10, 11)
    asm.add_imm(11, 11, 1)
    asm.b("_cov_sm_pad")
    asm.label("_cov_sm_tr")
    asm.ldr_d_reg_lsl3(0, 10, 9)  # Si[i]
    asm.fadd_d(11, 11, 0)  # trace_S += Si[i]
    asm.add(10, 10, 24)
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 22)
    asm.b_cond("lo", "_cov_sm_i")

    # 5. Ledoit-Wolf (2004) scaled-identity shrinkage delta* & Sigma_LW
    asm.label("_cov_lw_stats")
    asm.ucvtf_d_x(12, 22)  # d12 = (double)N
    asm.fdiv_d(1, 11, 12)  # d1 = mu_lw = trace_S / N

    # delta_raw = sum_{i,j} S_{ij}^2 via NEON fmla_2d
    asm.movi_2d_zero(2)
    asm.mov(10, 26)
    asm.mul(11, 22, 23)  # N * stride_N (even, >= 4)
    asm.label("_cov_draw_loop")
    asm.ldr_q_post(3, 10, 16)
    asm.fmla_2d(2, 3, 3)
    asm.subs_imm(11, 11, 2)
    asm.b_cond("ne", "_cov_draw_loop")
    asm.faddp_d(2, 2)  # d2 = delta_raw

    # delta_centered = sum_{i,j} (S_ij - mu_lw * I_ij)^2
    # = delta_raw + sum_i ((S_ii - mu_lw)^2 - S_ii^2), clamped >= 0
    asm.fmov_d(3, 2)  # d3 = delta_centered
    asm.movz(9, 0)
    asm.mov(10, 26)
    asm.label("_cov_dc_i")
    asm.ldr_d_reg_lsl3(4, 10, 9)  # S_ii
    asm.fsub_d(5, 4, 1)  # S_ii - mu_lw
    asm.fmadd_d(3, 5, 5, 3)
    asm.fmsub_d(3, 4, 4, 3)
    asm.add(10, 10, 24)
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 22)
    asm.b_cond("lo", "_cov_dc_i")

    asm.movi_2d_zero(7)  # 0.0
    asm.fmax_d(3, 3, 7)  # max(delta_centered, 0.0)
    asm.fdiv_d(3, 3, 12)  # d3 = delta = delta_centered / N

    # beta = (beta_raw * inv_T - delta_raw) / (N * T_rows)
    asm.fmul_d(4, 15, 9)  # beta_raw * inv_T
    asm.fsub_d(4, 4, 2)  # - delta_raw
    asm.fmul_d(5, 12, 8)  # N * T_rows
    asm.fdiv_d(4, 4, 5)  # d4 = beta
    asm.fmax_d(4, 4, 7)  # max(beta, 0.0)
    asm.fmin_d(4, 4, 3)  # min(beta, delta)

    # shr = (delta > 0.0) ? (beta / delta) : 0.0
    asm.movi_2d_zero(0)  # d0 = 0.0
    asm.fcmp_d_zero(3)
    asm.b_cond("ls", "_cov_build_slw")  # ordered <= 0 -> shr = 0
    asm.fdiv_d(0, 4, 3)  # d0 = delta*

    # 6. Build SCR_SLW_PAD = (1 - delta*) * S + (delta* * mu_lw) * I via NEON fmul_2d
    asm.label("_cov_build_slw")
    asm.ldr_d_lit(5, "c_one")
    asm.fsub_d(5, 5, 0)  # 1 - shr
    asm.dup_2d_elem0(5, 5)  # v5 = {1-shr, 1-shr}
    asm.fmul_d(6, 0, 1)  # d6 = diag_add = shr * mu_lw

    _ptr_from_ctx(asm, 27, SCR_SLW_PAD)
    asm.mov(10, 26)  # S_src
    asm.mov(11, 27)  # Slw_dst
    asm.mul(12, 22, 23)  # N * stride_N (even, >= 4)
    asm.label("_cov_slw_v")
    asm.ldr_q_post(3, 10, 16)
    asm.fmul_2d(3, 3, 5)
    asm.str_q_post(3, 11, 16)
    asm.subs_imm(12, 12, 2)
    asm.b_cond("ne", "_cov_slw_v")

    asm.movz(9, 0)
    asm.mov(10, 27)
    asm.label("_cov_slw_dloop")
    asm.ldr_d_reg_lsl3(3, 10, 9)
    asm.fadd_d(3, 3, 6)
    asm.str_d_reg_lsl3(3, 10, 9)
    asm.add(10, 10, 24)
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 22)
    asm.b_cond("lo", "_cov_slw_dloop")

    asm.label("_cov_done")
    # d0 = delta*, d1 = mu_lw
    asm.ldp_post(28, 29, SP, 16)
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_solve_lo_gmvp_neon(asm: Arm64Asm) -> None:
    """_solve_lo_gmvp_neon(x0=Sigma, x1=w_out) -> d0=kkt_gap.

    Stage A: NEON pairwise SMO warm-up (up to min(qp_max_iter, 2000) steps,
             gradient update via NEON fsub_2d + fmla_2d).
    Stage B: Exact Active-Set Cholesky KKT polish (up to 200 steps).
    Guard: verifies final KKT gap < 1e-10 via ordered `b.mi`; exits 12 on failure.
    """
    asm.label("_solve_lo_gmvp_neon")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)
    asm.stp_pre(28, 29, SP, -16)

    asm.mov(20, 0)  # Sigma
    asm.mov(21, 1)  # w_out
    asm.ldr(22, 19, CTX_N)  # N
    asm.ldr(23, 19, CTX_STRIDE)  # stride_N
    asm.lsl_imm(24, 23, 3)  # stride_bytes
    _ptr_from_ctx(asm, 25, SCR_G)  # g

    # Initialize w = 1/N (padded tail = 0)
    asm.ucvtf_d_x(0, 22)
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(0, 1, 0)
    asm.movi_2d_zero(1)
    asm.movz(9, 0)
    asm.label("_gmvp_init_w")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_gmvp_init_pad")
    asm.str_d_reg_lsl3(0, 21, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_gmvp_init_w")
    asm.label("_gmvp_init_pad")
    asm.cmp(9, 23)
    asm.b_cond("hs", "_gmvp_init_g")
    asm.str_d_reg_lsl3(1, 21, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_gmvp_init_pad")

    # g = Sigma @ w
    asm.label("_gmvp_init_g")
    asm.mov(0, 20)
    asm.mov(1, 21)
    asm.mov(2, 25)
    asm.mov(3, 22)
    asm.mov(4, 23)
    asm.bl("_matvec_neon")

    # Stage A: Pairwise SMO warm-up
    asm.ldr(26, 19, CTX_QP_MAXITER)
    asm.movz(9, 2000)
    asm.cmp(26, 9)
    asm.csel(26, 26, 9, "lo")  # smo_iters = min(qp_max_iter, 2000)
    asm.movz(27, 0)  # it = 0

    asm.label("_gmvp_smo_loop")
    asm.cmp(27, 26)
    asm.b_cond("hs", "_gmvp_as_init")

    # Find j_min = argmin g[k], i_max = argmax_{w[k]>0} g[k] (bottom-tested)
    asm.movz(10, 0)  # j_min
    asm.ldr_d(0, 25, 0)  # g_min = g[0]
    asm.movz(11, 0)  # i_max
    asm.ldr_d_lit(1, "c_neg_huge")  # g_max = -1e300
    asm.movz(12, 0)  # k = 0
    asm.label("_gmvp_smo_scan")
    asm.ldr_d_reg_lsl3(2, 25, 12)  # gk
    asm.fcmp_d(2, 0)
    asm.b_cond("ge", "_gmvp_smo_chkmax")
    asm.fmov_d(0, 2)
    asm.mov(10, 12)
    asm.label("_gmvp_smo_chkmax")
    asm.ldr_d_reg_lsl3(3, 21, 12)  # wk
    asm.fcmp_d_zero(3)
    asm.b_cond("ls", "_gmvp_smo_nextk")
    asm.fcmp_d(2, 1)
    asm.b_cond("ls", "_gmvp_smo_nextk")
    asm.fmov_d(1, 2)
    asm.mov(11, 12)
    asm.label("_gmvp_smo_nextk")
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 22)
    asm.b_cond("lo", "_gmvp_smo_scan")

    asm.label("_gmvp_smo_step")
    asm.fsub_d(2, 1, 0)  # gap = g_max - g_min
    asm.ldr_d_lit(3, "c_smo_tol")
    asm.fcmp_d(2, 3)
    asm.b_cond("ls", "_gmvp_as_init")  # converged warm-up

    # d = Sigma[i,i] + Sigma[j,j] - 2*Sigma[i,j]
    asm.mul(13, 11, 24)
    asm.add(13, 20, 13)  # Si
    asm.mul(14, 10, 24)
    asm.add(14, 20, 14)  # Sj
    asm.ldr_d_reg_lsl3(3, 13, 11)  # S_ii
    asm.ldr_d_reg_lsl3(4, 14, 10)  # S_jj
    asm.ldr_d_reg_lsl3(5, 13, 10)  # S_ij
    asm.fadd_d(3, 3, 4)
    asm.fsub_d(3, 3, 5)
    asm.fsub_d(3, 3, 5)  # d
    asm.fcmp_d_zero(3)
    asm.b_cond("ls", "_gmvp_as_init")

    asm.fdiv_d(4, 2, 3)  # alpha = gap / d
    asm.ldr_d_reg_lsl3(5, 21, 11)  # w[i_max]
    asm.fmin_d(4, 4, 5)  # alpha = min(alpha, w[i_max])
    asm.fsub_d(5, 5, 4)
    asm.str_d_reg_lsl3(5, 21, 11)  # w[i_max] -= alpha
    asm.ldr_d_reg_lsl3(6, 21, 10)  # w[j_min]
    asm.fadd_d(6, 6, 4)
    asm.str_d_reg_lsl3(6, 21, 10)  # w[j_min] += alpha

    # NEON gradient update: g[k] += alpha * (Sj[k] - Si[k]) (bottom-tested, indexed FMLA)
    asm.mov(12, 25)  # g_p
    asm.mov(15, 23)  # rem = stride_N (even, >= 2)
    asm.label("_gmvp_smo_upd")
    asm.ldr_q(5, 12, 0)
    asm.ldr_q_post(6, 14, 16)  # Sj
    asm.ldr_q_post(7, 13, 16)  # Si
    asm.fsub_2d(6, 6, 7)
    asm.fmla_2d_elem0(5, 6, 4)
    asm.str_q_post(5, 12, 16)
    asm.subs_imm(15, 15, 2)
    asm.b_cond("ne", "_gmvp_smo_upd")

    asm.label("_gmvp_smo_nextit")
    asm.add_imm(27, 27, 1)
    asm.b("_gmvp_smo_loop")

    # Stage B: Exact Active-Set Cholesky Polish
    asm.label("_gmvp_as_init")
    _ptr_from_ctx(asm, 26, SCR_QP_ACT)  # active[0..N-1]
    asm.ldr_d_lit(0, "c_act_tol_12")
    asm.movi_2d_zero(1)  # 0.0
    asm.movz(9, 0)  # k
    asm.movz(10, 0)  # n_act
    asm.label("_gmvp_mark_act")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_gmvp_chk_empty")
    asm.ldr_d_reg_lsl3(2, 21, 9)
    asm.fcmp_d(2, 0)
    asm.b_cond("gt", "_gmvp_is_act")
    asm.movz(11, 0)
    asm.strb_reg(11, 26, 9)
    asm.str_d_reg_lsl3(1, 21, 9)
    asm.b("_gmvp_mark_next")
    asm.label("_gmvp_is_act")
    asm.movz(11, 1)
    asm.strb_reg(11, 26, 9)
    asm.add_imm(10, 10, 1)
    asm.label("_gmvp_mark_next")
    asm.add_imm(9, 9, 1)
    asm.b("_gmvp_mark_act")

    asm.label("_gmvp_chk_empty")
    asm.cbnz(10, "_gmvp_as_loop_init")
    # Fallback: activate minimum diagonal asset
    asm.movz(11, 0)  # best
    asm.ldr_d(0, 20, 0)  # best_d
    asm.movz(9, 1)
    asm.label("_gmvp_min_diag")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_gmvp_set_best")
    asm.mul(12, 9, 24)
    asm.add(12, 20, 12)
    asm.ldr_d_reg_lsl3(2, 12, 9)
    asm.fcmp_d(2, 0)
    asm.b_cond("ge", "_gmvp_md_next")
    asm.fmov_d(0, 2)
    asm.mov(11, 9)
    asm.label("_gmvp_md_next")
    asm.add_imm(9, 9, 1)
    asm.b("_gmvp_min_diag")
    asm.label("_gmvp_set_best")
    asm.movz(12, 1)
    asm.strb_reg(12, 26, 11)
    asm.ldr_d_lit(2, "c_one")
    asm.str_d_reg_lsl3(2, 21, 11)

    asm.label("_gmvp_as_loop_init")
    _ptr_from_ctx(asm, 27, SCR_QP_IDX)  # idx[0..m-1]
    asm.movz(28, 0)  # as_it = 0

    asm.label("_gmvp_as_loop")
    asm.cmp_imm(28, 200)
    asm.b_cond("hs", "_gmvp_final_gap")

    # Build idx[0..m-1] -> x29 = m
    asm.movz(29, 0)  # m = 0
    asm.movz(9, 0)
    asm.label("_gmvp_build_idx")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_gmvp_build_sub")
    asm.ldrb_reg(10, 26, 9)
    asm.cbz(10, "_gmvp_bi_next")
    asm.str_reg_lsl3(9, 27, 29)
    asm.add_imm(29, 29, 1)
    asm.label("_gmvp_bi_next")
    asm.add_imm(9, 9, 1)
    asm.b("_gmvp_build_idx")

    asm.label("_gmvp_build_sub")
    asm.cbnz(29, "_gmvp_sub_ok")
    emit_exit(asm, 12)
    asm.label("_gmvp_sub_ok")

    # Fill SCR_SUBA[r*m + c] and SCR_QP_ONES[r] = 1.0
    _ptr_from_ctx(asm, 14, SCR_SUBA)
    _ptr_from_ctx(asm, 15, SCR_QP_ONES)
    asm.ldr_d_lit(0, "c_one")
    asm.movz(9, 0)  # r
    asm.label("_gmvp_fill_r")
    asm.cmp(9, 29)
    asm.b_cond("hs", "_gmvp_solve_sub")
    asm.str_d_reg_lsl3(0, 15, 9)
    asm.ldr_reg_lsl3(10, 27, 9)  # ir = idx[r]
    asm.mul(10, 10, 24)
    asm.add(10, 20, 10)  # Sigma[ir, :]
    asm.mul(11, 9, 29)
    asm.lsl_imm(11, 11, 3)
    asm.add(11, 14, 11)  # subA[r, :]
    asm.movz(12, 0)  # c
    asm.label("_gmvp_fill_c")
    asm.cmp(12, 29)
    asm.b_cond("hs", "_gmvp_fill_r_next")
    asm.ldr_reg_lsl3(13, 27, 12)  # ic = idx[c]
    asm.ldr_d_reg_lsl3(1, 10, 13)
    asm.str_d_reg_lsl3(1, 11, 12)
    asm.add_imm(12, 12, 1)
    asm.b("_gmvp_fill_c")
    asm.label("_gmvp_fill_r_next")
    asm.add_imm(9, 9, 1)
    asm.b("_gmvp_fill_r")

    asm.label("_gmvp_solve_sub")
    _ptr_from_ctx(asm, 0, SCR_SUBA)
    _ptr_from_ctx(asm, 1, SCR_SUBL)
    asm.mov(2, 29)
    asm.mov(3, 29)
    asm.bl("_chol_factor_neon")

    _ptr_from_ctx(asm, 0, SCR_SUBL)
    asm.mov(1, 29)
    asm.mov(2, 29)
    _ptr_from_ctx(asm, 3, SCR_QP_ONES)
    _ptr_from_ctx(asm, 4, SCR_QP_U)
    asm.bl("_chol_solve_neon")

    # sum_u = sum(u[0..m-1])
    _ptr_from_ctx(asm, 14, SCR_QP_U)
    _ptr_from_ctx(asm, 15, SCR_QP_WSTAR)
    asm.movi_2d_zero(0)
    asm.movz(9, 0)
    asm.label("_gmvp_sumu")
    asm.cmp(9, 29)
    asm.b_cond("hs", "_gmvp_chk_sumu")
    asm.ldr_d_reg_lsl3(1, 14, 9)
    asm.fadd_d(0, 0, 1)
    asm.add_imm(9, 9, 1)
    asm.b("_gmvp_sumu")
    asm.label("_gmvp_chk_sumu")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_gmvp_comp_wstar")
    emit_exit(asm, 12)

    asm.label("_gmvp_comp_wstar")
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(1, 1, 0)  # inv_sum_u
    asm.ldr_d_lit(2, "c_pos_huge")  # min_ws = 1e300
    asm.movz(9, 0)
    asm.label("_gmvp_ws_loop")
    asm.cmp(9, 29)
    asm.b_cond("hs", "_gmvp_chk_minws")
    asm.ldr_d_reg_lsl3(3, 14, 9)
    asm.fmul_d(3, 3, 1)
    asm.str_d_reg_lsl3(3, 15, 9)
    asm.fmin_d(2, 2, 3)
    asm.add_imm(9, 9, 1)
    asm.b("_gmvp_ws_loop")

    asm.label("_gmvp_chk_minws")
    asm.ldr_d_lit(3, "c_neg_1e15")
    asm.fcmp_d(2, 3)
    asm.b_cond("ge", "_gmvp_primal_ok")

    # Drop blocking variable along feasible segment from w to w_star
    asm.ldr_d_lit(4, "c_pos_huge")  # best_theta
    asm.movz(10, 0)  # drop_r
    asm.movz(9, 0)
    asm.label("_gmvp_find_drop")
    asm.cmp(9, 29)
    asm.b_cond("hs", "_gmvp_apply_drop")
    asm.ldr_d_reg_lsl3(5, 15, 9)  # w_star[r]
    asm.fcmp_d_zero(5)
    asm.b_cond("ge", "_gmvp_fd_next")
    asm.ldr_reg_lsl3(11, 27, 9)  # k = idx[r]
    asm.ldr_d_reg_lsl3(6, 21, 11)  # wc = w[k]
    asm.fsub_d(7, 6, 5)  # wc - w_star[r]
    asm.fdiv_d(7, 6, 7)  # ratio
    asm.fcmp_d(7, 4)
    asm.b_cond("ge", "_gmvp_fd_next")
    asm.fmov_d(4, 7)
    asm.mov(10, 9)
    asm.label("_gmvp_fd_next")
    asm.add_imm(9, 9, 1)
    asm.b("_gmvp_find_drop")

    asm.label("_gmvp_apply_drop")
    asm.movi_2d_zero(7)  # 0.0
    asm.movz(9, 0)
    asm.label("_gmvp_upd_drop")
    asm.cmp(9, 29)
    asm.b_cond("hs", "_gmvp_clear_drop")
    asm.ldr_reg_lsl3(11, 27, 9)
    asm.ldr_d_reg_lsl3(5, 21, 11)  # w[k]
    asm.ldr_d_reg_lsl3(6, 15, 9)  # w_star[r]
    asm.fsub_d(6, 6, 5)
    asm.fmadd_d(5, 4, 6, 5)
    asm.fmax_d(5, 5, 7)
    asm.str_d_reg_lsl3(5, 21, 11)
    asm.add_imm(9, 9, 1)
    asm.b("_gmvp_upd_drop")
    asm.label("_gmvp_clear_drop")
    asm.ldr_reg_lsl3(11, 27, 10)  # idx[drop_r]
    asm.movz(12, 0)
    asm.strb_reg(12, 26, 11)
    asm.str_d_reg_lsl3(7, 21, 11)
    asm.add_imm(28, 28, 1)
    asm.b("_gmvp_as_loop")

    # Primal feasible: set w[idx[r]] = max(w_star[r], 0), normalize, check duals
    asm.label("_gmvp_primal_ok")
    _zero_qwords(asm, 21, 23, 9, 10, "gmvp_w")
    _ptr_from_ctx(asm, 15, SCR_QP_WSTAR)
    asm.movi_2d_zero(0)  # wsum = 0.0
    asm.movi_2d_zero(7)  # 0.0
    asm.movz(9, 0)
    asm.label("_gmvp_set_w")
    asm.cmp(9, 29)
    asm.b_cond("hs", "_gmvp_norm_w")
    asm.ldr_d_reg_lsl3(1, 15, 9)
    asm.fmax_d(1, 1, 7)
    asm.ldr_reg_lsl3(10, 27, 9)
    asm.str_d_reg_lsl3(1, 21, 10)
    asm.fadd_d(0, 0, 1)
    asm.add_imm(9, 9, 1)
    asm.b("_gmvp_set_w")

    asm.label("_gmvp_norm_w")
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(1, 1, 0)
    asm.movz(9, 0)
    asm.label("_gmvp_nw_loop")
    asm.cmp(9, 29)
    asm.b_cond("hs", "_gmvp_dual_chk")
    asm.ldr_reg_lsl3(10, 27, 9)
    asm.ldr_d_reg_lsl3(2, 21, 10)
    asm.fmul_d(2, 2, 1)
    asm.str_d_reg_lsl3(2, 21, 10)
    asm.add_imm(9, 9, 1)
    asm.b("_gmvp_nw_loop")

    asm.label("_gmvp_dual_chk")
    asm.mov(0, 20)
    asm.mov(1, 21)
    asm.mov(2, 25)
    asm.mov(3, 22)
    asm.mov(4, 23)
    asm.bl("_matvec_neon")
    asm.mov(0, 21)
    asm.mov(1, 25)
    asm.mov(2, 22)
    asm.bl("_dot_neon")  # d0 = lam = w^T g

    asm.ldr_d(1, 19, CTX_QPTOL)
    asm.fsub_d(1, 0, 1)  # g_add = lam - tol
    asm.movz(10, 0)  # found = 0
    asm.movz(11, 0)  # j_add = 0
    asm.movz(9, 0)
    asm.label("_gmvp_dual_scan")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_gmvp_dual_done")
    asm.ldrb_reg(12, 26, 9)
    asm.cbnz(12, "_gmvp_ds_next")
    asm.ldr_d_reg_lsl3(2, 25, 9)
    asm.fcmp_d(2, 1)
    asm.b_cond("ge", "_gmvp_ds_next")
    asm.fmov_d(1, 2)
    asm.mov(11, 9)
    asm.movz(10, 1)
    asm.label("_gmvp_ds_next")
    asm.add_imm(9, 9, 1)
    asm.b("_gmvp_dual_scan")

    asm.label("_gmvp_dual_done")
    asm.cbz(10, "_gmvp_final_gap")
    asm.movz(12, 1)
    asm.strb_reg(12, 26, 11)
    asm.add_imm(28, 28, 1)
    asm.b("_gmvp_as_loop")

    # Compute exact KKT gap = max(0, w^T g - min_k g_k) and verify w>=0, |sum(w)-1|<1e-10, gap<1e-10
    asm.label("_gmvp_final_gap")
    asm.mov(0, 20)
    asm.mov(1, 21)
    asm.mov(2, 25)
    asm.mov(3, 22)
    asm.mov(4, 23)
    asm.bl("_matvec_neon")
    asm.mov(0, 21)
    asm.mov(1, 25)
    asm.mov(2, 22)
    asm.bl("_dot_neon")  # d0 = wg

    asm.ldr_d(1, 25, 0)  # gmin = g[0]
    asm.movi_2d_zero(4)  # w_sum = 0.0
    asm.movz(9, 0)
    asm.label("_gmvp_gmin_loop")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_gmvp_gap_chk")
    asm.ldr_d_reg_lsl3(5, 21, 9)  # w[k]
    asm.fcmp_d_zero(5)
    asm.b_cond("ge", "_gmvp_wk_ok")
    emit_exit(asm, 12)
    asm.label("_gmvp_wk_ok")
    asm.fadd_d(4, 4, 5)
    asm.ldr_d_reg_lsl3(2, 25, 9)
    asm.fmin_d(1, 1, 2)  # NaN-propagating!
    asm.add_imm(9, 9, 1)
    asm.b("_gmvp_gmin_loop")

    asm.label("_gmvp_gap_chk")
    asm.ldr_d_lit(3, "c_kkt_guard")
    asm.ldr_d_lit(6, "c_one")
    asm.fsub_d(4, 4, 6)
    asm.fabs_d(4, 4)
    asm.fcmp_d(4, 3)
    asm.b_cond("mi", "_gmvp_wsum_ok")
    emit_exit(asm, 12)
    asm.label("_gmvp_wsum_ok")
    asm.fsub_d(0, 0, 1)  # gap = wg - gmin
    asm.movi_2d_zero(2)
    asm.fmax_d(0, 0, 2)  # NaN-propagating clamp >= 0
    asm.fcmp_d(0, 3)
    asm.b_cond("mi", "_gmvp_ret_ok")  # ordered < 1e-10 (false on NaN!)
    emit_exit(asm, 12)

    asm.label("_gmvp_ret_ok")
    asm.ldp_post(28, 29, SP, 16)
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_solve_lo_frontier_neon(asm: Arm64Asm) -> None:
    """_solve_lo_frontier_neon(x0=Sigma, x1=mu, x2=w_inout, d0=r_target) -> d0=kkt_gap.

    Exact Active-Set Cholesky QP for 2 equality constraints (1'w=1, mu'w=r_target, w>=0).
    Centers and scales the return constraint around r_target to prevent determinant
    cancellation for nearly equal expected returns, and independently certifies budget,
    target return (absolute & scaled), nonnegativity, and dual KKT gap < 1e-10 -> exit 13.
    """
    asm.label("_solve_lo_frontier_neon")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)
    asm.stp_pre(28, 29, SP, -16)
    asm.sub_imm(SP, SP, 48)  # [SP+0]=r_target, [SP+8]=lam1, [SP+16]=lam2_hat, [SP+24]=s_cur

    asm.str_d(0, SP, 0)  # save r_target
    asm.movi_2d_zero(1)
    asm.str_d(1, SP, 8)
    asm.str_d(1, SP, 16)
    asm.ldr_d_lit(2, "c_one")
    asm.str_d(2, SP, 24)

    asm.mov(20, 0)  # Sigma
    asm.mov(21, 1)  # mu
    asm.mov(22, 2)  # w
    asm.ldr(23, 19, CTX_N)  # N
    asm.ldr(24, 19, CTX_STRIDE)  # stride_N
    asm.lsl_imm(25, 24, 3)  # stride_bytes
    _ptr_from_ctx(asm, 26, SCR_QP_ACT)
    _ptr_from_ctx(asm, 27, SCR_QP_IDX)

    # Mark active = w[k] > 1e-14
    asm.ldr_d_lit(2, "c_act_tol_14")
    asm.movz(9, 0)
    asm.label("_fr_mark")
    asm.cmp(9, 23)
    asm.b_cond("hs", "_fr_mark_pad")
    asm.ldr_d_reg_lsl3(3, 22, 9)
    asm.fcmp_d(3, 2)
    asm.b_cond("gt", "_fr_m_yes")
    asm.movz(10, 0)
    asm.strb_reg(10, 26, 9)
    asm.str_d_reg_lsl3(1, 22, 9)
    asm.b("_fr_m_next")
    asm.label("_fr_m_yes")
    asm.movz(10, 1)
    asm.strb_reg(10, 26, 9)
    asm.label("_fr_m_next")
    asm.add_imm(9, 9, 1)
    asm.b("_fr_mark")
    asm.label("_fr_mark_pad")
    asm.cmp(9, 24)
    asm.b_cond("hs", "_fr_loop_init")
    asm.str_d_reg_lsl3(1, 22, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_fr_mark_pad")

    asm.label("_fr_loop_init")
    asm.movz(28, 0)  # it = 0

    asm.label("_fr_loop")
    asm.cmp_imm(28, 200)
    asm.b_cond("hs", "_fr_final_gap")

    asm.movz(29, 0)  # m = 0
    asm.movz(9, 0)
    asm.label("_fr_bidx")
    asm.cmp(9, 23)
    asm.b_cond("hs", "_fr_chk_m")
    asm.ldrb_reg(10, 26, 9)
    asm.cbz(10, "_fr_bi_next")
    asm.str_reg_lsl3(9, 27, 29)
    asm.add_imm(29, 29, 1)
    asm.label("_fr_bi_next")
    asm.add_imm(9, 9, 1)
    asm.b("_fr_bidx")

    asm.label("_fr_chk_m")
    asm.cmp_imm(29, 2)
    asm.b_cond("hs", "_fr_fill_sub")
    emit_exit(asm, 13)

    asm.label("_fr_fill_sub")
    # Compute active-set return dispersion s_a = max_{r} |mu[idx[r]] - r_target|
    asm.ldr_d(6, SP, 0)  # r_target
    asm.movi_2d_zero(7)  # s_a = 0.0
    asm.movz(9, 0)
    asm.label("_fr_sa_loop")
    asm.cmp(9, 29)
    asm.b_cond("hs", "_fr_sa_chk")
    asm.ldr_reg_lsl3(10, 27, 9)  # ir
    asm.ldr_d_reg_lsl3(1, 21, 10)  # mu[ir]
    asm.fsub_d(1, 1, 6)
    asm.fabs_d(1, 1)
    asm.fmax_d(7, 7, 1)
    asm.add_imm(9, 9, 1)
    asm.b("_fr_sa_loop")

    asm.label("_fr_sa_chk")
    asm.fcmp_d_zero(7)
    asm.b_cond("gt", "_fr_sa_ok")
    emit_exit(asm, 13)

    asm.label("_fr_sa_ok")
    asm.str_d(7, SP, 24)  # s_cur = s_a
    asm.ldr_d_lit(0, "c_one")
    asm.fdiv_d(4, 0, 7)  # inv_sa = 1.0 / s_a

    _ptr_from_ctx(asm, 14, SCR_SUBA)
    _ptr_from_ctx(asm, 15, SCR_QP_ONES)
    _ptr_from_ctx(asm, 8, SCR_QP_MUA)
    asm.movz(9, 0)  # r
    asm.label("_fr_fill_r")
    asm.cmp(9, 29)
    asm.b_cond("hs", "_fr_solve_sub")
    asm.str_d_reg_lsl3(0, 15, 9)
    asm.ldr_reg_lsl3(10, 27, 9)  # ir
    asm.ldr_d_reg_lsl3(1, 21, 10)  # mu[ir]
    asm.fsub_d(1, 1, 6)
    asm.fmul_d(1, 1, 4)  # (mu[ir] - r_target) / s_a
    asm.str_d_reg_lsl3(1, 8, 9)
    asm.mul(10, 10, 25)
    asm.add(10, 20, 10)  # Sigma[ir, :]
    asm.mul(11, 9, 29)
    asm.lsl_imm(11, 11, 3)
    asm.add(11, 14, 11)
    asm.movz(12, 0)  # c
    asm.label("_fr_fill_c")
    asm.cmp(12, 29)
    asm.b_cond("hs", "_fr_fill_r_next")
    asm.ldr_reg_lsl3(13, 27, 12)
    asm.ldr_d_reg_lsl3(2, 10, 13)
    asm.str_d_reg_lsl3(2, 11, 12)
    asm.add_imm(12, 12, 1)
    asm.b("_fr_fill_c")
    asm.label("_fr_fill_r_next")
    asm.add_imm(9, 9, 1)
    asm.b("_fr_fill_r")

    asm.label("_fr_solve_sub")
    _ptr_from_ctx(asm, 0, SCR_SUBA)
    _ptr_from_ctx(asm, 1, SCR_SUBL)
    asm.mov(2, 29)
    asm.mov(3, 29)
    asm.bl("_chol_factor_neon")

    _ptr_from_ctx(asm, 0, SCR_SUBL)
    asm.mov(1, 29)
    asm.mov(2, 29)
    _ptr_from_ctx(asm, 3, SCR_QP_ONES)
    _ptr_from_ctx(asm, 4, SCR_QP_U)
    asm.bl("_chol_solve_neon")

    _ptr_from_ctx(asm, 0, SCR_SUBL)
    asm.mov(1, 29)
    asm.mov(2, 29)
    _ptr_from_ctx(asm, 3, SCR_QP_MUA)
    _ptr_from_ctx(asm, 4, SCR_QP_V)
    asm.bl("_chol_solve_neon")

    # a = sum(u), b = sum(v), c = dot(mu_a, v)
    _ptr_from_ctx(asm, 14, SCR_QP_U)
    _ptr_from_ctx(asm, 15, SCR_QP_V)
    _ptr_from_ctx(asm, 8, SCR_QP_MUA)
    asm.movi_2d_zero(0)  # a
    asm.movi_2d_zero(1)  # b
    asm.movi_2d_zero(2)  # c
    asm.movz(9, 0)
    asm.label("_fr_abc")
    asm.cmp(9, 29)
    asm.b_cond("hs", "_fr_comp_lam")
    asm.ldr_d_reg_lsl3(3, 14, 9)  # u[r]
    asm.ldr_d_reg_lsl3(4, 15, 9)  # v[r]
    asm.ldr_d_reg_lsl3(5, 8, 9)  # mu_a[r]
    asm.fadd_d(0, 0, 3)
    asm.fadd_d(1, 1, 4)
    asm.fmadd_d(2, 5, 4, 2)
    asm.add_imm(9, 9, 1)
    asm.b("_fr_abc")

    asm.label("_fr_comp_lam")
    # Guard a > 1e-15, c > 0, D > 1e-30, and D > 1e-15 * a * c
    asm.ldr_d_lit(4, "c_eps_chol")
    asm.fcmp_d(0, 4)
    asm.b_cond("gt", "_fr_a_ok")
    emit_exit(asm, 13)
    asm.label("_fr_a_ok")
    asm.fcmp_d_zero(2)
    asm.b_cond("gt", "_fr_c_ok")
    emit_exit(asm, 13)
    asm.label("_fr_c_ok")
    asm.fmul_d(3, 0, 2)  # a * c
    asm.fmul_d(7, 3, 4)  # 1e-15 * a * c
    asm.fmsub_d(3, 1, 1, 3)  # D = a*c - b*b
    asm.ldr_d_lit(4, "c_eps_det")
    asm.fcmp_d(3, 4)
    asm.b_cond("gt", "_fr_det_abs_ok")
    emit_exit(asm, 13)
    asm.label("_fr_det_abs_ok")
    asm.fcmp_d(3, 7)
    asm.b_cond("gt", "_fr_det_ok")
    emit_exit(asm, 13)

    asm.label("_fr_det_ok")
    # Centered-scaled system: a*lam1 + b*lam2_hat = 1, b*lam1 + c*lam2_hat = 0
    # => lam1 = c / D, lam2_hat = -b / D
    asm.fdiv_d(5, 2, 3)  # lam1
    asm.fneg_d(6, 1)
    asm.fdiv_d(6, 6, 3)  # lam2_hat
    asm.str_d(5, SP, 8)
    asm.str_d(6, SP, 16)

    # w_star[r] = lam1 * u[r] + lam2 * v[r]
    _ptr_from_ctx(asm, 12, SCR_QP_WSTAR)
    asm.ldr_d_lit(7, "c_pos_huge")  # min_ws
    asm.movz(9, 0)
    asm.label("_fr_ws")
    asm.cmp(9, 29)
    asm.b_cond("hs", "_fr_chk_minws")
    asm.ldr_d_reg_lsl3(0, 14, 9)
    asm.ldr_d_reg_lsl3(1, 15, 9)
    asm.fmul_d(0, 0, 5)
    asm.fmadd_d(0, 1, 6, 0)
    asm.str_d_reg_lsl3(0, 12, 9)
    asm.fmin_d(7, 7, 0)
    asm.add_imm(9, 9, 1)
    asm.b("_fr_ws")

    asm.label("_fr_chk_minws")
    asm.ldr_d_lit(0, "c_neg_1e14")
    asm.fcmp_d(7, 0)
    asm.b_cond("ge", "_fr_primal_ok")

    # Drop blocking variable
    asm.ldr_d_lit(4, "c_pos_huge")  # best_theta
    asm.movz(10, 0)  # drop_r
    asm.movz(9, 0)
    asm.label("_fr_fdrop")
    asm.cmp(9, 29)
    asm.b_cond("hs", "_fr_adrop")
    asm.ldr_d_reg_lsl3(1, 12, 9)
    asm.fcmp_d_zero(1)
    asm.b_cond("ge", "_fr_fd_next")
    asm.ldr_reg_lsl3(11, 27, 9)
    asm.ldr_d_reg_lsl3(2, 22, 11)  # wc
    asm.fsub_d(3, 2, 1)
    asm.fdiv_d(3, 2, 3)
    asm.fcmp_d(3, 4)
    asm.b_cond("ge", "_fr_fd_next")
    asm.fmov_d(4, 3)
    asm.mov(10, 9)
    asm.label("_fr_fd_next")
    asm.add_imm(9, 9, 1)
    asm.b("_fr_fdrop")

    asm.label("_fr_adrop")
    # Guard 0.0 <= best_theta < 1.0 + 1e-12 (rejects NaN and out-of-range ratios)
    asm.fcmp_d_zero(4)
    asm.b_cond("ge", "_fr_th_ge0")
    emit_exit(asm, 13)
    asm.label("_fr_th_ge0")
    asm.ldr_d_lit(1, "c_one_p1e12")
    asm.fcmp_d(4, 1)
    asm.b_cond("mi", "_fr_th_ok")
    emit_exit(asm, 13)
    asm.label("_fr_th_ok")
    asm.movi_2d_zero(7)
    asm.movz(9, 0)
    asm.label("_fr_udrop")
    asm.cmp(9, 29)
    asm.b_cond("hs", "_fr_cdrop")
    asm.ldr_reg_lsl3(11, 27, 9)
    asm.ldr_d_reg_lsl3(1, 22, 11)
    asm.ldr_d_reg_lsl3(2, 12, 9)
    asm.fsub_d(2, 2, 1)
    asm.fmadd_d(1, 4, 2, 1)
    asm.fmax_d(1, 1, 7)
    asm.str_d_reg_lsl3(1, 22, 11)
    asm.add_imm(9, 9, 1)
    asm.b("_fr_udrop")
    asm.label("_fr_cdrop")
    asm.ldr_reg_lsl3(11, 27, 10)
    asm.movz(13, 0)
    asm.strb_reg(13, 26, 11)
    asm.str_d_reg_lsl3(7, 22, 11)
    asm.add_imm(28, 28, 1)
    asm.b("_fr_loop")

    asm.label("_fr_primal_ok")
    _zero_qwords(asm, 22, 24, 9, 10, "fr_w")
    _ptr_from_ctx(asm, 12, SCR_QP_WSTAR)
    asm.movi_2d_zero(7)
    asm.movz(9, 0)
    asm.label("_fr_setw")
    asm.cmp(9, 29)
    asm.b_cond("hs", "_fr_dual")
    asm.ldr_d_reg_lsl3(1, 12, 9)
    asm.fmax_d(1, 1, 7)
    asm.ldr_reg_lsl3(10, 27, 9)
    asm.str_d_reg_lsl3(1, 22, 10)
    asm.add_imm(9, 9, 1)
    asm.b("_fr_setw")

    asm.label("_fr_dual")
    asm.mov(0, 20)
    asm.mov(1, 22)
    _ptr_from_ctx(asm, 2, SCR_G)
    asm.mov(3, 23)
    asm.mov(4, 24)
    asm.bl("_matvec_neon")

    _ptr_from_ctx(asm, 14, SCR_G)
    asm.ldr_d(4, SP, 0)  # r_target
    asm.ldr_d(5, SP, 8)  # lam1
    asm.ldr_d(6, SP, 16)  # lam2_hat
    asm.ldr_d_lit(0, "c_one")
    asm.ldr_d(7, SP, 24)  # s_cur
    asm.fdiv_d(7, 0, 7)  # inv_scur
    asm.ldr_d(1, 19, CTX_QPTOL)
    asm.fneg_d(1, 1)  # s_add = -tol
    asm.movz(10, 0)  # found = 0
    asm.movz(11, 0)  # j_add = 0
    asm.movz(9, 0)
    asm.label("_fr_dscan")
    asm.cmp(9, 23)
    asm.b_cond("hs", "_fr_ddone")
    asm.ldrb_reg(12, 26, 9)
    asm.cbnz(12, "_fr_ds_next")
    asm.ldr_d_reg_lsl3(2, 14, 9)  # g[k]
    asm.fsub_d(2, 2, 5)  # g[k] - lam1
    asm.ldr_d_reg_lsl3(3, 21, 9)  # mu[k]
    asm.fsub_d(3, 3, 4)  # mu[k] - r_target
    asm.fmul_d(3, 3, 7)  # (mu[k] - r_target) / s_cur
    asm.fmsub_d(2, 6, 3, 2)  # sk = g[k] - lam1 - lam2_hat * ((mu[k] - r_target) / s_cur)
    asm.fcmp_d(2, 1)
    asm.b_cond("ge", "_fr_ds_next")
    asm.fmov_d(1, 2)
    asm.mov(11, 9)
    asm.movz(10, 1)
    asm.label("_fr_ds_next")
    asm.add_imm(9, 9, 1)
    asm.b("_fr_dscan")

    asm.label("_fr_ddone")
    asm.cbz(10, "_fr_final_gap")
    asm.movz(12, 1)
    asm.strb_reg(12, 26, 11)
    asm.add_imm(28, 28, 1)
    asm.b("_fr_loop")

    # Independently certify nonnegativity, budget, target return (abs & scaled), and KKT gap < 1e-10
    asm.label("_fr_final_gap")
    asm.mov(0, 20)
    asm.mov(1, 22)
    _ptr_from_ctx(asm, 2, SCR_G)
    asm.mov(3, 23)
    asm.mov(4, 24)
    asm.bl("_matvec_neon")

    _ptr_from_ctx(asm, 14, SCR_G)
    asm.ldr_d(4, SP, 0)  # r_target
    asm.ldr_d(5, SP, 8)  # lam1
    asm.ldr_d(6, SP, 16)  # lam2_hat
    asm.ldr_d_lit(0, "c_one")
    asm.ldr_d(7, SP, 24)  # s_cur
    asm.fdiv_d(7, 0, 7)  # inv_scur
    asm.movi_2d_zero(0)  # gap = 0.0
    asm.movi_2d_zero(16)  # w_sum = 0.0
    asm.movi_2d_zero(17)  # ret_diff = 0.0
    asm.movi_2d_zero(18)  # s_global = 0.0
    asm.movz(9, 0)
    asm.label("_fr_gap_loop")
    asm.cmp(9, 23)
    asm.b_cond("hs", "_fr_gap_chk")
    asm.ldr_d_reg_lsl3(1, 22, 9)  # w[k]
    asm.fcmp_d_zero(1)
    asm.b_cond("ge", "_fr_wk_ok")
    emit_exit(asm, 13)
    asm.label("_fr_wk_ok")
    asm.fadd_d(16, 16, 1)  # w_sum += w[k]
    asm.ldr_d_reg_lsl3(3, 21, 9)  # mu[k]
    asm.fsub_d(3, 3, 4)  # md = mu[k] - r_target
    asm.fmadd_d(17, 3, 1, 17)  # ret_diff += md * w[k]
    asm.fabs_d(19, 3)
    asm.fmax_d(18, 18, 19)  # s_global = max(s_global, |md|)
    asm.fmul_d(3, 3, 7)  # md / s_cur
    asm.ldr_d_reg_lsl3(2, 14, 9)  # g[k]
    asm.fsub_d(2, 2, 5)
    asm.fmsub_d(2, 6, 3, 2)  # sk
    asm.ldrb_reg(12, 26, 9)
    asm.cbz(12, "_fr_gap_inact")
    asm.fabs_d(2, 2)
    asm.fmax_d(0, 0, 2)
    asm.b("_fr_gap_next")
    asm.label("_fr_gap_inact")
    asm.fneg_d(2, 2)
    asm.fmax_d(0, 0, 2)
    asm.label("_fr_gap_next")
    asm.add_imm(9, 9, 1)
    asm.b("_fr_gap_loop")

    asm.label("_fr_gap_chk")
    asm.ldr_d_lit(3, "c_kkt_guard")
    asm.fcmp_d(0, 3)
    asm.b_cond("mi", "_fr_chk_wsum")
    emit_exit(asm, 13)
    asm.label("_fr_chk_wsum")
    asm.ldr_d_lit(1, "c_one")
    asm.fsub_d(16, 16, 1)
    asm.fabs_d(16, 16)
    asm.fcmp_d(16, 3)
    asm.b_cond("mi", "_fr_chk_ret1")
    emit_exit(asm, 13)
    asm.label("_fr_chk_ret1")
    asm.fabs_d(17, 17)
    asm.fcmp_d(17, 3)
    asm.b_cond("mi", "_fr_chk_ret2")
    emit_exit(asm, 13)
    asm.label("_fr_chk_ret2")
    asm.fcmp_d_zero(18)
    asm.b_cond("gt", "_fr_chk_ret3")
    emit_exit(asm, 13)
    asm.label("_fr_chk_ret3")
    asm.fmul_d(19, 3, 18)
    asm.fcmp_d(17, 19)
    asm.b_cond("mi", "_fr_ret_ok")
    emit_exit(asm, 13)

    asm.label("_fr_ret_ok")
    asm.add_imm(SP, SP, 48)
    asm.ldp_post(28, 29, SP, 16)
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_copy_helpers(asm: Arm64Asm) -> None:
    """_copy_vec(x0=src, x1=dst, x2=n) and _copy_mat_unpad(x0=src, x1=dst, x2=N, x3=stride_N)."""
    asm.label("_copy_vec")
    asm.movz(9, 0)
    asm.label("_cv_l")
    asm.cmp(9, 2)
    asm.b_cond("hs", "_cv_d")
    asm.ldr_d_reg_lsl3(0, 0, 9)
    asm.str_d_reg_lsl3(0, 1, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_cv_l")
    asm.label("_cv_d")
    asm.ret()

    asm.label("_copy_mat_unpad")
    asm.lsl_imm(9, 3, 3)  # src row stride bytes
    asm.lsl_imm(10, 2, 3)  # dst row stride bytes
    asm.movz(11, 0)  # i
    asm.label("_cm_i")
    asm.cmp(11, 2)
    asm.b_cond("hs", "_cm_d")
    asm.movz(12, 0)  # j
    asm.label("_cm_j")
    asm.cmp(12, 2)
    asm.b_cond("hs", "_cm_ni")
    asm.ldr_d_reg_lsl3(0, 0, 12)
    asm.str_d_reg_lsl3(0, 1, 12)
    asm.add_imm(12, 12, 1)
    asm.b("_cm_j")
    asm.label("_cm_ni")
    asm.add(0, 0, 9)
    asm.add(1, 1, 10)
    asm.add_imm(11, 11, 1)
    asm.b("_cm_i")
    asm.label("_cm_d")
    asm.ret()


def emit_check_finite_helper(asm: Arm64Asm) -> None:
    """_check_finite_buf(x0=ptr, x1=count) -> exits 3 if any FP64 is NaN or Inf."""
    asm.label("_check_finite_buf")
    asm.movz(2, 0x7FF0, shift=48)  # exponent mask
    asm.label("_cf_buf_loop")
    asm.cbz(1, "_cf_buf_ok")
    asm.ldr(3, 0, 0)
    asm.and_reg(4, 3, 2)
    asm.cmp(4, 2)
    asm.b_cond("ne", "_cf_buf_next")
    emit_exit(asm, 3)
    asm.label("_cf_buf_next")
    asm.add_imm(0, 0, 8)
    asm.sub_imm(1, 1, 1)
    asm.b("_cf_buf_loop")
    asm.label("_cf_buf_ok")
    asm.ret()


def build_portfolio_binary(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()

    # Constants in rodata
    asm.add_f64_const("c_one", 1.0)
    asm.add_f64_const("c_one_p1e12", 1.0 + 1e-12)
    asm.add_f64_const("c_half", 0.5)
    asm.add_f64_const("c_two", 2.0)
    asm.add_f64_const("c_252", 252.0)
    asm.add_f64_const("c_1000", 1000.0)
    asm.add_f64_const("c_092", 0.92)
    asm.add_f64_const("c_eps_chol", 1e-15)
    asm.add_f64_const("c_eps_det", 1e-30)
    asm.add_f64_const("c_smo_tol", 1e-10)
    asm.add_f64_const("c_kkt_guard", 1e-10)
    asm.add_f64_const("c_act_tol_12", 1e-12)
    asm.add_f64_const("c_act_tol_14", 1e-14)
    asm.add_f64_const("c_neg_1e15", -1e-15)
    asm.add_f64_const("c_neg_1e14", -1e-14)
    asm.add_f64_const("c_pos_huge", 1e300)
    asm.add_f64_const("c_neg_huge", -1e300)

    # ==================== ENTRY POINT (_main) ====================
    # macOS LC_MAIN passes: x0 = argc, x1 = argv
    asm.label("_main")
    asm.cmp_imm(0, 3)
    asm.b_cond("eq", "_args_ok")
    emit_exit(asm, 1)

    asm.label("_args_ok")
    asm.ldr(20, 1, 8)  # x20 = argv[1] (input.bin)
    asm.ldr(21, 1, 16)  # x21 = argv[2] (output.bin)

    # Open, lseek, validate >= 128 bytes, mmap RO
    asm.mov(0, 20)
    asm.movz(1, 128)
    asm.bl("_open_mmap_ro")
    asm.mov(22, 0)  # x22 = in_ptr
    asm.mov(23, 1)  # x23 = file_size

    # Validate header magic & bounds strictly
    asm.ldr(9, 22, 0)
    asm.mov_imm64(10, IN_MAGIC)
    asm.cmp(9, 10)
    asm.b_cond("eq", "_magic_ok")
    emit_exit(asm, 3)

    asm.label("_magic_ok")
    asm.ldr(0, 22, 8)  # T
    asm.ldr(1, 22, 16)  # N
    asm.ldr(2, 22, 24)  # T_win
    asm.ldr(3, 22, 32)  # step
    asm.ldr(4, 22, 40)  # n_fr
    asm.ldr(5, 22, 48)  # K
    asm.ldr(6, 22, 56)  # flags
    asm.ldr(7, 22, 96)  # qp_max_iter
    asm.ldr(8, 22, 104)  # stride_N

    # Bounds checks
    asm.cmp_imm(0, 4)
    asm.b_cond("lo", "_bad_hdr")
    asm.mov_imm64(9, 100000)
    asm.cmp(0, 9)
    asm.b_cond("hi", "_bad_hdr")
    asm.cmp_imm(1, 2)
    asm.b_cond("lo", "_bad_hdr")
    asm.cmp_imm(1, 128)
    asm.b_cond("hi", "_bad_hdr")
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", "_bad_hdr")
    asm.cmp(2, 0)
    asm.b_cond("hs", "_bad_hdr")  # T_win < T
    asm.sub(9, 0, 2)  # T - T_win
    asm.cmp_imm(3, 1)
    asm.b_cond("lo", "_bad_hdr")
    asm.cmp(3, 9)
    asm.b_cond("hi", "_bad_hdr")  # step <= T - T_win
    asm.cmp_imm(4, 2)
    asm.b_cond("lo", "_bad_hdr")
    asm.cmp_imm(4, 64)
    asm.b_cond("hi", "_bad_hdr")
    asm.cmp_imm(5, 1)
    asm.b_cond("lo", "_bad_hdr")
    asm.cmp_imm(5, 16)
    asm.b_cond("hi", "_bad_hdr")
    asm.cbnz(6, "_bad_hdr")
    asm.cmp_imm(7, 1)
    asm.b_cond("lo", "_bad_hdr")
    asm.mov_imm64(9, 1000000)
    asm.cmp(7, 9)
    asm.b_cond("hi", "_bad_hdr")
    asm.cmp(8, 1)
    asm.b_cond("lo", "_bad_hdr")  # stride_N >= N
    asm.cmp_imm(8, 128)
    asm.b_cond("hi", "_bad_hdr")
    asm.tbnz(8, 0, "_bad_hdr")  # stride_N must be even

    # Overflow-safe payload size verification:
    # expected = 128 + (T*stride_N + stride_N + K*stride_N + 2*K) * 8
    asm.umulh(9, 0, 8)
    asm.cbnz(9, "_bad_hdr")
    asm.mul(10, 0, 8)  # elems_R = T * stride_N
    asm.umulh(9, 5, 8)
    asm.cbnz(9, "_bad_hdr")
    asm.mul(11, 5, 8)  # K * stride_N
    asm.adds(11, 11, 8)  # + stride_N
    asm.b_cond("cs", "_bad_hdr")
    asm.lsl_imm(12, 5, 1)  # 2 * K
    asm.adds(11, 11, 12)  # elems_bl
    asm.b_cond("cs", "_bad_hdr")
    asm.adds(12, 10, 11)  # total_elems
    asm.b_cond("cs", "_bad_hdr")
    asm.lsr_imm(9, 12, 61)
    asm.cbnz(9, "_bad_hdr")
    asm.lsl_imm(13, 12, 3)  # total_bytes_payload
    asm.movz(14, 128)
    asm.adds(13, 13, 14)
    asm.b_cond("cs", "_bad_hdr")
    asm.cmp(23, 13)
    asm.b_cond("eq", "_size_ok")

    asm.label("_bad_hdr")
    emit_exit(asm, 3)

    asm.label("_size_ok")
    # Save total_elems (x12) and elems_R (x10) in callee-saved regs temporarily
    asm.mov(24, 10)  # elems_R
    asm.mov(25, 12)  # total_elems

    # Validate finite header floats (4 doubles at in_ptr + 64)
    asm.add_imm(0, 22, 64)
    asm.movz(1, 4)
    asm.bl("_check_finite_buf")
    # tau > 0, delta_risk > 0, qp_tol > 0
    asm.ldr_d(0, 22, 72)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_tau_ok")
    emit_exit(asm, 3)
    asm.label("_tau_ok")
    asm.ldr_d(0, 22, 80)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_drisk_ok")
    emit_exit(asm, 3)
    asm.label("_drisk_ok")
    asm.ldr_d(0, 22, 88)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_qptol_ok")
    emit_exit(asm, 3)
    asm.label("_qptol_ok")

    # Validate ALL payload FP64 values are finite
    asm.add_imm(0, 22, 128)
    asm.mov(1, 25)
    asm.bl("_check_finite_buf")

    # Validate omega_diag[0..K-1] > 0
    asm.ldr(1, 22, 48)  # K
    asm.ldr(2, 22, 104)  # stride_N
    # omega_off = 128 + (elems_R + stride_N + K*stride_N + K) * 8
    asm.mul(9, 1, 2)
    asm.add(9, 9, 2)
    asm.add(9, 9, 1)
    asm.add(9, 9, 24)
    asm.lsl_imm(9, 9, 3)
    asm.add_imm(9, 9, 128)
    asm.add(9, 22, 9)  # omega_ptr
    asm.movz(10, 0)
    asm.label("_chk_om_loop")
    asm.cmp(10, 1)
    asm.b_cond("hs", "_alloc_ws")
    asm.ldr_d_reg_lsl3(0, 9, 10)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_chk_om_next")
    emit_exit(asm, 3)
    asm.label("_chk_om_next")
    asm.add_imm(10, 10, 1)
    asm.b("_chk_om_loop")

    # Compute out_bytes and allocate single anonymous mmap OUTSIDE timer
    asm.label("_alloc_ws")
    asm.ldr(0, 22, 8)  # T
    asm.ldr(1, 22, 16)  # N
    asm.ldr(2, 22, 24)  # T_win
    asm.ldr(3, 22, 32)  # step
    asm.ldr(4, 22, 40)  # n_fr
    asm.sub(9, 0, 2)
    asm.udiv(10, 9, 3)  # n_windows
    asm.mul(11, 10, 3)  # n_oos
    asm.cmp_imm(11, 2)
    asm.b_cond("hs", "_noos_ok")
    emit_exit(asm, 3)
    asm.label("_noos_ok")

    # out_doubles = 9*N + 3*N*N + 4*n_fr + n_fr*N + 2*n_windows + 4*n_oos + 16
    asm.movz(12, 9)
    asm.mul(12, 12, 1)  # 9*N
    asm.mul(13, 1, 1)  # N*N
    asm.movz(14, 3)
    asm.madd(12, 13, 14, 12)  # + 3*N*N
    asm.lsl_imm(13, 4, 2)  # 4*n_fr
    asm.add(12, 12, 13)
    asm.madd(12, 4, 1, 12)  # + n_fr*N
    asm.lsl_imm(13, 10, 1)  # 2*n_windows
    asm.add(12, 12, 13)
    asm.lsl_imm(13, 11, 2)  # 4*n_oos
    asm.add(12, 12, 13)
    asm.add_imm(12, 12, 16)
    asm.lsl_imm(12, 12, 3)
    asm.add_imm(26, 12, 128)  # x26 = out_bytes

    asm.mov_imm64(1, OUT_BASE_OFF)
    asm.add(1, 1, 26)  # total workspace bytes
    emit_mmap_anon(asm, 1, 19, err_code=6)  # X19 = workspace base!

    # Populate CTX in X19
    asm.str(22, 19, CTX_IN_PTR)
    asm.str(23, 19, CTX_IN_SIZE)
    asm.str(21, 19, CTX_OUT_PATH)
    asm.str(26, 19, CTX_OUT_BYTES)

    asm.ldr(0, 22, 8)
    asm.str(0, 19, CTX_T)
    asm.ldr(1, 22, 16)
    asm.str(1, 19, CTX_N)
    asm.ldr(2, 22, 24)
    asm.str(2, 19, CTX_TWIN)
    asm.ldr(3, 22, 32)
    asm.str(3, 19, CTX_STEP)
    asm.ldr(4, 22, 40)
    asm.str(4, 19, CTX_NFR)
    asm.ldr(5, 22, 48)
    asm.str(5, 19, CTX_K)
    asm.ldr(6, 22, 104)
    asm.str(6, 19, CTX_STRIDE)
    asm.ldr(7, 22, 96)
    asm.str(7, 19, CTX_QP_MAXITER)

    asm.sub(9, 0, 2)
    asm.udiv(10, 9, 3)  # n_windows
    asm.mul(11, 10, 3)  # n_oos
    asm.str(10, 19, CTX_NWIN)
    asm.str(11, 19, CTX_NOOS)

    asm.ldr_d(0, 22, 64)
    asm.str_d(0, 19, CTX_RF)
    asm.ldr_d(0, 22, 72)
    asm.str_d(0, 19, CTX_TAU)
    asm.ldr_d(0, 22, 80)
    asm.str_d(0, 19, CTX_DRISK)
    asm.ldr_d(0, 22, 88)
    asm.str_d(0, 19, CTX_QPTOL)

    # Input section pointers
    asm.add_imm(9, 22, 128)  # R_ptr
    asm.str(9, 19, CTX_R_PTR)
    asm.lsl_imm(12, 24, 3)  # elems_R * 8
    asm.add(9, 9, 12)  # w_mkt_ptr
    asm.str(9, 19, CTX_WMKT_PTR)
    asm.lsl_imm(12, 6, 3)  # stride_N * 8
    asm.add(9, 9, 12)  # P_ptr
    asm.str(9, 19, CTX_P_PTR)
    asm.mul(13, 5, 12)  # K * stride_N * 8
    asm.add(9, 9, 13)  # Q_ptr
    asm.str(9, 19, CTX_Q_PTR)
    asm.lsl_imm(13, 5, 3)  # K * 8
    asm.add(9, 9, 13)  # omega_ptr
    asm.str(9, 19, CTX_OMEGA_PTR)

    # Output section pointers (starting at X19 + OUT_BASE_OFF + 128)
    _ptr_from_ctx(asm, 9, OUT_BASE_OFF)
    asm.str(9, 19, CTX_OUT_PTR)
    asm.add_imm(9, 9, 128)  # cursor p
    asm.lsl_imm(12, 1, 3)  # N * 8
    asm.mul(13, 1, 12)  # N * N * 8
    asm.lsl_imm(14, 4, 3)  # n_fr * 8
    asm.mul(15, 4, 12)  # n_fr * N * 8
    asm.lsl_imm(16, 10, 3)  # n_win * 8
    asm.lsl_imm(17, 11, 3)  # n_oos * 8

    for ctx_slot, inc_reg in [
        (CTX_O_MU, 12),
        (CTX_O_S, 13),
        (CTX_O_SLW, 13),
        (CTX_O_WGMVP_S, 12),
        (CTX_O_WTAN_S, 12),
        (CTX_O_WGMVP_LW, 12),
        (CTX_O_WTAN_LW, 12),
        (CTX_O_WLO_GMVP, 12),
        (CTX_O_PI_BL, 12),
        (CTX_O_MU_BL, 12),
        (CTX_O_S_BL, 13),
        (CTX_O_W_BL, 12),
        (CTX_O_FR_RET, 14),
        (CTX_O_FR_VS, 14),
        (CTX_O_FR_VLW, 14),
        (CTX_O_FR_VLO, 14),
        (CTX_O_FR_WLO, 15),
        (CTX_O_ROLL_D, 16),
        (CTX_O_ROLL_G, 16),
    ]:
        asm.str(9, 19, ctx_slot)
        asm.add(9, 9, inc_reg)
    asm.str(9, 19, CTX_O_OOS_R)
    asm.lsl_imm(17, 17, 2)  # 4 * n_oos * 8
    asm.add(9, 9, 17)
    asm.str(9, 19, CTX_O_OOS_SUM)

    # ==================== START COMPUTE-ONLY TIMER ====================
    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, 19, CTX_T0)

    # Init ones_N and w_ew (1/N, padded tail 0)
    asm.ldr(20, 19, CTX_N)
    asm.ldr(21, 19, CTX_STRIDE)
    _ptr_from_ctx(asm, 22, SCR_ONES)
    _ptr_from_ctx(asm, 23, SCR_WEW)
    asm.ldr_d_lit(0, "c_one")
    asm.ucvtf_d_x(1, 20)
    asm.fdiv_d(1, 0, 1)  # 1/N
    asm.movi_2d_zero(2)
    asm.movz(9, 0)
    asm.label("_init_ones")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_init_ones_pad")
    asm.str_d_reg_lsl3(0, 22, 9)
    asm.str_d_reg_lsl3(1, 23, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_init_ones")
    asm.label("_init_ones_pad")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_part_a")
    asm.str_d_reg_lsl3(2, 22, 9)
    asm.str_d_reg_lsl3(2, 23, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_init_ones_pad")

    # ==================== PART A: FULL-SAMPLE ANALYTICS ====================
    asm.label("_part_a")
    asm.ldr(0, 19, CTX_R_PTR)
    asm.ldr(1, 19, CTX_T)
    asm.bl("_cov_and_lw_neon")
    asm.str_d(0, 19, CTX_DELTA_FULL)
    asm.str_d(1, 19, CTX_MULW_FULL)

    # Copy mu_full, S_full, Sigma_LW_full to output
    _ptr_from_ctx(asm, 0, SCR_MU)
    asm.ldr(1, 19, CTX_O_MU)
    asm.ldr(2, 19, CTX_N)
    asm.bl("_copy_vec")

    _ptr_from_ctx(asm, 0, SCR_S_PAD)
    asm.ldr(1, 19, CTX_O_S)
    asm.ldr(2, 19, CTX_N)
    asm.ldr(3, 19, CTX_STRIDE)
    asm.bl("_copy_mat_unpad")

    _ptr_from_ctx(asm, 0, SCR_SLW_PAD)
    asm.ldr(1, 19, CTX_O_SLW)
    asm.ldr(2, 19, CTX_N)
    asm.ldr(3, 19, CTX_STRIDE)
    asm.bl("_copy_mat_unpad")

    # rhs_N[i] = mu_full[i] - rf_daily, plus centered & scaled mu_cs for unconstrained frontier
    _ptr_from_ctx(asm, 10, SCR_MU)
    _ptr_from_ctx(asm, 11, SCR_RHS)
    asm.ldr_d(0, 19, CTX_RF)
    asm.movi_2d_zero(2)  # sum_mu
    asm.movz(9, 0)
    asm.label("_mk_rhs")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_mk_mucs")
    asm.ldr_d_reg_lsl3(1, 10, 9)
    asm.fadd_d(2, 2, 1)
    asm.fsub_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 11, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_mk_rhs")

    asm.label("_mk_mucs")
    asm.ucvtf_d_x(3, 20)
    asm.fdiv_d(2, 2, 3)  # mu_bar
    asm.str_d(2, 19, CTX_MUBAR)
    asm.movi_2d_zero(3)  # mu_scale = 0.0
    asm.movz(9, 0)
    asm.label("_mk_muscale")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_mk_muscale_chk")
    asm.ldr_d_reg_lsl3(1, 10, 9)
    asm.fsub_d(1, 1, 2)
    asm.fabs_d(1, 1)
    asm.fmax_d(3, 3, 1)
    asm.add_imm(9, 9, 1)
    asm.b("_mk_muscale")
    asm.label("_mk_muscale_chk")
    asm.ldr_d_lit(4, "c_eps_chol")
    asm.fcmp_d(3, 4)
    asm.b_cond("gt", "_mk_muscale_ok")
    emit_exit(asm, 11)
    asm.label("_mk_muscale_ok")
    asm.str_d(3, 19, CTX_MUSCALE)
    asm.ldr_d_lit(4, "c_one")
    asm.fdiv_d(4, 4, 3)  # inv_mu_scale
    _ptr_from_ctx(asm, 12, SCR_MU_CS)
    asm.movz(9, 0)
    asm.label("_mk_mucs_fill")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_unc_sample")
    asm.ldr_d_reg_lsl3(1, 10, 9)
    asm.fsub_d(1, 1, 2)
    asm.fmul_d(1, 1, 4)
    asm.str_d_reg_lsl3(1, 12, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_mk_mucs_fill")

    # Helper macro for unconstrained GMVP + Tangency + Markowitz (a,b,c,D)
    for tag, mat_off, w_gmvp_slot, w_tan_slot, a_slot, b_slot, c_slot, d_slot in [
        ("S", SCR_S_PAD, CTX_O_WGMVP_S, CTX_O_WTAN_S, CTX_AS, CTX_BS, CTX_CS, CTX_DS),
        ("LW", SCR_SLW_PAD, CTX_O_WGMVP_LW, CTX_O_WTAN_LW, CTX_AL, CTX_BL, CTX_CL, CTX_DL),
    ]:
        asm.label(f"_unc_{tag.lower()}")
        if tag == "S":
            asm.label("_unc_sample")
        _ptr_from_ctx(asm, 0, mat_off)
        _ptr_from_ctx(asm, 1, SCR_L_PAD)
        asm.mov(2, 20)
        asm.mov(3, 21)
        asm.bl("_chol_factor_neon")

        _ptr_from_ctx(asm, 0, SCR_L_PAD)
        asm.mov(1, 20)
        asm.mov(2, 21)
        _ptr_from_ctx(asm, 3, SCR_ONES)
        _ptr_from_ctx(asm, 4, SCR_U)
        asm.bl("_chol_solve_neon")

        _ptr_from_ctx(asm, 0, SCR_L_PAD)
        asm.mov(1, 20)
        asm.mov(2, 21)
        _ptr_from_ctx(asm, 3, SCR_RHS)
        _ptr_from_ctx(asm, 4, SCR_V)
        asm.bl("_chol_solve_neon")

        _ptr_from_ctx(asm, 0, SCR_L_PAD)
        asm.mov(1, 20)
        asm.mov(2, 21)
        _ptr_from_ctx(asm, 3, SCR_MU_CS)
        _ptr_from_ctx(asm, 4, SCR_VRAW)
        asm.bl("_chol_solve_neon")

        _ptr_from_ctx(asm, 10, SCR_U)
        _ptr_from_ctx(asm, 11, SCR_V)
        _ptr_from_ctx(asm, 12, SCR_VRAW)
        asm.movi_2d_zero(0)  # sum_u = a
        asm.movi_2d_zero(1)  # sum_v
        asm.movi_2d_zero(2)  # b = sum(v_raw)
        asm.movz(9, 0)
        asm.label(f"_unc_sum_{tag}")
        asm.cmp(9, 20)
        asm.b_cond("hs", f"_unc_c_{tag}")
        asm.ldr_d_reg_lsl3(3, 10, 9)
        asm.ldr_d_reg_lsl3(4, 11, 9)
        asm.ldr_d_reg_lsl3(5, 12, 9)
        asm.fadd_d(0, 0, 3)
        asm.fadd_d(1, 1, 4)
        asm.fadd_d(2, 2, 5)
        asm.add_imm(9, 9, 1)
        asm.b(f"_unc_sum_{tag}")

        asm.label(f"_unc_c_{tag}")
        asm.str_d(0, 19, a_slot)
        asm.str_d(2, 19, b_slot)
        # Save sum_v on stack across _dot_neon
        asm.stp_pre(0, 1, SP, -16)  # dummy space
        asm.str_d(1, SP, 0)
        _ptr_from_ctx(asm, 0, SCR_MU_CS)
        _ptr_from_ctx(asm, 1, SCR_VRAW)
        asm.mov(2, 20)
        asm.bl("_dot_neon")  # d0 = c
        asm.str_d(0, 19, c_slot)
        asm.ldr_d(1, SP, 0)  # sum_v
        asm.ldp_post(9, 10, SP, 16)

        asm.ldr_d(0, 19, a_slot)  # sum_u = a
        asm.ldr_d(2, 19, b_slot)  # b
        asm.ldr_d(3, 19, c_slot)  # c
        asm.ldr_d_lit(4, "c_eps_chol")
        asm.fcmp_d(0, 4)
        asm.b_cond("gt", f"_unc_uok_{tag}")
        emit_exit(asm, 11)
        asm.label(f"_unc_uok_{tag}")
        asm.fabs_d(5, 1)
        asm.fcmp_d(5, 4)
        asm.b_cond("gt", f"_unc_vok_{tag}")
        emit_exit(asm, 11)
        asm.label(f"_unc_vok_{tag}")
        asm.fcmp_d_zero(3)
        asm.b_cond("gt", f"_unc_cok_{tag}")
        emit_exit(asm, 11)
        asm.label(f"_unc_cok_{tag}")

        asm.fmul_d(5, 0, 3)  # a*c
        asm.fmul_d(7, 5, 4)  # 1e-15*a*c
        asm.fmsub_d(5, 2, 2, 5)  # D = a*c - b^2
        asm.ldr_d_lit(6, "c_eps_det")
        asm.fcmp_d(5, 6)
        asm.b_cond("gt", f"_unc_dabsok_{tag}")
        emit_exit(asm, 11)
        asm.label(f"_unc_dabsok_{tag}")
        asm.fcmp_d(5, 7)
        asm.b_cond("gt", f"_unc_dok_{tag}")
        emit_exit(asm, 11)
        asm.label(f"_unc_dok_{tag}")
        asm.str_d(5, 19, d_slot)

        # Normalize w_gmvp and w_tan
        asm.ldr_d_lit(6, "c_one")
        asm.fdiv_d(0, 6, 0)  # 1/sum_u
        asm.fdiv_d(1, 6, 1)  # 1/sum_v
        _ptr_from_ctx(asm, 10, SCR_U)
        _ptr_from_ctx(asm, 11, SCR_V)
        asm.ldr(12, 19, w_gmvp_slot)
        asm.ldr(13, 19, w_tan_slot)
        asm.movz(9, 0)
        asm.label(f"_unc_nw_{tag}")
        asm.cmp(9, 20)
        asm.b_cond("hs", f"_unc_done_{tag}")
        asm.ldr_d_reg_lsl3(2, 10, 9)
        asm.ldr_d_reg_lsl3(3, 11, 9)
        asm.fmul_d(2, 2, 0)
        asm.fmul_d(3, 3, 1)
        asm.str_d_reg_lsl3(2, 12, 9)
        asm.str_d_reg_lsl3(3, 13, 9)
        asm.add_imm(9, 9, 1)
        asm.b(f"_unc_nw_{tag}")
        asm.label(f"_unc_done_{tag}")

    # ==================== BLACK-LITTERMAN (1992) POSTERIOR ====================
    # pi_bl = delta_risk * Sigma_LW @ w_mkt
    _ptr_from_ctx(asm, 0, SCR_SLW_PAD)
    asm.ldr(1, 19, CTX_WMKT_PTR)
    asm.ldr(2, 19, CTX_O_PI_BL)
    asm.mov(3, 20)
    asm.mov(4, 21)
    asm.bl("_matvec_neon")
    asm.ldr(10, 19, CTX_O_PI_BL)
    asm.ldr_d(0, 19, CTX_DRISK)
    asm.movz(9, 0)
    asm.label("_bl_scale_pi")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_bl_comp_A")
    asm.ldr_d_reg_lsl3(1, 10, 9)
    asm.fmul_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 10, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_bl_scale_pi")

    # A_bl[i*K + k] = tau * dot(Sigma_LW[i,:], P[k,:])
    asm.label("_bl_comp_A")
    asm.ldr(22, 19, CTX_K)  # K
    asm.lsl_imm(23, 21, 3)  # stride_bytes
    _ptr_from_ctx(asm, 24, SCR_SLW_PAD)
    asm.ldr(25, 19, CTX_P_PTR)
    _ptr_from_ctx(asm, 26, SCR_BL_A)
    asm.movz(27, 0)  # i
    asm.label("_bl_A_i")
    asm.cmp(27, 20)
    asm.b_cond("hs", "_bl_comp_B")
    asm.movz(28, 0)  # k
    asm.label("_bl_A_k")
    asm.cmp(28, 22)
    asm.b_cond("hs", "_bl_A_nexti")
    asm.mul(9, 27, 23)
    asm.add(0, 24, 9)
    asm.mul(10, 28, 23)
    asm.add(1, 25, 10)
    asm.mov(2, 20)
    asm.bl("_dot_neon")
    asm.ldr_d(1, 19, CTX_TAU)
    asm.fmul_d(0, 0, 1)
    asm.mul(9, 27, 22)
    asm.add(9, 9, 28)
    asm.str_d_reg_lsl3(0, 26, 9)
    asm.add_imm(28, 28, 1)
    asm.b("_bl_A_k")
    asm.label("_bl_A_nexti")
    asm.add_imm(27, 27, 1)
    asm.b("_bl_A_i")

    # Ppi[r] = Q[r] - dot(P[r,:], pi_bl), B[r*K + c] = sum_j P[r,j]*A[j*K + c] + (r==c)*omega[r]
    asm.label("_bl_comp_B")
    _ptr_from_ctx(asm, 24, SCR_BL_B)
    asm.movz(27, 0)  # r
    asm.label("_bl_B_r")
    asm.cmp(27, 22)
    asm.b_cond("hs", "_bl_factor_B")
    asm.mul(9, 27, 23)
    asm.add(0, 25, 9)  # P[r,:]
    asm.ldr(1, 19, CTX_O_PI_BL)
    asm.mov(2, 20)
    asm.bl("_dot_neon")
    asm.ldr(10, 19, CTX_Q_PTR)
    asm.ldr_d_reg_lsl3(1, 10, 27)
    asm.fsub_d(1, 1, 0)
    _ptr_from_ctx(asm, 11, SCR_BL_PPI)
    asm.str_d_reg_lsl3(1, 11, 27)

    asm.movz(28, 0)  # c
    asm.label("_bl_B_c")
    asm.cmp(28, 22)
    asm.b_cond("hs", "_bl_B_nextr")
    asm.mul(9, 27, 23)
    asm.add(10, 25, 9)  # P[r,:]
    asm.movi_2d_zero(0)
    asm.movz(11, 0)  # j
    asm.label("_bl_B_j")
    asm.cmp(11, 20)
    asm.b_cond("hs", "_bl_B_store")
    asm.ldr_d_reg_lsl3(1, 10, 11)
    asm.mul(12, 11, 22)
    asm.add(12, 12, 28)
    asm.ldr_d_reg_lsl3(2, 26, 12)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(11, 11, 1)
    asm.b("_bl_B_j")
    asm.label("_bl_B_store")
    asm.cmp(27, 28)
    asm.b_cond("ne", "_bl_B_noom")
    asm.ldr(12, 19, CTX_OMEGA_PTR)
    asm.ldr_d_reg_lsl3(1, 12, 27)
    asm.fadd_d(0, 0, 1)
    asm.label("_bl_B_noom")
    asm.mul(12, 27, 22)
    asm.add(12, 12, 28)
    asm.str_d_reg_lsl3(0, 24, 12)
    asm.add_imm(28, 28, 1)
    asm.b("_bl_B_c")
    asm.label("_bl_B_nextr")
    asm.add_imm(27, 27, 1)
    asm.b("_bl_B_r")

    asm.label("_bl_factor_B")
    _ptr_from_ctx(asm, 0, SCR_BL_B)
    _ptr_from_ctx(asm, 1, SCR_BL_LB)
    asm.mov(2, 22)
    asm.mov(3, 22)
    asm.bl("_chol_factor_neon")

    _ptr_from_ctx(asm, 0, SCR_BL_LB)
    asm.mov(1, 22)
    asm.mov(2, 22)
    _ptr_from_ctx(asm, 3, SCR_BL_PPI)
    _ptr_from_ctx(asm, 4, SCR_BL_BX)
    asm.bl("_chol_solve_neon")

    # mu_bl[i] = pi_bl[i] + sum_k A[i*K + k] * Bx[k]
    asm.ldr(10, 19, CTX_O_PI_BL)
    asm.ldr(11, 19, CTX_O_MU_BL)
    _ptr_from_ctx(asm, 12, SCR_BL_BX)
    asm.movz(9, 0)  # i
    asm.label("_bl_mu_i")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_bl_comp_BY")
    asm.ldr_d_reg_lsl3(0, 10, 9)
    asm.movz(13, 0)  # k
    asm.label("_bl_mu_k")
    asm.cmp(13, 22)
    asm.b_cond("hs", "_bl_mu_st")
    asm.mul(14, 9, 22)
    asm.add(14, 14, 13)
    asm.ldr_d_reg_lsl3(1, 26, 14)
    asm.ldr_d_reg_lsl3(2, 12, 13)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(13, 13, 1)
    asm.b("_bl_mu_k")
    asm.label("_bl_mu_st")
    asm.str_d_reg_lsl3(0, 11, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_bl_mu_i")

    # Solve B * Y[:, j] = A[j, :]^T -> BY[k*N + j]
    asm.label("_bl_comp_BY")
    _ptr_from_ctx(asm, 24, SCR_BL_BY)
    asm.movz(27, 0)  # j
    asm.label("_bl_BY_j")
    asm.cmp(27, 20)
    asm.b_cond("hs", "_bl_comp_Sbl")
    _ptr_from_ctx(asm, 10, SCR_BL_PPI)
    asm.movz(9, 0)
    asm.label("_bl_BY_cp")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_bl_BY_sol")
    asm.mul(11, 27, 22)
    asm.add(11, 11, 9)
    asm.ldr_d_reg_lsl3(0, 26, 11)
    asm.str_d_reg_lsl3(0, 10, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_bl_BY_cp")
    asm.label("_bl_BY_sol")
    _ptr_from_ctx(asm, 0, SCR_BL_LB)
    asm.mov(1, 22)
    asm.mov(2, 22)
    _ptr_from_ctx(asm, 3, SCR_BL_PPI)
    _ptr_from_ctx(asm, 4, SCR_BL_BX)
    asm.bl("_chol_solve_neon")
    _ptr_from_ctx(asm, 10, SCR_BL_BX)
    asm.movz(9, 0)
    asm.label("_bl_BY_st")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_bl_BY_nextj")
    asm.ldr_d_reg_lsl3(0, 10, 9)
    asm.mul(11, 9, 20)
    asm.add(11, 11, 27)
    asm.str_d_reg_lsl3(0, 24, 11)
    asm.add_imm(9, 9, 1)
    asm.b("_bl_BY_st")
    asm.label("_bl_BY_nextj")
    asm.add_imm(27, 27, 1)
    asm.b("_bl_BY_j")

    # Sbl[i,j] = (1+tau)*Slw[i,j] - sum_k A[i*K+k]*BY[k*N+j], then symmetrize
    asm.label("_bl_comp_Sbl")
    _ptr_from_ctx(asm, 25, SCR_SLW_PAD)
    _ptr_from_ctx(asm, 27, SCR_SBL_PAD)
    asm.ldr_d_lit(5, "c_one")
    asm.ldr_d(6, 19, CTX_TAU)
    asm.fadd_d(5, 5, 6)  # 1 + tau
    asm.movz(9, 0)  # i
    asm.label("_bl_S_i")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_bl_S_sym")
    asm.mul(10, 9, 23)
    asm.add(11, 25, 10)  # Slw[i]
    asm.add(12, 27, 10)  # Sbl[i]
    asm.movz(13, 0)  # j
    asm.label("_bl_S_j")
    asm.cmp(13, 20)
    asm.b_cond("hs", "_bl_S_ni")
    asm.ldr_d_reg_lsl3(0, 11, 13)
    asm.fmul_d(0, 0, 5)
    asm.movz(14, 0)  # k
    asm.label("_bl_S_k")
    asm.cmp(14, 22)
    asm.b_cond("hs", "_bl_S_st")
    asm.mul(15, 9, 22)
    asm.add(15, 15, 14)
    asm.ldr_d_reg_lsl3(1, 26, 15)
    asm.mul(15, 14, 20)
    asm.add(15, 15, 13)
    asm.ldr_d_reg_lsl3(2, 24, 15)
    asm.fmsub_d(0, 1, 2, 0)
    asm.add_imm(14, 14, 1)
    asm.b("_bl_S_k")
    asm.label("_bl_S_st")
    asm.str_d_reg_lsl3(0, 12, 13)
    asm.add_imm(13, 13, 1)
    asm.b("_bl_S_j")
    asm.label("_bl_S_ni")
    asm.add_imm(9, 9, 1)
    asm.b("_bl_S_i")

    asm.label("_bl_S_sym")
    asm.ldr_d_lit(5, "c_half")
    asm.movz(9, 0)
    asm.label("_bl_sym_i")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_bl_weights")
    asm.mul(10, 9, 23)
    asm.add(10, 27, 10)
    asm.mov(11, 9)
    asm.label("_bl_sym_j")
    asm.cmp(11, 20)
    asm.b_cond("hs", "_bl_sym_ni")
    asm.mul(12, 11, 23)
    asm.add(12, 27, 12)
    asm.ldr_d_reg_lsl3(0, 10, 11)
    asm.ldr_d_reg_lsl3(1, 12, 9)
    asm.fadd_d(0, 0, 1)
    asm.fmul_d(0, 0, 5)
    asm.str_d_reg_lsl3(0, 10, 11)
    asm.str_d_reg_lsl3(0, 12, 9)
    asm.add_imm(11, 11, 1)
    asm.b("_bl_sym_j")
    asm.label("_bl_sym_ni")
    asm.add_imm(9, 9, 1)
    asm.b("_bl_sym_i")

    asm.label("_bl_weights")
    _ptr_from_ctx(asm, 0, SCR_SBL_PAD)
    asm.ldr(1, 19, CTX_O_S_BL)
    asm.mov(2, 20)
    asm.mov(3, 21)
    asm.bl("_copy_mat_unpad")

    _ptr_from_ctx(asm, 0, SCR_SBL_PAD)
    _ptr_from_ctx(asm, 1, SCR_L_PAD)
    asm.mov(2, 20)
    asm.mov(3, 21)
    asm.bl("_chol_factor_neon")

    _ptr_from_ctx(asm, 0, SCR_L_PAD)
    asm.mov(1, 20)
    asm.mov(2, 21)
    asm.ldr(3, 19, CTX_O_MU_BL)
    _ptr_from_ctx(asm, 4, SCR_U)
    asm.bl("_chol_solve_neon")

    _ptr_from_ctx(asm, 10, SCR_U)
    asm.movi_2d_zero(0)
    asm.movz(9, 0)
    asm.label("_bl_sumz")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_bl_chkz")
    asm.ldr_d_reg_lsl3(1, 10, 9)
    asm.fadd_d(0, 0, 1)
    asm.add_imm(9, 9, 1)
    asm.b("_bl_sumz")
    asm.label("_bl_chkz")
    asm.fabs_d(1, 0)
    asm.ldr_d_lit(2, "c_eps_chol")
    asm.fcmp_d(1, 2)
    asm.b_cond("gt", "_bl_nw")
    emit_exit(asm, 11)
    asm.label("_bl_nw")
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(0, 1, 0)
    asm.ldr(11, 19, CTX_O_W_BL)
    asm.movz(9, 0)
    asm.label("_bl_nwl")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_lo_gmvp_full")
    asm.ldr_d_reg_lsl3(1, 10, 9)
    asm.fmul_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 11, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_bl_nwl")

    # ==================== LONG-ONLY GMVP & EFFICIENT FRONTIER ====================
    asm.label("_lo_gmvp_full")
    _ptr_from_ctx(asm, 0, SCR_SLW_PAD)
    _ptr_from_ctx(asm, 1, SCR_WTMP)
    asm.bl("_solve_lo_gmvp_neon")
    asm.str_d(0, 19, CTX_KKT_GMVP)
    asm.str_d(0, 19, CTX_KKT_FR)

    _ptr_from_ctx(asm, 0, SCR_WTMP)
    asm.ldr(1, 19, CTX_O_WLO_GMVP)
    asm.mov(2, 20)
    asm.bl("_copy_vec")

    # r_min = dot(mu, w_tmp), mu_max = max(mu), i_max = argmax(mu)
    _ptr_from_ctx(asm, 0, SCR_MU)
    _ptr_from_ctx(asm, 1, SCR_WTMP)
    asm.mov(2, 20)
    asm.bl("_dot_neon")  # d0 = r_min

    _ptr_from_ctx(asm, 10, SCR_MU)
    asm.ldr_d(1, 10, 0)  # mu_max = mu[0]
    asm.movz(24, 0)  # x24 = i_max
    asm.movz(9, 1)
    asm.label("_fr_find_max")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_fr_grid")
    asm.ldr_d_reg_lsl3(2, 10, 9)
    asm.fcmp_d(2, 1)
    asm.b_cond("ls", "_fr_fm_next")
    asm.fmov_d(1, 2)
    asm.mov(24, 9)
    asm.label("_fr_fm_next")
    asm.add_imm(9, 9, 1)
    asm.b("_fr_find_max")

    asm.label("_fr_grid")
    # Guard mu_max - r_min > 0.0
    asm.fsub_d(2, 1, 0)
    asm.fcmp_d_zero(2)
    asm.b_cond("gt", "_fr_span_ok")
    emit_exit(asm, 13)
    asm.label("_fr_span_ok")
    # Save r_min, mu_max, r_prev on stack (32 bytes)
    asm.sub_imm(SP, SP, 32)
    asm.str_d(0, SP, 0)  # r_min
    asm.str_d(1, SP, 8)  # mu_max
    asm.str_d(0, SP, 16)  # r_prev = r_min
    asm.ldr_d_lit(3, "c_092")
    asm.fmadd_d(2, 2, 3, 0)  # r_max = r_min + 0.92*(mu_max - r_min)
    asm.fsub_d(2, 2, 0)  # span = r_max - r_min
    asm.ldr(22, 19, CTX_NFR)  # n_fr
    asm.sub_imm(9, 22, 1)
    asm.ucvtf_d_x(3, 9)
    asm.fdiv_d(2, 2, 3)  # dr = span / (n_fr - 1)
    asm.str_d(2, SP, 24)

    # Populate frontier_ret, frontier_vol_sample, frontier_vol_lw (using centered-scaled rh)
    asm.ldr(10, 19, CTX_O_FR_RET)
    asm.ldr(11, 19, CTX_O_FR_VS)
    asm.ldr(12, 19, CTX_O_FR_VLW)
    asm.ldr_d(4, 19, CTX_AS)
    asm.ldr_d(5, 19, CTX_BS)
    asm.ldr_d(6, 19, CTX_CS)
    asm.ldr_d(7, 19, CTX_DS)
    asm.ldr_d(8, 19, CTX_AL)
    asm.ldr_d(9, 19, CTX_BL)
    asm.ldr_d(10, 19, CTX_CL)
    asm.ldr_d(11, 19, CTX_DL)
    asm.ldr_d_lit(12, "c_two")
    asm.ldr_d(16, 19, CTX_MUBAR)
    asm.ldr_d_lit(17, "c_one")
    asm.ldr_d(18, 19, CTX_MUSCALE)
    asm.fdiv_d(17, 17, 18)  # inv_mu_scale

    asm.movz(9, 0)  # m
    asm.label("_fr_an_loop")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_fr_lo0")
    asm.ucvtf_d_x(3, 9)
    asm.fmadd_d(3, 3, 2, 0)  # rt = r_min + m * dr
    asm.str_d_reg_lsl3(3, 10, 9)
    asm.fsub_d(18, 3, 16)
    asm.fmul_d(18, 18, 17)  # rh = (rt - mu_bar) / mu_scale
    # sample vol = sqrt((aS*rh^2 - 2*bS*rh + cS) / DS)
    asm.fmul_d(13, 18, 18)
    asm.fmadd_d(14, 4, 13, 6)
    asm.fmul_d(15, 12, 5)
    asm.fmsub_d(14, 15, 18, 14)
    asm.fdiv_d(14, 14, 7)
    asm.fsqrt_d(14, 14)
    asm.str_d_reg_lsl3(14, 11, 9)
    # lw vol
    asm.fmadd_d(14, 8, 13, 10)
    asm.fmul_d(15, 12, 9)
    asm.fmsub_d(14, 15, 18, 14)
    asm.fdiv_d(14, 14, 11)
    asm.fsqrt_d(14, 14)
    asm.str_d_reg_lsl3(14, 12, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_fr_an_loop")

    # Frontier m=0 is w_lo_gmvp
    asm.label("_fr_lo0")
    _ptr_from_ctx(asm, 0, SCR_WTMP)
    asm.ldr(1, 19, CTX_O_FR_WLO)
    asm.mov(2, 20)
    asm.bl("_copy_vec")

    _ptr_from_ctx(asm, 0, SCR_SLW_PAD)
    _ptr_from_ctx(asm, 1, SCR_WTMP)
    _ptr_from_ctx(asm, 2, SCR_G)
    asm.mov(3, 20)
    asm.mov(4, 21)
    asm.bl("_matvec_neon")
    _ptr_from_ctx(asm, 0, SCR_WTMP)
    _ptr_from_ctx(asm, 1, SCR_G)
    asm.mov(2, 20)
    asm.bl("_dot_neon")
    asm.fsqrt_d(0, 0)
    asm.ldr(10, 19, CTX_O_FR_VLO)
    asm.str_d(0, 10, 0)

    # Frontier m = 1..n_fr-1
    asm.movz(25, 1)  # m = 1
    asm.label("_fr_lo_loop")
    asm.cmp(25, 22)
    asm.b_cond("hs", "_fr_done")
    asm.ldr(10, 19, CTX_O_FR_RET)
    asm.ldr_d_reg_lsl3(0, 10, 25)  # rt
    asm.ldr_d(1, SP, 16)  # r_prev
    asm.ldr_d(2, SP, 8)  # mu_max
    asm.fsub_d(3, 0, 1)
    asm.fsub_d(4, 2, 1)
    asm.fcmp_d_zero(4)
    asm.b_cond("gt", "_fr_denom_ok")
    emit_exit(asm, 13)
    asm.label("_fr_denom_ok")
    asm.fdiv_d(3, 3, 4)  # theta
    asm.ldr_d_lit(4, "c_one")
    asm.fsub_d(4, 4, 3)  # 1 - theta

    _ptr_from_ctx(asm, 11, SCR_WTMP)
    asm.movz(9, 0)
    asm.label("_fr_warm")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_fr_warm_max")
    asm.ldr_d_reg_lsl3(5, 11, 9)
    asm.fmul_d(5, 5, 4)
    asm.str_d_reg_lsl3(5, 11, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_fr_warm")
    asm.label("_fr_warm_max")
    asm.ldr_d_reg_lsl3(5, 11, 24)
    asm.fadd_d(5, 5, 3)
    asm.str_d_reg_lsl3(5, 11, 24)

    asm.str_d(0, SP, 16)  # update r_prev = rt
    _ptr_from_ctx(asm, 0, SCR_SLW_PAD)
    _ptr_from_ctx(asm, 1, SCR_MU)
    _ptr_from_ctx(asm, 2, SCR_WTMP)
    # d0 still holds rt!
    asm.bl("_solve_lo_frontier_neon")  # d0 = gap_m
    asm.ldr_d(1, 19, CTX_KKT_FR)
    asm.fmax_d(1, 1, 0)
    asm.str_d(1, 19, CTX_KKT_FR)

    # Store frontier_w_lo_lw[m*N ..]
    _ptr_from_ctx(asm, 0, SCR_WTMP)
    asm.ldr(1, 19, CTX_O_FR_WLO)
    asm.mul(9, 25, 20)
    asm.lsl_imm(9, 9, 3)
    asm.add(1, 1, 9)
    asm.mov(2, 20)
    asm.bl("_copy_vec")

    # Compute vol_lo[m] = sqrt(w' Sigma_LW w)
    _ptr_from_ctx(asm, 0, SCR_SLW_PAD)
    _ptr_from_ctx(asm, 1, SCR_WTMP)
    _ptr_from_ctx(asm, 2, SCR_G)
    asm.mov(3, 20)
    asm.mov(4, 21)
    asm.bl("_matvec_neon")
    _ptr_from_ctx(asm, 0, SCR_WTMP)
    _ptr_from_ctx(asm, 1, SCR_G)
    asm.mov(2, 20)
    asm.bl("_dot_neon")
    asm.fsqrt_d(0, 0)
    asm.ldr(10, 19, CTX_O_FR_VLO)
    asm.str_d_reg_lsl3(0, 10, 25)

    asm.add_imm(25, 25, 1)
    asm.b("_fr_lo_loop")

    asm.label("_fr_done")
    asm.add_imm(SP, SP, 32)

    # ==================== PART B: 309-WINDOW ROLLING OOS BACKTEST ====================
    asm.movi_2d_zero(0)
    asm.str_d(0, 19, CTX_KKT_ROLL)

    asm.ldr(22, 19, CTX_NWIN)  # n_windows
    asm.ldr(23, 19, CTX_STEP)  # step
    asm.ldr(24, 19, CTX_TWIN)  # T_win
    asm.ldr(25, 19, CTX_NOOS)  # n_oos
    asm.movz(26, 0)  # w_idx = 0

    asm.label("_roll_loop")
    asm.cmp(26, 22)
    asm.b_cond("hs", "_roll_summary")

    # t_start = w_idx * step
    asm.mul(27, 26, 23)  # t_start
    asm.mul(9, 27, 21)  # t_start * stride_N
    asm.lsl_imm(9, 9, 3)
    asm.ldr(0, 19, CTX_R_PTR)
    asm.add(0, 0, 9)
    asm.mov(1, 24)  # T_win
    asm.bl("_cov_and_lw_neon")  # d0 = delta_w
    asm.ldr(10, 19, CTX_O_ROLL_D)
    asm.str_d_reg_lsl3(0, 10, 26)

    # GMVP-Sample -> SCR_WS
    _ptr_from_ctx(asm, 0, SCR_S_PAD)
    _ptr_from_ctx(asm, 1, SCR_L_PAD)
    asm.mov(2, 20)
    asm.mov(3, 21)
    asm.bl("_chol_factor_neon")
    _ptr_from_ctx(asm, 0, SCR_L_PAD)
    asm.mov(1, 20)
    asm.mov(2, 21)
    _ptr_from_ctx(asm, 3, SCR_ONES)
    _ptr_from_ctx(asm, 4, SCR_U)
    asm.bl("_chol_solve_neon")

    _ptr_from_ctx(asm, 10, SCR_U)
    _ptr_from_ctx(asm, 11, SCR_WS)
    asm.movi_2d_zero(0)
    asm.movz(9, 0)
    asm.label("_roll_sums")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_roll_nws")
    asm.ldr_d_reg_lsl3(1, 10, 9)
    asm.fadd_d(0, 0, 1)
    asm.add_imm(9, 9, 1)
    asm.b("_roll_sums")
    asm.label("_roll_nws")
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(0, 1, 0)
    asm.movi_2d_zero(2)
    asm.movz(9, 0)
    asm.label("_roll_nws2")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_roll_nws_pad")
    asm.ldr_d_reg_lsl3(1, 10, 9)
    asm.fmul_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 11, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_roll_nws2")
    asm.label("_roll_nws_pad")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_roll_gmvp_lw")
    asm.str_d_reg_lsl3(2, 11, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_roll_nws_pad")

    # GMVP-LW -> SCR_WL
    asm.label("_roll_gmvp_lw")
    _ptr_from_ctx(asm, 0, SCR_SLW_PAD)
    _ptr_from_ctx(asm, 1, SCR_L_PAD)
    asm.mov(2, 20)
    asm.mov(3, 21)
    asm.bl("_chol_factor_neon")
    _ptr_from_ctx(asm, 0, SCR_L_PAD)
    asm.mov(1, 20)
    asm.mov(2, 21)
    _ptr_from_ctx(asm, 3, SCR_ONES)
    _ptr_from_ctx(asm, 4, SCR_U)
    asm.bl("_chol_solve_neon")

    _ptr_from_ctx(asm, 10, SCR_U)
    _ptr_from_ctx(asm, 11, SCR_WL)
    asm.movi_2d_zero(0)
    asm.movz(9, 0)
    asm.label("_roll_suml")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_roll_nwl")
    asm.ldr_d_reg_lsl3(1, 10, 9)
    asm.fadd_d(0, 0, 1)
    asm.add_imm(9, 9, 1)
    asm.b("_roll_suml")
    asm.label("_roll_nwl")
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(0, 1, 0)
    asm.movi_2d_zero(2)
    asm.movz(9, 0)
    asm.label("_roll_nwl2")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_roll_nwl_pad")
    asm.ldr_d_reg_lsl3(1, 10, 9)
    asm.fmul_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 11, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_roll_nwl2")
    asm.label("_roll_nwl_pad")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_roll_lo")
    asm.str_d_reg_lsl3(2, 11, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_roll_nwl_pad")

    # Long-Only-LW -> SCR_WLO
    asm.label("_roll_lo")
    _ptr_from_ctx(asm, 0, SCR_SLW_PAD)
    _ptr_from_ctx(asm, 1, SCR_WLO)
    asm.bl("_solve_lo_gmvp_neon")  # d0 = gap_w
    asm.ldr(10, 19, CTX_O_ROLL_G)
    asm.str_d_reg_lsl3(0, 10, 26)
    asm.ldr_d(1, 19, CTX_KKT_ROLL)
    asm.fmax_d(1, 1, 0)
    asm.str_d(1, 19, CTX_KKT_ROLL)

    # Evaluate OOS returns for s = 0..step-1 using NEON _dot_neon
    asm.movz(28, 0)  # s = 0
    asm.label("_roll_oos_s")
    asm.cmp(28, 23)
    asm.b_cond("hs", "_roll_nextw")
    asm.add(9, 27, 24)  # t_start + T_win
    asm.add(9, 9, 28)  # + s
    asm.mul(9, 9, 21)
    asm.lsl_imm(9, 9, 3)
    asm.ldr(10, 19, CTX_R_PTR)
    asm.add(29, 10, 9)  # x29 = Rt_ptr

    # oos_idx = w_idx * step + s = t_start + s
    asm.add(11, 27, 28)  # oos_idx
    asm.ldr(12, 19, CTX_O_OOS_R)

    for strat_i, w_scr in [(0, SCR_WEW), (1, SCR_WS), (2, SCR_WL), (3, SCR_WLO)]:
        asm.mov(0, 29)
        _ptr_from_ctx(asm, 1, w_scr)
        asm.mov(2, 20)
        asm.bl("_dot_neon")
        asm.add(11, 27, 28)
        asm.ldr(12, 19, CTX_O_OOS_R)
        if strat_i > 0:
            asm.movz(13, strat_i)
            asm.madd(11, 13, 25, 11)
        asm.str_d_reg_lsl3(0, 12, 11)

    asm.add_imm(28, 28, 1)
    asm.b("_roll_oos_s")

    asm.label("_roll_nextw")
    asm.add_imm(26, 26, 1)
    asm.b("_roll_loop")

    # Compute OOS summary stats for all 4 strategies
    asm.label("_roll_summary")
    asm.ldr(22, 19, CTX_O_OOS_R)
    asm.ldr(23, 19, CTX_O_OOS_SUM)
    asm.ldr_d_lit(6, "c_252")
    asm.fsqrt_d(7, 6)  # sqrt(252)
    asm.ldr_d(8, 19, CTX_RF)
    asm.fmul_d(8, 8, 6)  # ann_rf = 252 * rf_daily
    asm.ldr_d_lit(9, "c_one")
    asm.ucvtf_d_x(10, 25)  # (double)n_oos
    asm.sub_imm(14, 25, 1)
    asm.ucvtf_d_x(11, 14)  # (double)(n_oos - 1)

    asm.movz(26, 0)  # k = 0..3
    asm.label("_sum_k")
    asm.cmp_imm(26, 4)
    asm.b_cond("hs", "_stop_timer")
    asm.mul(10, 26, 25)
    asm.lsl_imm(10, 10, 3)
    asm.add(10, 22, 10)  # rk

    asm.movi_2d_zero(0)  # sum
    asm.fmov_d(1, 9)  # wealth = 1.0
    asm.movz(11, 0)
    asm.label("_sum_t1")
    asm.cmp(11, 25)
    asm.b_cond("hs", "_sum_t2_init")
    asm.ldr_d_reg_lsl3(2, 10, 11)
    asm.fadd_d(0, 0, 2)
    asm.fadd_d(3, 9, 2)
    asm.fmul_d(1, 1, 3)
    asm.add_imm(11, 11, 1)
    asm.b("_sum_t1")

    asm.label("_sum_t2_init")
    asm.fdiv_d(2, 0, 10)  # mean_d
    asm.movi_2d_zero(3)  # sse = 0
    asm.movz(11, 0)
    asm.label("_sum_t2")
    asm.cmp(11, 25)
    asm.b_cond("hs", "_sum_store")
    asm.ldr_d_reg_lsl3(4, 10, 11)
    asm.fsub_d(4, 4, 2)
    asm.fmadd_d(3, 4, 4, 3)
    asm.add_imm(11, 11, 1)
    asm.b("_sum_t2")

    asm.label("_sum_store")
    asm.fdiv_d(3, 3, 11)
    asm.fsqrt_d(3, 3)  # std_d
    asm.fmul_d(4, 2, 6)  # ann_mean
    asm.fmul_d(5, 3, 7)  # ann_vol
    asm.ldr_d_lit(13, "c_eps_chol")
    asm.fcmp_d(5, 13)
    asm.b_cond("gt", "_sum_vol_ok")
    emit_exit(asm, 14)
    asm.label("_sum_vol_ok")
    asm.fsub_d(12, 4, 8)
    asm.fdiv_d(12, 12, 5)  # ann_sharpe

    asm.lsl_imm(12, 26, 2)  # k * 4
    asm.str_d_reg_lsl3(4, 23, 12)
    asm.add_imm(12, 12, 1)
    asm.str_d_reg_lsl3(5, 23, 12)
    asm.add_imm(12, 12, 1)
    asm.str_d_reg_lsl3(12, 23, 12)
    asm.add_imm(12, 12, 1)
    asm.str_d_reg_lsl3(1, 23, 12)

    asm.add_imm(26, 26, 1)
    asm.b("_sum_k")

    # ==================== STOP COMPUTE-ONLY TIMER ====================
    asm.label("_stop_timer")
    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, 19, CTX_T1)
    asm.mrs_cntfrq(10)
    asm.str(10, 19, CTX_CNTFRQ)

    # Fill 128-byte output header
    asm.ldr(11, 19, CTX_OUT_PTR)
    asm.mov_imm64(12, OUT_MAGIC)
    asm.str(12, 11, 0)
    asm.ldr(12, 19, CTX_T)
    asm.str(12, 11, 8)
    asm.ldr(12, 19, CTX_N)
    asm.str(12, 11, 16)
    asm.ldr(12, 19, CTX_STRIDE)
    asm.str(12, 11, 24)
    asm.ldr(12, 19, CTX_NFR)
    asm.str(12, 11, 32)
    asm.ldr(12, 19, CTX_NWIN)
    asm.str(12, 11, 40)
    asm.ldr(12, 19, CTX_NOOS)
    asm.str(12, 11, 48)
    asm.ldr(12, 19, CTX_K)
    asm.str(12, 11, 56)
    asm.ldr(12, 19, CTX_T0)
    asm.sub(13, 9, 12)  # elapsed_ticks
    asm.str(13, 11, 64)
    asm.str(10, 11, 72)
    asm.ldr_d(0, 19, CTX_DELTA_FULL)
    asm.str_d(0, 11, 80)
    asm.ldr_d(0, 19, CTX_MULW_FULL)
    asm.str_d(0, 11, 88)
    asm.ldr_d(0, 19, CTX_KKT_GMVP)
    asm.str_d(0, 11, 96)
    asm.ldr_d(0, 19, CTX_KKT_FR)
    asm.str_d(0, 11, 104)
    asm.ldr_d(0, 19, CTX_KKT_ROLL)
    asm.str_d(0, 11, 112)
    asm.movz(12, 0)
    asm.str(12, 11, 120)

    # Write output binary file
    asm.ldr(0, 19, CTX_OUT_PATH)
    asm.ldr(1, 19, CTX_OUT_PTR)
    asm.ldr(2, 19, CTX_OUT_BYTES)
    asm.bl("_write_file")

    # Print clean summary line via pure ARM64 syscall printer
    emit_write_literal(asm, "s_hdr", b"portfolio_arm64 ticks=")
    asm.ldr(9, 19, CTX_T1)
    asm.ldr(10, 19, CTX_T0)
    asm.sub(0, 9, 10)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_ms", b" ms=")
    asm.ldr(9, 19, CTX_T1)
    asm.ldr(10, 19, CTX_T0)
    asm.sub(9, 9, 10)
    asm.ldr(10, 19, CTX_CNTFRQ)
    asm.ucvtf_d_x(0, 9)
    asm.ucvtf_d_x(1, 10)
    asm.fdiv_d(0, 0, 1)
    asm.ldr_d_lit(2, "c_1000")
    asm.fmul_d(0, 0, 2)
    asm.bl("_print_f64")
    emit_write_literal(asm, "s_del", b" delta=")
    asm.ldr_d(0, 19, CTX_DELTA_FULL)
    asm.bl("_print_f64")
    emit_write_literal(asm, "s_sh", b" sharpe_lo=")
    asm.ldr(10, 19, CTX_O_OOS_SUM)
    asm.ldr_d(0, 10, 14 * 8)  # strat 3, col 2 = index 14
    asm.bl("_print_f64")
    emit_print_newline(asm, "s_nl")

    emit_exit(asm, 0)

    # ==================== SUBROUTINES ====================
    emit_dot_neon(asm)
    emit_matvec_neon(asm)
    emit_chol_factor_neon(asm)
    emit_chol_solve_neon(asm)
    emit_cov_and_lw_neon(asm)
    emit_solve_lo_gmvp_neon(asm)
    emit_solve_lo_frontier_neon(asm)
    emit_copy_helpers(asm)
    emit_check_finite_helper(asm)
    emit_open_lseek_mmap_ro_subroutine(asm)
    emit_write_file_subroutine(asm)
    emit_print_f64_subroutine(asm)
    emit_print_u64_subroutine(asm)

    machine_bytes, code_len = asm.assemble()
    info = emit_macho_arm64(machine_bytes, code_len, out_path, identifier="portfolio_arm64")
    return info


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    out_path = repo_root / "dist" / "portfolio_arm64"
    info = build_portfolio_binary(out_path)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
