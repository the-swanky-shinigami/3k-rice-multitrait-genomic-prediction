#!/usr/bin/env python3
"""
Step 4 of Revision Plan Execution (Analysis B1 & B2 + Table S3):
  Regularized Multivariate GBLUP (MT-GBLUP) using full 404,388-SNP VanRaden GRM
  across exact 15 outer CV folds (split_seeds=[42, 101, 777], 5 folds, 40% target-only masks).

Variants evaluated under strict genotype-only test rule (y_test = NA for ALL traits):
  - B1_H1_H4:      5-trait MT-GBLUP per target (Target + H1..H4) via exact Schur-complement REML
  - B1_H1_H3_NoH4: 4-trait sensitivity MT-GBLUP per target (Target + H1..H3, excluding collinear H4)
  - B2_FiveTarget: Joint 5-trait MT-GBLUP (T1..T5 jointly, with explicit co-measured assay disclosure)

Regularization & Exact Analytical Gradient REML:
  Convex diagonal shrinkage applied to SPD variance-covariance matrices during REML:
    G = (1 - lambda) * G_0 + lambda * diag(G_0) + eps * I
    R = (1 - lambda) * R_0 + lambda * diag(R_0) + eps * I
  with exact analytical REML gradients (verified against central finite differences on Fold 1
  for both Schur-complement and Dense solvers) + L-BFGS-B optimization.
"""

import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
from pandas_plink import read_plink1_bin
from scipy import linalg, optimize
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ART_DIR = BASE_DIR / "artifacts"

SPLIT_SEEDS = [42, 101, 777]
N_SPLITS = 5
PRIMARY_OBS_RATIO = 0.40
TARGET_INDICES = [4, 5, 6, 7, 8]
HELPER_INDICES = [0, 1, 2, 3]
TARGET_COLS = [
    "T1_Drought_Resistance_Grade",
    "T2_Heat_Survival_Rate",
    "T3_Heat_Leaf_Score",
    "T4_Sheath_Blight_Lesion_Height",
    "T5_Sheath_Blight_Relative_Lesion_Height",
]


def generate_target_only_masks(Y_train: np.ndarray, obs_ratio: float, seed: int):
    rng = np.random.RandomState(seed)
    Y_m = Y_train.copy()
    M_orig = (~np.isnan(Y_train)).astype(np.float32)
    M_m = M_orig.copy()
    for t_idx in TARGET_INDICES:
        valid_idx = np.where(~np.isnan(Y_train[:, t_idx]))[0]
        n_valid = len(valid_idx)
        n_keep = int(np.round(n_valid * obs_ratio))
        if n_keep > 0 and obs_ratio < 1.0:
            kept_idx = rng.choice(valid_idx, size=n_keep, replace=False)
            masked_idx = np.setdiff1d(valid_idx, kept_idx)
            Y_m[masked_idx, t_idx] = np.nan
            M_m[masked_idx, t_idx] = 0.0
    return Y_m, M_m


def build_infold_vanraden_grm_exact(X_full: np.ndarray, tr_idx: np.ndarray, te_idx: np.ndarray):
    """Exact in-fold VanRaden GRM matching Single_Trait_GBLUP_Full (promote to float64 for REML)."""
    X_tr = X_full[tr_idx]
    X_te = X_full[te_idx]
    n_tr = len(tr_idx)
    p = np.nanmean(X_tr, axis=0) / 2.0
    p = np.clip(p, 0.005, 0.995)
    Z_tr = np.nan_to_num(X_tr - 2.0 * p, nan=0.0)
    Z_te = np.nan_to_num(X_te - 2.0 * p, nan=0.0)
    denom = float(2.0 * np.sum(p * (1.0 - p)))
    if denom <= 0.0:
        denom = 1.0
    K_tr = (np.dot(Z_tr, Z_tr.T) / denom).astype(np.float64) + np.eye(n_tr, dtype=np.float64) * 1e-4
    K_tr = 0.5 * (K_tr + K_tr.T)
    K_te_tr = (np.dot(Z_te, Z_tr.T) / denom).astype(np.float64)
    return K_tr, K_te_tr


def univariate_reml_init(y_std: np.ndarray, K_sub: np.ndarray):
    n = len(y_std)
    X = np.ones((n, 1), dtype=np.float64)
    Q_full, _ = np.linalg.qr(X, mode="complete")
    Q_perp = Q_full[:, 1:]
    K_perp = Q_perp.T @ K_sub @ Q_perp
    K_perp = 0.5 * (K_perp + K_perp.T)
    d, U = np.linalg.eigh(K_perp)
    d = np.maximum(d, 0.0)
    z = U.T @ (Q_perp.T @ y_std)
    z2 = z ** 2
    df = n - 1

    def ll(h2: float) -> float:
        w = h2 * d + (1.0 - h2)
        s2 = float(np.sum(z2 / w) / df)
        return -0.5 * (df * np.log(max(s2, 1e-18)) + float(np.sum(np.log(w))))

    res = optimize.minimize_scalar(lambda h: -ll(h), bounds=(0.01, 0.98), method="bounded")
    h2 = float(res.x)
    w = h2 * d + (1.0 - h2)
    s2 = float(np.sum(z2 / w) / df)
    return max(1e-3, h2 * s2), max(1e-3, (1.0 - h2) * s2)


def unpack_cov_and_vjp_parts(theta: np.ndarray, T: int, lam: float, eps: float = 1e-5):
    n_chol = T * (T + 1) // 2
    tril_idx = np.tril_indices(T, k=-1)

    def build(vec: np.ndarray):
        L = np.zeros((T, T), dtype=np.float64)
        np.fill_diagonal(L, np.exp(vec[:T]))
        if T > 1:
            L[tril_idx] = vec[T:]
        C0 = L @ L.T
        C = (1.0 - lam) * C0 + lam * np.diag(np.diag(C0)) + eps * np.eye(T)
        C = 0.5 * (C + C.T)
        return C, L

    G, L_G = build(theta[:n_chol])
    R, L_R = build(theta[n_chol:])
    return G, R, L_G, L_R


def cov_vjp(dC: np.ndarray, L: np.ndarray, T: int, lam: float) -> np.ndarray:
    dC_sym = 0.5 * (dC + dC.T)
    dC0 = (1.0 - lam) * dC_sym + lam * np.diag(np.diag(dC_sym))
    dL = 2.0 * (dC0 @ L)
    n_chol = T * (T + 1) // 2
    grad = np.zeros(n_chol, dtype=np.float64)
    grad[:T] = np.diag(dL) * np.diag(L)
    if T > 1:
        tril_idx = np.tril_indices(T, k=-1)
        grad[T:] = dL[tril_idx]
    return grad


def pack_diag_init(g_diag: np.ndarray, r_diag: np.ndarray) -> np.ndarray:
    T = len(g_diag)
    n_chol = T * (T + 1) // 2
    theta = np.zeros(2 * n_chol, dtype=np.float64)
    theta[:T] = 0.5 * np.log(np.maximum(g_diag, 1e-4))
    theta[n_chol : n_chol + T] = 0.5 * np.log(np.maximum(r_diag, 1e-4))
    return theta


def make_bounds(T: int):
    n_chol = T * (T + 1) // 2
    one_b = [(-5.0, 2.5)] * T + [(-3.0, 3.0)] * (n_chol - T)
    return one_b + one_b


def dense_reml_nll_grad_blup(G: np.ndarray, R: np.ndarray, y_vec: np.ndarray, X_mat: np.ndarray,
                             K_obs: np.ndarray, E_obs: np.ndarray, t1: np.ndarray, t2: np.ndarray,
                             need_grad: bool = True, return_blup: bool = False):
    N_obs, T_dim = X_mat.shape
    V = G[t1, t2] * K_obs + R[t1, t2] * E_obs
    V = 0.5 * (V + V.T)
    try:
        L = np.linalg.cholesky(V)
    except np.linalg.LinAlgError:
        if return_blup:
            return 1e12, None, None
        return (1e12, None, None) if need_grad else 1e12

    logdet_V = 2.0 * float(np.sum(np.log(np.diag(L))))
    M = np.column_stack([X_mat, y_vec])
    Vinv_M = linalg.cho_solve((L, True), M)
    Mt_Vinv_M = M.T @ Vinv_M
    XtVinvX = Mt_Vinv_M[:T_dim, :T_dim]
    XtVinvy = Mt_Vinv_M[:T_dim, T_dim]
    yVinvy = float(Mt_Vinv_M[T_dim, T_dim])

    try:
        Lx = np.linalg.cholesky(0.5 * (XtVinvX + XtVinvX.T))
    except np.linalg.LinAlgError:
        if return_blup:
            return 1e12, None, None
        return (1e12, None, None) if need_grad else 1e12

    logdet_XtVinvX = 2.0 * float(np.sum(np.log(np.diag(Lx))))
    beta = linalg.cho_solve((Lx, True), XtVinvy)
    yPy = yVinvy - float(beta @ XtVinvy)
    nll = 0.5 * (logdet_V + logdet_XtVinvX + yPy)
    alpha = Vinv_M[:, T_dim] - Vinv_M[:, :T_dim] @ beta

    if return_blup:
        return nll, beta, alpha

    if not need_grad:
        return nll

    inv_V = linalg.cho_solve((L, True), np.eye(N_obs))
    inv_XtVinvX = linalg.cho_solve((Lx, True), np.eye(T_dim))
    VX = Vinv_M[:, :T_dim]
    P = inv_V - (VX @ inv_XtVinvX) @ VX.T
    Q = P - np.outer(alpha, alpha)
    dG = 0.5 * (X_mat.T @ (Q * K_obs) @ X_mat)
    dR = 0.5 * (X_mat.T @ (Q * E_obs) @ X_mat)
    return nll, dG, dR


class SchurHelperContext:
    """
    Exact 2-block Schur-complement REML value + exact analytical gradient + BLUP solver
    on [Helpers (n_H * p_H), Target (n_t)].
    """

    def __init__(self, K_tr: np.ndarray, S_H: np.ndarray, Q_H: np.ndarray, lam_H: np.ndarray,
                 y_H_std: np.ndarray, S_t: np.ndarray, y_t_std: np.ndarray):
        self.n_H = len(S_H)
        self.p_H = y_H_std.shape[1]
        self.n_t = len(S_t)
        self.T = self.p_H + 1
        self.S_H = S_H
        self.S_t = S_t
        self.Q_H = Q_H
        self.lam_H = lam_H

        self.K_tt = K_tr[np.ix_(S_t, S_t)]
        K_Ht = K_tr[np.ix_(S_H, S_t)]
        E_Ht = (S_H[:, None] == S_t[None, :]).astype(np.float64)
        self.A_K = Q_H.T @ K_Ht  # (n_H, n_t)
        self.A_E = Q_H.T @ E_Ht  # (n_H, n_t)

        M_H = np.zeros((self.n_H, self.p_H, self.T + 1), dtype=np.float64)
        for h in range(self.p_H):
            M_H[:, h, h] = 1.0
        M_H[:, :, self.T] = y_H_std
        # Q_H.T @ M_H reshaped (n_H x p_H*(T+1)) -> no einsum
        self.M_H_rot = (Q_H.T @ M_H.reshape(self.n_H, -1)).reshape(self.n_H, self.p_H, self.T + 1)

        self.M_t = np.zeros((self.n_t, self.T + 1), dtype=np.float64)
        self.M_t[:, self.p_H] = 1.0
        self.M_t[:, self.T] = y_t_std

    def nll_grad_or_blup(self, G: np.ndarray, R: np.ndarray, need_grad: bool = True, return_blup: bool = False):
        p_H = self.p_H
        T = self.T
        n_H = self.n_H
        n_t = self.n_t

        G_HH = G[:p_H, :p_H]
        R_HH = R[:p_H, :p_H]
        g_Ht = G[:p_H, p_H]
        r_Ht = R[:p_H, p_H]
        g_tt = float(G[p_H, p_H])
        r_tt = float(R[p_H, p_H])

        B = self.lam_H[:, None, None] * G_HH[None, :, :] + R_HH[None, :, :]
        B = 0.5 * (B + np.swapaxes(B, -1, -2))
        try:
            sign, logdet_B = np.linalg.slogdet(B)
            if np.any(sign <= 0):
                if return_blup:
                    return 1e12, None, None, None
                return (1e12, None, None) if need_grad else 1e12
            inv_B = np.linalg.inv(B)
        except np.linalg.LinAlgError:
            if return_blup:
                return 1e12, None, None, None
            return (1e12, None, None) if need_grad else 1e12

        logdet_VHH = float(np.sum(logdet_B))

        V_Ht_rot = g_Ht[None, :, None] * self.A_K[:, None, :] + r_Ht[None, :, None] * self.A_E[:, None, :]
        Z_rot = np.matmul(inv_B, V_Ht_rot)

        V_tt = g_tt * self.K_tt + r_tt * np.eye(n_t)
        V_Ht_flat = V_Ht_rot.reshape(-1, n_t)
        Z_flat = Z_rot.reshape(-1, n_t)
        cross_quad = V_Ht_flat.T @ Z_flat
        S_tt = 0.5 * ((V_tt - cross_quad) + (V_tt - cross_quad).T)
        try:
            L_S = np.linalg.cholesky(S_tt)
        except np.linalg.LinAlgError:
            if return_blup:
                return 1e12, None, None, None
            return (1e12, None, None) if need_grad else 1e12

        logdet_S = 2.0 * float(np.sum(np.log(np.diag(L_S))))
        logdet_V = logdet_VHH + logdet_S

        u_H_rot = np.matmul(inv_B, self.M_H_rot)
        u_H_flat = u_H_rot.reshape(-1, T + 1)
        r_t = self.M_t - (V_Ht_flat.T @ u_H_flat)
        w_t = linalg.cho_solve((L_S, True), r_t)
        w_H_flat = u_H_flat - (Z_flat @ w_t)
        w_H_rot = w_H_flat.reshape(n_H, p_H, T + 1)

        M_H_flat = self.M_H_rot.reshape(-1, T + 1)
        Mt_Vinv_M = (M_H_flat.T @ w_H_flat) + (self.M_t.T @ w_t)
        XtVinvX = Mt_Vinv_M[:T, :T]
        XtVinvy = Mt_Vinv_M[:T, T]
        yVinvy = float(Mt_Vinv_M[T, T])

        try:
            Lx = np.linalg.cholesky(0.5 * (XtVinvX + XtVinvX.T))
        except np.linalg.LinAlgError:
            if return_blup:
                return 1e12, None, None, None
            return (1e12, None, None) if need_grad else 1e12

        logdet_XtVinvX = 2.0 * float(np.sum(np.log(np.diag(Lx))))
        beta = linalg.cho_solve((Lx, True), XtVinvy)
        yPy = yVinvy - float(beta @ XtVinvy)
        nll = 0.5 * (logdet_V + logdet_XtVinvX + yPy)

        alpha_H_rot = w_H_rot[:, :, T] - np.matmul(w_H_rot[:, :, :T], beta)
        alpha_t = w_t[:, T] - w_t[:, :T] @ beta

        if return_blup:
            alpha_H = self.Q_H @ alpha_H_rot
            return nll, beta, alpha_H, alpha_t

        if not need_grad:
            return nll

        # Analytical gradient: 0.5 * (tr(V^-1 dV) - tr(U C_beta U^T dV) - alpha^T dV alpha)
        D = linalg.cho_solve((L_S, True), np.eye(n_t))  # (n_t, n_t)
        ZD_rot = (Z_flat @ D).reshape(n_H, p_H, n_t)
        Vinv_HH_rot = inv_B + np.matmul(ZD_rot, np.swapaxes(Z_rot, -1, -2))

        Tr_G = np.zeros((T, T), dtype=np.float64)
        Tr_R = np.zeros((T, T), dtype=np.float64)

        # Piece 1: V^-1 contribution
        Tr_G[:p_H, :p_H] += np.sum(self.lam_H[:, None, None] * Vinv_HH_rot, axis=0)
        Tr_R[:p_H, :p_H] += np.sum(Vinv_HH_rot, axis=0)

        cross_G = -np.sum(ZD_rot * self.A_K[:, None, :], axis=(0, 2))
        cross_R = -np.sum(ZD_rot * self.A_E[:, None, :], axis=(0, 2))
        Tr_G[:p_H, p_H] += cross_G
        Tr_G[p_H, :p_H] += cross_G
        Tr_R[:p_H, p_H] += cross_R
        Tr_R[p_H, :p_H] += cross_R

        Tr_G[p_H, p_H] += float(np.sum(D * self.K_tt))
        Tr_R[p_H, p_H] += float(np.trace(D))

        # Piece 2: - (U C_beta U^T + alpha alpha^T) contribution across T+1 vectors
        C_beta = linalg.cho_solve((Lx, True), np.eye(T))
        W_mat = np.zeros((T + 1, T + 1), dtype=np.float64)
        W_mat[:T, :T] = C_beta
        W_mat[T, T] = 1.0

        F_H = np.concatenate([w_H_rot[:, :, :T], alpha_H_rot[:, :, None]], axis=2)  # (n_H, p_H, T+1)
        F_t = np.column_stack([w_t[:, :T], alpha_t])  # (n_t, T+1)
        F_H_W = F_H @ W_mat  # (n_H, p_H, T+1)
        F_t_W = F_t @ W_mat  # (n_t, T+1)

        # (p_H, n_H * (T+1)) GEMM
        F_H_mat = np.transpose(F_H, (1, 0, 2)).reshape(p_H, -1)
        F_H_W_lam = np.transpose(self.lam_H[:, None, None] * F_H_W, (1, 0, 2)).reshape(p_H, -1)
        F_H_W_mat = np.transpose(F_H_W, (1, 0, 2)).reshape(p_H, -1)

        Tr_G[:p_H, :p_H] -= F_H_mat @ F_H_W_lam.T
        Tr_R[:p_H, :p_H] -= F_H_mat @ F_H_W_mat.T

        AK_FtW = (self.A_K @ F_t_W).ravel()
        AE_FtW = (self.A_E @ F_t_W).ravel()
        c2_G = F_H_mat @ AK_FtW
        c2_R = F_H_mat @ AE_FtW
        Tr_G[:p_H, p_H] -= c2_G
        Tr_G[p_H, :p_H] -= c2_G
        Tr_R[:p_H, p_H] -= c2_R
        Tr_R[p_H, :p_H] -= c2_R

        Tr_G[p_H, p_H] -= float(np.sum(F_t * (self.K_tt @ F_t_W)))
        Tr_R[p_H, p_H] -= float(np.sum(F_t * F_t_W))

        return nll, 0.5 * Tr_G, 0.5 * Tr_R


def make_schur_objective(ctx: SchurHelperContext, T: int, lam: float):
    n_chol = T * (T + 1) // 2

    def obj(th: np.ndarray):
        G, R, L_G, L_R = unpack_cov_and_vjp_parts(th, T, lam)
        out = ctx.nll_grad_or_blup(G, R, need_grad=True, return_blup=False)
        if out[1] is None:
            return 1e12, np.zeros(2 * n_chol, dtype=np.float64)
        nll, dG, dR = out
        gG = cov_vjp(dG, L_G, T, lam)
        gR = cov_vjp(dR, L_R, T, lam)
        return nll, np.concatenate([gG, gR])

    return obj


def make_dense_objective(y_vec: np.ndarray, X_mat: np.ndarray, K_obs: np.ndarray, E_obs: np.ndarray,
                         t1: np.ndarray, t2: np.ndarray, T: int, lam: float):
    n_chol = T * (T + 1) // 2

    def obj(th: np.ndarray):
        G, R, L_G, L_R = unpack_cov_and_vjp_parts(th, T, lam)
        out = dense_reml_nll_grad_blup(G, R, y_vec, X_mat, K_obs, E_obs, t1, t2, need_grad=True, return_blup=False)
        if out[1] is None:
            return 1e12, np.zeros(2 * n_chol, dtype=np.float64)
        nll, dG, dR = out
        gG = cov_vjp(dG, L_G, T, lam)
        gR = cov_vjp(dR, L_R, T, lam)
        return nll, np.concatenate([gG, gR])

    return obj


def check_gradient_fd(obj_fn, theta: np.ndarray, name: str):
    eps = 1e-6
    val0, grad_ana = obj_fn(theta)
    grad_fd = np.zeros_like(theta)
    for k in range(len(theta)):
        tp = theta.copy()
        tm = theta.copy()
        tp[k] += eps
        tm[k] -= eps
        vp, _ = obj_fn(tp)
        vm, _ = obj_fn(tm)
        grad_fd[k] = (vp - vm) / (2.0 * eps)
    max_err = float(np.max(np.abs(grad_ana - grad_fd)))
    rel_err = max_err / max(1.0, float(np.max(np.abs(grad_fd))))
    print(f"Analytical gradient FD check [{name}]: max_abs_err={max_err:.2e}, rel_err={rel_err:.2e}")
    assert max_err < 1e-4 or rel_err < 1e-5, f"Gradient mismatch in {name}: max_err={max_err}"


def fit_helpers_only_reml_init(Q_H: np.ndarray, lam_H: np.ndarray, y_H_std: np.ndarray,
                               h_g_init, h_r_init, lam_cov: float):
    """Fits p_H x p_H helper REML once per fold to warm-start B1 Cholesky factors."""
    n_H, p_H = y_H_std.shape
    n_chol_H = p_H * (p_H + 1) // 2
    M_H = np.zeros((n_H, p_H, p_H + 1), dtype=np.float64)
    for h in range(p_H):
        M_H[:, h, h] = 1.0
    M_H[:, :, p_H] = y_H_std
    M_H_rot = (Q_H.T @ M_H.reshape(n_H, -1)).reshape(n_H, p_H, p_H + 1)
    M_H_flat = M_H_rot.reshape(-1, p_H + 1)

    def obj_H(th_H: np.ndarray):
        G_H, R_H, L_G, L_R = unpack_cov_and_vjp_parts(th_H, p_H, lam_cov)
        B = lam_H[:, None, None] * G_H[None, :, :] + R_H[None, :, :]
        B = 0.5 * (B + np.swapaxes(B, -1, -2))
        try:
            sign, logdet_B = np.linalg.slogdet(B)
            if np.any(sign <= 0):
                return 1e12, np.zeros(2 * n_chol_H, dtype=np.float64)
            inv_B = np.linalg.inv(B)
        except np.linalg.LinAlgError:
            return 1e12, np.zeros(2 * n_chol_H, dtype=np.float64)
        logdet_V = float(np.sum(logdet_B))
        w_H = np.matmul(inv_B, M_H_rot)
        w_flat = w_H.reshape(-1, p_H + 1)
        Mt_Vinv_M = M_H_flat.T @ w_flat
        XtVinvX = Mt_Vinv_M[:p_H, :p_H]
        XtVinvy = Mt_Vinv_M[:p_H, p_H]
        yVinvy = float(Mt_Vinv_M[p_H, p_H])
        Lx = np.linalg.cholesky(0.5 * (XtVinvX + XtVinvX.T))
        logdet_X = 2.0 * float(np.sum(np.log(np.diag(Lx))))
        beta = linalg.cho_solve((Lx, True), XtVinvy)
        yPy = yVinvy - float(beta @ XtVinvy)
        nll = 0.5 * (logdet_V + logdet_X + yPy)
        alpha_H = w_H[:, :, p_H] - np.matmul(w_H[:, :, :p_H], beta)
        C_beta = linalg.cho_solve((Lx, True), np.eye(p_H))
        W_mat = np.zeros((p_H + 1, p_H + 1), dtype=np.float64)
        W_mat[:p_H, :p_H] = C_beta
        W_mat[p_H, p_H] = 1.0
        F_H = np.concatenate([w_H[:, :, :p_H], alpha_H[:, :, None]], axis=2)
        F_W = F_H @ W_mat
        F_mat = np.transpose(F_H, (1, 0, 2)).reshape(p_H, -1)
        F_W_lam = np.transpose(lam_H[:, None, None] * F_W, (1, 0, 2)).reshape(p_H, -1)
        F_W_mat = np.transpose(F_W, (1, 0, 2)).reshape(p_H, -1)
        dG = 0.5 * (np.sum(lam_H[:, None, None] * inv_B, axis=0) - (F_mat @ F_W_lam.T))
        dR = 0.5 * (np.sum(inv_B, axis=0) - (F_mat @ F_W_mat.T))
        return nll, np.concatenate([cov_vjp(dG, L_G, p_H, lam_cov), cov_vjp(dR, L_R, p_H, lam_cov)])

    th0_H = pack_diag_init(np.asarray(h_g_init), np.asarray(h_r_init))
    res_H = optimize.minimize(
        obj_H, th0_H, method="L-BFGS-B", jac=True, bounds=make_bounds(p_H),
        options={"ftol": 1e-8, "gtol": 1e-5, "maxiter": 400},
    )
    return res_H.x


def fit_mtgblup_schur_helper_block(
    K_tr: np.ndarray, K_te_tr: np.ndarray, Y_tr_m: np.ndarray,
    helper_cols_idx, lam_cov: float, verify_self: bool = False
):
    n_tr = K_tr.shape[0]
    n_te = K_te_tr.shape[0]
    p_H = len(helper_cols_idx)
    T = p_H + 1

    h_obs_mask = ~np.isnan(Y_tr_m[:, helper_cols_idx[0]])
    for h_c in helper_cols_idx[1:]:
        assert np.array_equal(h_obs_mask, ~np.isnan(Y_tr_m[:, h_c])), "Helper missingness mismatch!"
    S_H = np.where(h_obs_mask)[0]
    y_H_raw = Y_tr_m[np.ix_(S_H, helper_cols_idx)]
    mu_H = np.mean(y_H_raw, axis=0)
    sd_H = np.maximum(np.std(y_H_raw, axis=0), 1e-6)
    y_H_std = (y_H_raw - mu_H[None, :]) / sd_H[None, :]

    K_HH = 0.5 * (K_tr[np.ix_(S_H, S_H)] + K_tr[np.ix_(S_H, S_H)].T)
    lam_H, Q_H = np.linalg.eigh(K_HH)
    lam_H = np.maximum(lam_H, 0.0)

    h_g_init, h_r_init = [], []
    for h in range(p_H):
        g_i, r_i = univariate_reml_init(y_H_std[:, h], K_HH)
        h_g_init.append(g_i)
        h_r_init.append(r_i)

    # Fit pure p_H x p_H helper REML once per fold for warm-start
    th_H_warm = fit_helpers_only_reml_init(Q_H, lam_H, y_H_std, h_g_init, h_r_init, lam_cov)
    n_chol_H = p_H * (p_H + 1) // 2
    n_tril_H = p_H * (p_H - 1) // 2
    n_chol = T * (T + 1) // 2

    preds_test = np.zeros((n_te, len(TARGET_INDICES)), dtype=np.float32)
    diag_list = []

    for idx_out, t_idx in enumerate(TARGET_INDICES):
        t_obs_mask = ~np.isnan(Y_tr_m[:, t_idx])
        S_t = np.where(t_obs_mask)[0]
        y_t_raw = Y_tr_m[S_t, t_idx]
        mu_t = float(np.mean(y_t_raw))
        sd_t = max(float(np.std(y_t_raw)), 1e-6)
        y_t_std = (y_t_raw - mu_t) / sd_t

        t_g_i, t_r_i = univariate_reml_init(y_t_std, K_tr[np.ix_(S_t, S_t)])
        theta0 = np.zeros(2 * n_chol, dtype=np.float64)
        # Warm-start helper block (0..p_H-1) from th_H_warm
        theta0[:p_H] = th_H_warm[:p_H]
        theta0[p_H] = 0.5 * np.log(max(t_g_i, 1e-4))
        theta0[T : T + n_tril_H] = th_H_warm[p_H : n_chol_H]
        theta0[n_chol : n_chol + p_H] = th_H_warm[n_chol_H : n_chol_H + p_H]
        theta0[n_chol + p_H] = 0.5 * np.log(max(t_r_i, 1e-4))
        theta0[n_chol + T : n_chol + T + n_tril_H] = th_H_warm[n_chol_H + p_H : 2 * n_chol_H]

        ctx = SchurHelperContext(K_tr, S_H, Q_H, lam_H, y_H_std, S_t, y_t_std)
        obj = make_schur_objective(ctx, T, lam_cov)

        if verify_self and idx_out == 0:
            rng_chk = np.random.RandomState(123)
            check_gradient_fd(obj, theta0 + 0.05 * rng_chk.randn(len(theta0)), "Schur B1")

        bounds = make_bounds(T)
        res = optimize.minimize(
            obj,
            theta0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-7, "gtol": 1e-4, "maxiter": 500},
        )
        G_hat, R_hat, _, _ = unpack_cov_and_vjp_parts(res.x, T, lam_cov)
        nll_s, beta_s, alpha_H, alpha_t = ctx.nll_grad_or_blup(G_hat, R_hat, need_grad=False, return_blup=True)

        alpha_mat = np.zeros((n_tr, T), dtype=np.float64)
        alpha_mat[S_H, :p_H] += alpha_H
        alpha_mat[S_t, p_H] += alpha_t
        g_col_t = G_hat[:, p_H]
        u_test_std = K_te_tr @ (alpha_mat @ g_col_t)
        p_test = mu_t + sd_t * (float(beta_s[p_H]) + u_test_std)
        preds_test[:, idx_out] = p_test.astype(np.float32)

        if verify_self and idx_out == 0:
            obs_acc = np.concatenate([np.repeat(S_H, p_H), S_t])
            obs_trt = np.concatenate([np.tile(np.arange(p_H), len(S_H)), np.full(len(S_t), p_H)])
            y_dense = np.concatenate([y_H_std.ravel(), y_t_std])
            X_dense = np.zeros((len(y_dense), T), dtype=np.float64)
            X_dense[np.arange(len(y_dense)), obs_trt] = 1.0
            K_dense = K_tr[np.ix_(obs_acc, obs_acc)]
            E_dense = (obs_acc[:, None] == obs_acc[None, :]).astype(np.float64)
            t1_d, t2_d = obs_trt[:, None], obs_trt[None, :]
            nll_d, beta_d, alpha_d = dense_reml_nll_grad_blup(
                G_hat, R_hat, y_dense, X_dense, K_dense, E_dense, t1_d, t2_d, need_grad=False, return_blup=True
            )
            alpha_mat_d = np.zeros((n_tr, T), dtype=np.float64)
            np.add.at(alpha_mat_d, (obs_acc, obs_trt), alpha_d)
            p_test_d = mu_t + sd_t * (float(beta_d[p_H]) + K_te_tr @ (alpha_mat_d @ g_col_t))
            ll_diff = abs(nll_s - nll_d)
            pred_diff = float(np.max(np.abs(p_test - p_test_d)))
            print(f"Schur vs Dense self-test (Fold 1 T1): |nll_diff|={ll_diff:.2e}, max|pred_diff|={pred_diff:.2e}")
            assert ll_diff < 1e-6 and pred_diff < 1e-6, "Schur vs dense mismatch!"

        eig_G = np.linalg.eigvalsh(G_hat)
        cond_G = float(eig_G[-1] / max(eig_G[0], 1e-12))
        eig_R = np.linalg.eigvalsh(R_hat)
        cond_R = float(eig_R[-1] / max(eig_R[0], 1e-12))
        d_G = np.sqrt(np.diag(G_hat))
        Corr_G = G_hat / np.outer(d_G, d_G)
        max_abs_rg_ht = float(np.max(np.abs(Corr_G[:p_H, p_H])))
        diag_list.append({
            "Target_Idx": idx_out + 1,
            "Converged": bool(res.success),
            "N_Iter": int(res.nit),
            "Cond_G": cond_G,
            "Cond_R": cond_R,
            "Max_Abs_rg_Target_Helper": max_abs_rg_ht,
            "Target_h2_REML": float(G_hat[p_H, p_H] / (G_hat[p_H, p_H] + R_hat[p_H, p_H])),
        })

    return preds_test, diag_list


def fit_mtgblup_five_target_joint(K_tr: np.ndarray, K_te_tr: np.ndarray, Y_tr_m: np.ndarray, lam_cov: float, verify_grad: bool = False):
    n_tr = K_tr.shape[0]
    n_te = K_te_tr.shape[0]
    T = len(TARGET_INDICES)

    obs_acc_list, obs_trt_list, y_std_list = [], [], []
    mu_t = np.zeros(T, dtype=np.float64)
    sd_t = np.ones(T, dtype=np.float64)
    g_diag = np.zeros(T, dtype=np.float64)
    r_diag = np.zeros(T, dtype=np.float64)

    for j, t_idx in enumerate(TARGET_INDICES):
        mask = ~np.isnan(Y_tr_m[:, t_idx])
        S_j = np.where(mask)[0]
        y_raw = Y_tr_m[S_j, t_idx]
        mu_t[j] = float(np.mean(y_raw))
        sd_t[j] = max(float(np.std(y_raw)), 1e-6)
        y_s = (y_raw - mu_t[j]) / sd_t[j]
        g_diag[j], r_diag[j] = univariate_reml_init(y_s, K_tr[np.ix_(S_j, S_j)])
        obs_acc_list.append(S_j)
        obs_trt_list.append(np.full(len(S_j), j, dtype=np.int64))
        y_std_list.append(y_s)

    obs_acc = np.concatenate(obs_acc_list)
    obs_trt = np.concatenate(obs_trt_list)
    y_vec = np.concatenate(y_std_list)
    X_mat = np.zeros((len(y_vec), T), dtype=np.float64)
    X_mat[np.arange(len(y_vec)), obs_trt] = 1.0
    K_obs = K_tr[np.ix_(obs_acc, obs_acc)]
    E_obs = (obs_acc[:, None] == obs_acc[None, :]).astype(np.float64)
    t1_d, t2_d = obs_trt[:, None], obs_trt[None, :]

    obj = make_dense_objective(y_vec, X_mat, K_obs, E_obs, t1_d, t2_d, T, lam_cov)
    theta0 = pack_diag_init(g_diag, r_diag)
    if verify_grad:
        rng_chk = np.random.RandomState(456)
        check_gradient_fd(obj, theta0 + 0.05 * rng_chk.randn(len(theta0)), "Dense B2")

    bounds = make_bounds(T)
    res = optimize.minimize(
        obj,
        theta0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 1e-9, "gtol": 1e-5, "maxiter": 600},
    )
    G_hat, R_hat, _, _ = unpack_cov_and_vjp_parts(res.x, T, lam_cov)
    _, beta, alpha = dense_reml_nll_grad_blup(
        G_hat, R_hat, y_vec, X_mat, K_obs, E_obs, t1_d, t2_d, need_grad=False, return_blup=True
    )

    alpha_mat = np.zeros((n_tr, T), dtype=np.float64)
    np.add.at(alpha_mat, (obs_acc, obs_trt), alpha)
    U_test_std = K_te_tr @ (alpha_mat @ G_hat)
    preds_test = np.zeros((n_te, T), dtype=np.float32)
    for j in range(T):
        preds_test[:, j] = (mu_t[j] + sd_t[j] * (beta[j] + U_test_std[:, j])).astype(np.float32)

    eig_G = np.linalg.eigvalsh(G_hat)
    cond_G = float(eig_G[-1] / max(eig_G[0], 1e-12))
    eig_R = np.linalg.eigvalsh(R_hat)
    cond_R = float(eig_R[-1] / max(eig_R[0], 1e-12))
    d_G = np.sqrt(np.diag(G_hat))
    Corr_G = G_hat / np.outer(d_G, d_G)

    diag = {
        "Converged": bool(res.success),
        "N_Iter": int(res.nit),
        "Cond_G": cond_G,
        "Cond_R": cond_R,
        "rg_T2_T3": float(Corr_G[1, 2]),
        "rg_T4_T5": float(Corr_G[3, 4]),
        "Mean_Abs_rg_CrossDomain": float(np.mean([
            abs(Corr_G[0, 1]), abs(Corr_G[0, 2]), abs(Corr_G[0, 3]), abs(Corr_G[0, 4]),
            abs(Corr_G[1, 3]), abs(Corr_G[1, 4]), abs(Corr_G[2, 3]), abs(Corr_G[2, 4]),
        ])),
    }
    return preds_test, diag


def adjust_p_values_holm(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    sorted_p = p[order]
    adj_sorted = np.zeros(m, dtype=np.float64)
    cum_max = 0.0
    for k in range(m):
        val = min(1.0, max(0.0, sorted_p[k] * (m - k)))
        cum_max = max(cum_max, val)
        adj_sorted[k] = cum_max
    adj = np.zeros(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj


def fast_accession_bootstrap_contrasts(df_oof: pd.DataFrame, contrasts_list, n_boot: int = 10000, seed: int = 42):
    unique_acc = df_oof["Accession_IID"].unique()
    n_acc = len(unique_acc)
    acc_to_int = {iid: idx for idx, iid in enumerate(unique_acc)}

    block_data = {}
    for rep in [1, 2, 3]:
        for t_col in TARGET_COLS:
            sub = df_oof[(df_oof["Repeat"] == rep) & (df_oof["Trait"] == t_col)]
            acc_ints = sub["Accession_IID"].map(acc_to_int).values.astype(np.int64)
            block_data[(rep, t_col)] = (acc_ints, sub["Y_True"].values.astype(np.float64), sub)

    rng = np.random.RandomState(seed)
    boot_weights = np.zeros((n_boot, n_acc), dtype=np.float64)
    for b in range(n_boot):
        sampled = rng.choice(n_acc, size=n_acc, replace=True)
        boot_weights[b] = np.bincount(sampled, minlength=n_acc)

    rows = []
    for c_name, m1, m2 in contrasts_list:
        col1, col2 = f"Pred_{m1}", f"Pred_{m2}"
        rep_deltas = []
        for rep in [1, 2, 3]:
            r2_1_list, r2_2_list = [], []
            for t_col in TARGET_COLS:
                _, y, sub = block_data[(rep, t_col)]
                r2_1_list.append(r2_score(y, sub[col1].values))
                r2_2_list.append(r2_score(y, sub[col2].values))
            rep_deltas.append(np.mean(r2_1_list) - np.mean(r2_2_list))
        delta_point = float(np.mean(rep_deltas))

        boot_deltas = np.zeros(n_boot, dtype=np.float64)
        for rep in [1, 2, 3]:
            rep_diff_b = np.zeros(n_boot, dtype=np.float64)
            for t_col in TARGET_COLS:
                acc_ints, y, sub = block_data[(rep, t_col)]
                p1 = sub[col1].values.astype(np.float64)
                p2 = sub[col2].values.astype(np.float64)
                e1_sq = (y - p1) ** 2
                e2_sq = (y - p2) ** 2
                W = boot_weights[:, acc_ints]
                sum_w = W.sum(axis=1)
                mean_y = (W @ y) / sum_w
                ss_tot = np.sum(W * (y[None, :] - mean_y[:, None]) ** 2, axis=1)
                ss_res1 = W @ e1_sq
                ss_res2 = W @ e2_sq
                r2_1 = 1.0 - (ss_res1 / ss_tot)
                r2_2 = 1.0 - (ss_res2 / ss_tot)
                rep_diff_b += (r2_1 - r2_2) / len(TARGET_COLS)
            boot_deltas += rep_diff_b / 3.0

        boot_mean = float(np.mean(boot_deltas))
        boot_se = float(np.std(boot_deltas, ddof=1))
        ci_low = float(np.percentile(boot_deltas, 2.5))
        ci_high = float(np.percentile(boot_deltas, 97.5))
        p_raw = float(2.0 * min(np.mean(boot_deltas <= 0.0), np.mean(boot_deltas >= 0.0)))
        p_boot = max(1.0 / n_boot, p_raw) if p_raw == 0.0 else p_raw

        rows.append({
            "Contrast": c_name,
            "Model_A": m1,
            "Model_B": m2,
            "Delta_Macro_R2_Primary": delta_point,
            "Bootstrap_Mean": boot_mean,
            "Bootstrap_SE": boot_se,
            "CI95_Lower": ci_low,
            "CI95_Upper": ci_high,
            "Primary_Bootstrap_p_val": p_boot,
        })

    df_con = pd.DataFrame(rows)
    df_con["Primary_Holm_p_val"] = adjust_p_values_holm(df_con["Primary_Bootstrap_p_val"].values)
    df_con["Primary_Significant_0.05"] = df_con["Primary_Holm_p_val"] < 0.05
    return df_con


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lambda-cov", type=float, default=0.20)
    parser.add_argument("--test-fold1", action="store_true")
    args = parser.parse_args()

    lam_cov = args.lambda_cov
    t_start = time.time()
    can = pd.read_csv(DATA_DIR / "canonical_phenotypes.csv")
    oof_orig = pd.read_csv(ART_DIR / "oof_predictions_observed_evaluation.csv")
    bed_path = DATA_DIR / "base_filtered_v0.7_0.8_10kb_1_0.8_50_1.bed"
    G = read_plink1_bin(str(bed_path), ref="a0", verbose=False)
    X_full = G.values.astype(np.float32)
    Y_all = can.iloc[:, 2:].values.astype(np.float32)
    print(f"Loaded genotypes X_full={X_full.shape} in {time.time() - t_start:.2f}s (lambda_cov={lam_cov})")

    pred_records = []
    diag_rows = []
    fold_metric_rows = []

    for rep_idx, split_seed in enumerate(SPLIT_SEEDS):
        rep = rep_idx + 1
        kf_outer = KFold(n_splits=N_SPLITS, shuffle=True, random_state=split_seed)
        for fold_idx, (tr_idx, te_idx) in enumerate(kf_outer.split(can)):
            fold = fold_idx + 1
            if args.test_fold1 and not (rep == 1 and fold == 1):
                continue
            t_f = time.time()
            Y_tr_raw = Y_all[tr_idx]
            Y_te_raw = Y_all[te_idx]
            mask_seed = split_seed + fold_idx * 13
            Y_tr_m, _ = generate_target_only_masks(Y_tr_raw, PRIMARY_OBS_RATIO, mask_seed)

            K_tr, K_te_tr = build_infold_vanraden_grm_exact(X_full, tr_idx, te_idx)

            is_first = (rep == 1 and fold == 1)
            p_b1_h4, d_b1_h4 = fit_mtgblup_schur_helper_block(
                K_tr, K_te_tr, Y_tr_m, [0, 1, 2, 3], lam_cov=lam_cov, verify_self=is_first
            )
            p_b1_h3, d_b1_h3 = fit_mtgblup_schur_helper_block(
                K_tr, K_te_tr, Y_tr_m, [0, 1, 2], lam_cov=lam_cov, verify_self=False
            )
            p_b2, d_b2 = fit_mtgblup_five_target_joint(
                K_tr, K_te_tr, Y_tr_m, lam_cov=lam_cov, verify_grad=is_first
            )

            for row in d_b1_h4:
                diag_rows.append({"Variant": "MT_GBLUP_B1_H1_H4", "Repeat": rep, "Fold": fold, "Lambda": lam_cov, **row})
            for row in d_b1_h3:
                diag_rows.append({"Variant": "MT_GBLUP_B1_H1_H3", "Repeat": rep, "Fold": fold, "Lambda": lam_cov, **row})
            diag_rows.append({"Variant": "MT_GBLUP_B2_FiveTarget", "Repeat": rep, "Fold": fold, "Lambda": lam_cov, **d_b2})

            variants = {
                "MT_GBLUP_B1_H1_H4": p_b1_h4,
                "MT_GBLUP_B1_H1_H3": p_b1_h3,
                "MT_GBLUP_B2_FiveTarget": p_b2,
            }

            for v_name, mat in variants.items():
                t_r2s, t_nrmses = [], []
                for idx_out, t_idx in enumerate(TARGET_INDICES):
                    obs_te = ~np.isnan(Y_te_raw[:, t_idx])
                    y_t = Y_te_raw[obs_te, t_idx]
                    p_t = mat[obs_te, idx_out]
                    t_r2s.append(float(r2_score(y_t, p_t)))
                    sd_tr = float(np.std(Y_tr_raw[~np.isnan(Y_tr_raw[:, t_idx]), t_idx]))
                    t_nrmses.append(float(np.sqrt(np.mean((y_t - p_t) ** 2)) / sd_tr))
                fold_metric_rows.append({
                    "Repeat": rep,
                    "Fold": fold,
                    "Model": v_name,
                    "Macro_R2": float(np.mean(t_r2s)),
                    "Macro_NRMSE": float(np.mean(t_nrmses)),
                    **{f"T{j+1}_R2": t_r2s[j] for j in range(5)},
                })

            for local_i, acc_idx in enumerate(te_idx):
                for idx_out, t_idx in enumerate(TARGET_INDICES):
                    y_true = Y_te_raw[local_i, t_idx]
                    if not np.isnan(y_true):
                        rec = {
                            "Repeat": rep,
                            "Fold": fold,
                            "Accession_Index": int(acc_idx),
                            "Accession_IID": str(can.iloc[acc_idx]["IID"]),
                            "Trait": TARGET_COLS[idx_out],
                            "Y_True": float(y_true),
                        }
                        for v_name, mat in variants.items():
                            rec[f"Pred_{v_name}"] = float(mat[local_i, idx_out])
                        pred_records.append(rec)

            print(
                f"Repeat {rep} Fold {fold}/5 ({time.time() - t_f:.2f}s) | "
                f"B1_H4 R2={fold_metric_rows[-3]['Macro_R2']:.4f} (conv={sum(r['Converged'] for r in d_b1_h4)}/5), "
                f"B1_H3 R2={fold_metric_rows[-2]['Macro_R2']:.4f} (conv={sum(r['Converged'] for r in d_b1_h3)}/5), "
                f"B2_5T R2={fold_metric_rows[-1]['Macro_R2']:.4f} "
                f"(conv={d_b2['Converged']}, rg_T2T3={d_b2['rg_T2_T3']:.3f}, rg_T4T5={d_b2['rg_T4_T5']:.3f})"
            )

    if args.test_fold1:
        print("\n=== FOLD 1 DIAGNOSTIC SUMMARY ===")
        print(pd.DataFrame(diag_rows).to_string(index=False))
        print(pd.DataFrame(fold_metric_rows).to_string(index=False))
        return

    df_diag = pd.DataFrame(diag_rows)
    df_diag.to_csv(ART_DIR / "revision_b_mtgblup_diagnostics.csv", index=False)

    df_new_oof = pd.DataFrame(pred_records)
    merge_keys = ["Repeat", "Fold", "Accession_Index", "Accession_IID", "Trait"]
    ref_cols = [
        "Y_True",
        "Pred_Single_Trait_GBLUP_Full",
        "Pred_Single_Trait_RidgeCV",
        "Pred_Helper_Stacking_Ridge_OOF",
    ]
    df_merged = oof_orig[merge_keys + ref_cols].merge(df_new_oof, on=merge_keys, suffixes=("_Orig", "_New"))
    assert len(df_merged) == len(oof_orig) == 8709
    assert np.allclose(df_merged["Y_True_Orig"], df_merged["Y_True_New"], atol=1e-5)
    df_merged = df_merged.drop(columns=["Y_True_New"]).rename(columns={"Y_True_Orig": "Y_True"})
    df_merged.to_csv(ART_DIR / "revision_b_mtgblup_oof.csv", index=False)

    df_folds = pd.DataFrame(fold_metric_rows)
    all_models = [
        "Helper_Stacking_Ridge_OOF",
        "Single_Trait_RidgeCV",
        "Single_Trait_GBLUP_Full",
        "MT_GBLUP_B1_H1_H4",
        "MT_GBLUP_B1_H1_H3",
        "MT_GBLUP_B2_FiveTarget",
    ]
    s3_rows = []
    for m in all_models:
        rep_macros = []
        t_r2_per_rep = {t: [] for t in TARGET_COLS}
        for rep in [1, 2, 3]:
            sub_r = df_merged[df_merged["Repeat"] == rep]
            r2s = []
            for t_col in TARGET_COLS:
                sub_rt = sub_r[sub_r["Trait"] == t_col]
                r2_val = float(r2_score(sub_rt["Y_True"].values, sub_rt[f"Pred_{m}"].values))
                r2s.append(r2_val)
                t_r2_per_rep[t_col].append(r2_val)
            rep_macros.append(float(np.mean(r2s)))

        rec = {
            "Model": m,
            "Regularization": f"DiagShrink_lambda={lam_cov:.2f}" if m.startswith("MT_GBLUP") else "Baseline",
            "Primary_Repeat_Pooled_Macro_R2": round(float(np.mean(rep_macros)), 6),
            "Repeat_Macro_R2_SD": round(float(np.std(rep_macros, ddof=1)), 6),
            **{f"T{i}_Repeat_Pooled_R2": round(float(np.mean(t_r2_per_rep[t_col])), 6) for i, t_col in enumerate(TARGET_COLS, 1)},
        }
        if m.startswith("MT_GBLUP"):
            f_sub = df_folds[df_folds["Model"] == m]
            d_sub = df_diag[df_diag["Variant"] == m]
            rec["Fold_Macro_R2_Mean"] = round(float(f_sub["Macro_R2"].mean()), 6)
            rec["Fold_Macro_R2_Std"] = round(float(f_sub["Macro_R2"].std(ddof=1)), 6)
            rec["Macro_NRMSE_Mean"] = round(float(f_sub["Macro_NRMSE"].mean()), 6)
            rec["Converged_Solves"] = f"{int(d_sub['Converged'].sum())}/{len(d_sub)}"
            rec["Cond_G_Mean"] = round(float(d_sub["Cond_G"].mean()), 2)
            rec["Cond_G_Max"] = round(float(d_sub["Cond_G"].max()), 2)
            rec["Cond_R_Mean"] = round(float(d_sub["Cond_R"].mean()), 2)
        else:
            rec["Fold_Macro_R2_Mean"] = np.nan
            rec["Fold_Macro_R2_Std"] = np.nan
            rec["Macro_NRMSE_Mean"] = np.nan
            rec["Converged_Solves"] = "ref"
            rec["Cond_G_Mean"] = np.nan
            rec["Cond_G_Max"] = np.nan
            rec["Cond_R_Mean"] = np.nan
        s3_rows.append(rec)

    df_s3 = pd.DataFrame(s3_rows)
    df_s3.to_csv(ART_DIR / "table_s3_mtgblup_summary.csv", index=False)

    contrasts = [
        ("B1_H1_H4 vs Single_Trait_GBLUP_Full", "MT_GBLUP_B1_H1_H4", "Single_Trait_GBLUP_Full"),
        ("B1_H1_H4 vs Single_Trait_RidgeCV", "MT_GBLUP_B1_H1_H4", "Single_Trait_RidgeCV"),
        ("B1_H1_H4 vs Helper_Stacking_Ridge_OOF", "MT_GBLUP_B1_H1_H4", "Helper_Stacking_Ridge_OOF"),
        ("B1_H1_H3 vs Single_Trait_GBLUP_Full", "MT_GBLUP_B1_H1_H3", "Single_Trait_GBLUP_Full"),
        ("B1_H1_H4 vs B1_H1_H3 (H4 collinearity check)", "MT_GBLUP_B1_H1_H4", "MT_GBLUP_B1_H1_H3"),
        ("B2_FiveTarget vs Single_Trait_GBLUP_Full", "MT_GBLUP_B2_FiveTarget", "Single_Trait_GBLUP_Full"),
        ("B2_FiveTarget vs Single_Trait_RidgeCV", "MT_GBLUP_B2_FiveTarget", "Single_Trait_RidgeCV"),
    ]
    df_con = fast_accession_bootstrap_contrasts(df_merged, contrasts, n_boot=10000, seed=42)
    df_con.to_csv(ART_DIR / "revision_b_mtgblup_contrasts.csv", index=False)

    print("\n=== TABLE S3: REGULARIZED MT-GBLUP SUMMARY ===")
    print(df_s3[["Model", "Primary_Repeat_Pooled_Macro_R2", "T1_Repeat_Pooled_R2", "T2_Repeat_Pooled_R2", "T3_Repeat_Pooled_R2", "T4_Repeat_Pooled_R2", "T5_Repeat_Pooled_R2", "Converged_Solves", "Cond_G_Mean", "Cond_G_Max"]].to_string(index=False))
    print("\n=== ANALYSIS B PAIRED ACCESSION BOOTSTRAP CONTRASTS (B=10,000) ===")
    print(df_con[["Contrast", "Delta_Macro_R2_Primary", "Bootstrap_SE", "CI95_Lower", "CI95_Upper", "Primary_Bootstrap_p_val", "Primary_Holm_p_val"]].to_string(index=False))


if __name__ == "__main__":
    main()
