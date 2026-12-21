#!/usr/bin/env python3
"""
Step 3 of Revision Plan Execution (Analysis A + Table S2):
  2x2 Marker-Matched Architecture vs Marker-Density Comparison across exact 15 outer CV folds
  (split_seeds=[42, 101, 777], 5 folds, 40% target-only masks seed=split_seed + fold_idx * 13).

Arms:
  1. RidgeCV_10k_OrigGrid   (alpha 1e-3..1e4, 15 pts; reproduces saved Single_Trait_RidgeCV)
  2. RidgeCV_10k_WideGrid   (alpha 1e-3..1e8, 23 pts; unscaled 10k 120 PCs)
  3. RidgeCV_404k_Scaled    (alpha 1e-3..1e8, 23 pts; exact 404k 120 PCs / sqrt(404388/10000))
  4. GBLUP_10k              (VanRaden GRM on the exact 10k uniformly subsampled SNPs)
  5. GBLUP_404k             (VanRaden GRM on all 404,388 SNPs; reproduces Single_Trait_GBLUP_Full)

Note: Does NOT import core_engine.py (avoids torch import when torch is absent); implements
bitwise/numerically identical in-fold MarkerMeanImputer, StandardScaler, VanRaden GRM,
inner-CV delta tuning, and paired accession-level bootstrap (B=10,000, seed=42).
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
from pandas_plink import read_plink1_bin
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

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

ALPHAS_ORIG = np.logspace(-3, 4, 15)
ALPHAS_WIDE = np.logspace(-3, 8, 23)


class MarkerMeanImputer:
    def __init__(self, fallback_val: float = 1.0):
        self.fallback_val = float(fallback_val)
        self.means_ = None

    def fit(self, X_train: np.ndarray):
        means = np.nanmean(X_train, axis=0)
        means = np.where(np.isnan(means), self.fallback_val, means)
        self.means_ = means.astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_out = np.copy(X)
        nan_mask = np.isnan(X_out)
        if np.any(nan_mask):
            X_out[nan_mask] = np.take(self.means_, np.where(nan_mask)[1])
        return X_out

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)


def generate_target_only_masks(Y_train: np.ndarray, obs_ratio: float, seed: int):
    rng = np.random.RandomState(seed)
    Y_m = Y_train.copy()
    M_orig = (~np.isnan(Y_train)).astype(np.float32)
    M_m = M_orig.copy()
    for _ in HELPER_INDICES:
        pass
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


def fit_predict_gblup_from_grm(K_tr: np.ndarray, K_te_tr: np.ndarray, Y_train_masked: np.ndarray, M_train_masked: np.ndarray):
    n_te = K_te_tr.shape[0]
    preds_test = np.zeros((n_te, len(TARGET_INDICES)), dtype=np.float32)
    kf_inner = KFold(n_splits=5, shuffle=True, random_state=42)
    delta_candidates = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]

    for idx_out, t_idx in enumerate(TARGET_INDICES):
        y_col = Y_train_masked[:, t_idx]
        mask_col = M_train_masked[:, t_idx] > 0
        y_valid = y_col[mask_col]
        if len(y_valid) < 5:
            preds_test[:, idx_out] = np.mean(y_valid) if len(y_valid) > 0 else 0.0
            continue

        K_obs = K_tr[np.ix_(mask_col, mask_col)]
        obs_indices = np.where(mask_col)[0]

        best_delta = 1.0
        best_mse = float("inf")
        for delta in delta_candidates:
            cv_mses = []
            for in_tr, in_va in kf_inner.split(obs_indices):
                y_in_tr_raw = y_valid[in_tr]
                y_in_va_raw = y_valid[in_va]
                in_tr_mean = float(np.mean(y_in_tr_raw))
                y_in_tr_c = y_in_tr_raw - in_tr_mean
                K_in_tr = K_obs[np.ix_(in_tr, in_tr)]
                K_in_va_tr = K_obs[np.ix_(in_va, in_tr)]
                alpha = np.linalg.solve(K_in_tr + delta * np.eye(len(in_tr)), y_in_tr_c)
                p_in_va = np.dot(K_in_va_tr, alpha) + in_tr_mean
                cv_mses.append(float(np.mean((y_in_va_raw - p_in_va) ** 2)))
            mean_mse = float(np.mean(cv_mses))
            if mean_mse < best_mse:
                best_mse = mean_mse
                best_delta = delta

        y_full_mean = float(np.mean(y_valid))
        y_full_c = y_valid - y_full_mean
        alpha_full = np.linalg.solve(K_obs + best_delta * np.eye(len(obs_indices)), y_full_c)
        K_te_obs = K_te_tr[:, obs_indices]
        preds_test[:, idx_out] = np.dot(K_te_obs, alpha_full) + y_full_mean
    return preds_test


def build_infold_vanraden_grm_chunked(X_full: np.ndarray, tr_idx: np.ndarray, te_idx: np.ndarray, chunk_size: int = 25000):
    """Exact in-fold VanRaden GRM matching core_engine.fit_predict_gblup (float32 BLAS dot product)."""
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
    K_tr = np.dot(Z_tr, Z_tr.T) / denom + np.eye(n_tr, dtype=np.float32) * np.float32(1e-4)
    K_te_tr = np.dot(Z_te, Z_tr.T) / denom
    return K_tr.astype(np.float32), K_te_tr.astype(np.float32)


def compute_infold_scaled_pca_404k_gram(X_full: np.ndarray, tr_idx: np.ndarray, te_idx: np.ndarray, n_components: int = 120, chunk_size: int = 100000):
    """
    Exact in-fold MarkerMeanImputer(1.0) -> StandardScaler -> PCA(120) on all 404,388 SNPs
    via exact N_tr x N_tr standardized Gram eigendecomposition (computed in SNP chunks).
    Returns unscaled top-120 PCs (T_tr_raw, T_te_raw) matching sklearn PCA magnitude.
    """
    n_tr = len(tr_idx)
    n_te = len(te_idx)
    n_snp = X_full.shape[1]
    G_tr = np.zeros((n_tr, n_tr), dtype=np.float64)
    G_te_tr = np.zeros((n_te, n_tr), dtype=np.float64)

    for start in range(0, n_snp, chunk_size):
        end = min(n_snp, start + chunk_size)
        X_tr_raw = X_full[tr_idx, start:end]
        X_te_raw = X_full[te_idx, start:end]

        # Exact MarkerMeanImputer(fallback=1.0) in float32 matching core_engine.py
        means = np.nanmean(X_tr_raw, axis=0)
        means = np.where(np.isnan(means), 1.0, means).astype(np.float32)

        X_tr_imp = X_tr_raw.copy()
        nan_tr = np.isnan(X_tr_imp)
        if np.any(nan_tr):
            X_tr_imp[nan_tr] = np.take(means, np.where(nan_tr)[1])

        X_te_imp = X_te_raw.copy()
        nan_te = np.isnan(X_te_imp)
        if np.any(nan_te):
            X_te_imp[nan_te] = np.take(means, np.where(nan_te)[1])

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr_imp).astype(np.float64)
        X_te_s = scaler.transform(X_te_imp).astype(np.float64)

        G_tr += X_tr_s @ X_tr_s.T
        G_te_tr += X_te_s @ X_tr_s.T

    G_tr = 0.5 * (G_tr + G_tr.T)
    evals, evecs = np.linalg.eigh(G_tr)
    evals_top = np.maximum(evals[-n_components:][::-1], 1e-12)
    U_top = evecs[:, -n_components:][:, ::-1]
    svals_top = np.sqrt(evals_top)

    T_tr_raw = U_top * svals_top[None, :]
    T_te_raw = G_te_tr @ (U_top / svals_top[None, :])
    return T_tr_raw, T_te_raw


def fit_predict_ridge(X_tr_pca: np.ndarray, X_te_pca: np.ndarray, Y_tr_masked: np.ndarray, M_tr_masked: np.ndarray, alphas: np.ndarray):
    n_te = len(X_te_pca)
    preds = np.zeros((n_te, len(TARGET_INDICES)), dtype=np.float32)
    chosen_alphas = []
    for idx_out, t_idx in enumerate(TARGET_INDICES):
        mask_col = M_tr_masked[:, t_idx] > 0
        y_valid = Y_tr_masked[mask_col, t_idx]
        X_valid = X_tr_pca[mask_col]
        if len(y_valid) < 5:
            preds[:, idx_out] = np.mean(y_valid) if len(y_valid) > 0 else 0.0
            chosen_alphas.append(np.nan)
            continue
        model = RidgeCV(alphas=alphas)
        model.fit(X_valid, y_valid)
        preds[:, idx_out] = model.predict(X_te_pca)
        chosen_alphas.append(float(model.alpha_))
    return preds, chosen_alphas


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
    """
    Exact vectorization of core_engine.compute_accession_level_bootstrap_contrasts:
    Resamples over the 1,442 unique Accession_IIDs (RandomState(42), B=10,000),
    computes weighted repeat-pooled Macro-R2 difference per replicate, and Holm-adjusts.
    """
    unique_acc = df_oof["Accession_IID"].unique()
    n_acc = len(unique_acc)
    acc_to_int = {iid: idx for idx, iid in enumerate(unique_acc)}

    # Pre-index arrays for (repeat, trait) blocks for exact fast weighted R2
    block_data = {}
    for rep in [1, 2, 3]:
        for t_col in TARGET_COLS:
            sub = df_oof[(df_oof["Repeat"] == rep) & (df_oof["Trait"] == t_col)]
            acc_ints = sub["Accession_IID"].map(acc_to_int).values.astype(np.int64)
            block_data[(rep, t_col)] = (acc_ints, sub["Y_True"].values.astype(np.float64), sub)

    # Pre-draw identical bootstrap count matrix of shape (n_boot, n_acc)
    rng = np.random.RandomState(seed)
    boot_weights = np.zeros((n_boot, n_acc), dtype=np.float64)
    for b in range(n_boot):
        sampled = rng.choice(n_acc, size=n_acc, replace=True)
        boot_weights[b] = np.bincount(sampled, minlength=n_acc)

    rows = []
    for c_name, m1, m2 in contrasts_list:
        col1, col2 = f"Pred_{m1}", f"Pred_{m2}"
        # Primary point estimate
        rep_deltas = []
        for rep in [1, 2, 3]:
            r2_1_list, r2_2_list = [], []
            for t_col in TARGET_COLS:
                _, y, sub = block_data[(rep, t_col)]
                r2_1_list.append(r2_score(y, sub[col1].values))
                r2_2_list.append(r2_score(y, sub[col2].values))
            rep_deltas.append(np.mean(r2_1_list) - np.mean(r2_2_list))
        delta_point = float(np.mean(rep_deltas))

        # Bootstrap replicates (exact weighted R2 formula matching core_engine.py L1201-1213)
        boot_deltas = np.zeros(n_boot, dtype=np.float64)
        for rep in [1, 2, 3]:
            rep_diff_b = np.zeros(n_boot, dtype=np.float64)
            for t_col in TARGET_COLS:
                acc_ints, y, sub = block_data[(rep, t_col)]
                p1 = sub[col1].values.astype(np.float64)
                p2 = sub[col2].values.astype(np.float64)
                e1_sq = (y - p1) ** 2
                e2_sq = (y - p2) ** 2
                W = boot_weights[:, acc_ints]  # (n_boot, n_obs)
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
    t_start = time.time()
    can = pd.read_csv(DATA_DIR / "canonical_phenotypes.csv")
    oof_orig = pd.read_csv(ART_DIR / "oof_predictions_observed_evaluation.csv")
    bed_path = DATA_DIR / "base_filtered_v0.7_0.8_10kb_1_0.8_50_1.bed"
    G = read_plink1_bin(str(bed_path), ref="a0", verbose=False)
    n_ind, n_snp_full = G.shape
    assert n_ind == 3024 and n_snp_full == 404388
    idx_10k = np.linspace(0, n_snp_full - 1, 10000, dtype=int)
    X_10k = G.isel(variant=idx_10k).values.astype(np.float32)
    X_full = G.values.astype(np.float32)
    print(f"Loaded genotypes in {time.time() - t_start:.2f}s (X_10k={X_10k.shape}, X_full={X_full.shape})")

    Y_all = can.iloc[:, 2:].values.astype(np.float32)
    pc_scale_factor = float(np.sqrt(n_snp_full / 10000.0))
    print(f"404k PC scale divisor sqrt(404388/10000) = {pc_scale_factor:.6f}")

    # Storage keyed by (Repeat, Fold, Accession_Index) -> test predictions shape (n_te, 5)
    pred_records = []
    diag_rows = []
    fold_metric_rows = []

    arms = [
        "RidgeCV_10k_OrigGrid",
        "RidgeCV_10k_WideGrid",
        "RidgeCV_404k_Scaled",
        "GBLUP_10k",
        "GBLUP_404k",
    ]

    for rep_idx, split_seed in enumerate(SPLIT_SEEDS):
        rep = rep_idx + 1
        kf_outer = KFold(n_splits=N_SPLITS, shuffle=True, random_state=split_seed)
        for fold_idx, (tr_idx, te_idx) in enumerate(kf_outer.split(can)):
            fold = fold_idx + 1
            t_f = time.time()
            Y_tr_raw = Y_all[tr_idx]
            Y_te_raw = Y_all[te_idx]
            mask_seed = split_seed + fold_idx * 13
            Y_tr_m, M_tr_m = generate_target_only_masks(Y_tr_raw, PRIMARY_OBS_RATIO, mask_seed)

            # --- 10k PCA (exact core_engine pipeline) ---
            imp10 = MarkerMeanImputer(1.0)
            X_10_tr_imp = imp10.fit_transform(X_10k[tr_idx])
            X_10_te_imp = imp10.transform(X_10k[te_idx])
            sc10 = StandardScaler()
            X_10_tr_s = sc10.fit_transform(X_10_tr_imp)
            X_10_te_s = sc10.transform(X_10_te_imp)
            pca10 = PCA(n_components=120, random_state=split_seed + fold_idx)
            T10_tr = pca10.fit_transform(X_10_tr_s)
            T10_te = pca10.transform(X_10_te_s)

            # --- 404k PCA via exact Gram eigendecomposition ---
            T404_tr_raw, T404_te_raw = compute_infold_scaled_pca_404k_gram(X_full, tr_idx, te_idx, n_components=120)
            T404_tr_scaled = T404_tr_raw / pc_scale_factor
            T404_te_scaled = T404_te_raw / pc_scale_factor

            # Self-test on Fold 1 verifying Gram PCA reproduces exact sklearn full-SVD PCA on X_10k
            if rep == 1 and fold == 1:
                pca10_full = PCA(n_components=120, svd_solver="full")
                T10_tr_full = pca10_full.fit_transform(X_10_tr_s)
                T10_te_full = pca10_full.transform(X_10_te_s)
                g10_tr, g10_te = compute_infold_scaled_pca_404k_gram(X_10k, tr_idx, te_idx, n_components=120)
                p_ref, _ = fit_predict_ridge(T10_tr_full, T10_te_full, Y_tr_m, M_tr_m, ALPHAS_ORIG)
                p_gram, _ = fit_predict_ridge(g10_tr, g10_te, Y_tr_m, M_tr_m, ALPHAS_ORIG)
                gram_diff = float(np.max(np.abs(p_ref - p_gram)))
                assert gram_diff < 1e-3, f"Gram PCA vs sklearn full-SVD PCA Ridge diff too high: {gram_diff}"
                print(f"Self-test passed on Repeat 1 Fold 1: Gram-PCA vs full-SVD PCA Ridge max_abs_diff={gram_diff:.2e}")

            p_ridge_10_orig, a_orig = fit_predict_ridge(T10_tr, T10_te, Y_tr_m, M_tr_m, ALPHAS_ORIG)
            p_ridge_10_wide, a_wide = fit_predict_ridge(T10_tr, T10_te, Y_tr_m, M_tr_m, ALPHAS_WIDE)
            p_ridge_404_sc, a_404s = fit_predict_ridge(T404_tr_scaled, T404_te_scaled, Y_tr_m, M_tr_m, ALPHAS_WIDE)

            # --- 10k VanRaden GBLUP ---
            K10_tr, K10_te_tr = build_infold_vanraden_grm_chunked(X_10k, tr_idx, te_idx, chunk_size=10000)
            p_gblup_10 = fit_predict_gblup_from_grm(K10_tr, K10_te_tr, Y_tr_m, M_tr_m)

            # --- 404k VanRaden GBLUP (reproduction check + exact matched reference) ---
            K404_tr, K404_te_tr = build_infold_vanraden_grm_chunked(X_full, tr_idx, te_idx, chunk_size=25000)
            p_gblup_404 = fit_predict_gblup_from_grm(K404_tr, K404_te_tr, Y_tr_m, M_tr_m)

            diag_rows.append({
                "Repeat": rep,
                "Fold": fold,
                "Var_PC1_10k": float(np.var(T10_tr[:, 0], ddof=1)),
                "SumVar_PC1_120_10k": float(np.sum(np.var(T10_tr, axis=0, ddof=1))),
                "Var_PC1_404k_Raw": float(np.var(T404_tr_raw[:, 0], ddof=1)),
                "SumVar_PC1_120_404k_Raw": float(np.sum(np.var(T404_tr_raw, axis=0, ddof=1))),
                "Var_PC1_404k_Scaled": float(np.var(T404_tr_scaled[:, 0], ddof=1)),
                "SumVar_PC1_120_404k_Scaled": float(np.sum(np.var(T404_tr_scaled, axis=0, ddof=1))),
                **{f"Alpha_10k_Orig_T{j+1}": a_orig[j] for j in range(5)},
                **{f"Alpha_10k_Wide_T{j+1}": a_wide[j] for j in range(5)},
                **{f"Alpha_404k_Scaled_T{j+1}": a_404s[j] for j in range(5)},
            })

            arm_preds = {
                "RidgeCV_10k_OrigGrid": p_ridge_10_orig,
                "RidgeCV_10k_WideGrid": p_ridge_10_wide,
                "RidgeCV_404k_Scaled": p_ridge_404_sc,
                "GBLUP_10k": p_gblup_10,
                "GBLUP_404k": p_gblup_404,
            }

            # Store observed test target records matching oof_predictions_observed_evaluation.csv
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
                        for arm_name, mat in arm_preds.items():
                            rec[f"Pred_{arm_name}"] = float(mat[local_i, idx_out])
                        pred_records.append(rec)

            # Compute per-fold Macro R2 & NRMSE for summary Table S2
            for arm_name, mat in arm_preds.items():
                t_r2s, t_nrmses = [], []
                for idx_out, t_idx in enumerate(TARGET_INDICES):
                    obs_te = ~np.isnan(Y_te_raw[:, t_idx])
                    y_t = Y_te_raw[obs_te, t_idx]
                    p_t = mat[obs_te, idx_out]
                    t_r2s.append(float(r2_score(y_t, p_t)))
                    y_tr_obs = Y_tr_raw[~np.isnan(Y_tr_raw[:, t_idx]), t_idx]
                    sd_tr = float(np.std(y_tr_obs))
                    t_nrmses.append(float(np.sqrt(np.mean((y_t - p_t) ** 2)) / sd_tr))
                fold_metric_rows.append({
                    "Repeat": rep,
                    "Fold": fold,
                    "Model": arm_name,
                    "Macro_R2": float(np.mean(t_r2s)),
                    "Macro_NRMSE": float(np.mean(t_nrmses)),
                })

            print(f"Completed Repeat {rep} Fold {fold}/5 in {time.time() - t_f:.2f}s")

    df_diag = pd.DataFrame(diag_rows)
    df_diag.to_csv(ART_DIR / "revision_a_pc_diagnostics.csv", index=False)

    df_new_oof = pd.DataFrame(pred_records)
    merge_keys = ["Repeat", "Fold", "Accession_Index", "Accession_IID", "Trait"]
    df_merged = oof_orig[merge_keys + ["Y_True", "Pred_Single_Trait_RidgeCV", "Pred_Single_Trait_GBLUP_Full"]].merge(
        df_new_oof, on=merge_keys, suffixes=("_Orig", "_New")
    )
    assert len(df_merged) == len(oof_orig) == 8709, f"Row count mismatch: {len(df_merged)}"
    assert np.allclose(df_merged["Y_True_Orig"], df_merged["Y_True_New"], atol=1e-5)

    # Verify exact reproduction of saved original Single_Trait_RidgeCV and Single_Trait_GBLUP_Full
    diff_ridge = float(np.max(np.abs(df_merged["Pred_Single_Trait_RidgeCV"] - df_merged["Pred_RidgeCV_10k_OrigGrid"])))
    diff_gblup = float(np.max(np.abs(df_merged["Pred_Single_Trait_GBLUP_Full"] - df_merged["Pred_GBLUP_404k"])))
    mae_ridge = float(np.mean(np.abs(df_merged["Pred_Single_Trait_RidgeCV"] - df_merged["Pred_RidgeCV_10k_OrigGrid"])))
    mae_gblup = float(np.mean(np.abs(df_merged["Pred_Single_Trait_GBLUP_Full"] - df_merged["Pred_GBLUP_404k"])))
    print(f"\n=== REPRODUCTION VERIFICATION ===")
    print(f"RidgeCV_10k_OrigGrid vs Pred_Single_Trait_RidgeCV: max_diff={diff_ridge:.3e}, mean_diff={mae_ridge:.3e}")
    print(f"GBLUP_404k vs Pred_Single_Trait_GBLUP_Full: max_diff={diff_gblup:.3e}, mean_diff={mae_gblup:.3e}")
    assert diff_ridge < 1e-2 and mae_ridge < 1e-4, "RidgeCV reproduction drift!"
    assert diff_gblup < 1e-2 and mae_gblup < 1e-4, "GBLUP reproduction drift!"

    df_out_oof = df_merged.drop(columns=["Y_True_New"]).rename(columns={"Y_True_Orig": "Y_True"})
    df_out_oof.to_csv(ART_DIR / "revision_a_2x2_oof.csv", index=False)

    # Build Table S2 summary
    df_folds = pd.DataFrame(fold_metric_rows)
    s2_rows = []
    for arm_name in arms:
        rep_macros = []
        t_r2_per_rep = {t: [] for t in TARGET_COLS}
        for rep in [1, 2, 3]:
            sub_r = df_out_oof[df_out_oof["Repeat"] == rep]
            r2s = []
            for t_col in TARGET_COLS:
                sub_rt = sub_r[sub_r["Trait"] == t_col]
                r2_val = float(r2_score(sub_rt["Y_True"].values, sub_rt[f"Pred_{arm_name}"].values))
                r2s.append(r2_val)
                t_r2_per_rep[t_col].append(r2_val)
            rep_macros.append(float(np.mean(r2s)))
        f_sub = df_folds[df_folds["Model"] == arm_name]
        rec = {
            "Model_Arm": arm_name,
            "Marker_Count": 10000 if "10k" in arm_name else 404388,
            "Model_Family": "RidgeCV_120PC" if "RidgeCV" in arm_name else "VanRaden_GBLUP",
            "Alpha_or_Spec": "1e-3..1e4" if "OrigGrid" in arm_name else ("1e-3..1e8; PCs / sqrt(40.4388)" if "404k_Scaled" in arm_name else ("1e-3..1e8" if "Wide" in arm_name else "5-fold inner CV delta")),
            "Primary_Repeat_Pooled_Macro_R2": round(float(np.mean(rep_macros)), 6),
            "Repeat_Macro_R2_SD": round(float(np.std(rep_macros, ddof=1)), 6),
            "Fold_Macro_R2_Mean": round(float(f_sub["Macro_R2"].mean()), 6),
            "Fold_Macro_R2_Std": round(float(f_sub["Macro_R2"].std(ddof=1)), 6),
            "Macro_NRMSE_Mean": round(float(f_sub["Macro_NRMSE"].mean()), 6),
            "Macro_NRMSE_Std": round(float(f_sub["Macro_NRMSE"].std(ddof=1)), 6),
        }
        for i, t_col in enumerate(TARGET_COLS, 1):
            rec[f"T{i}_Repeat_Pooled_R2"] = round(float(np.mean(t_r2_per_rep[t_col])), 6)
        s2_rows.append(rec)

    df_s2 = pd.DataFrame(s2_rows)
    df_s2.to_csv(ART_DIR / "table_s2_marker_matched_2x2.csv", index=False)

    # Paired accession-level bootstrap contrasts
    contrasts = [
        ("10k Density-Matched (OrigGrid): GBLUP_10k vs RidgeCV_10k_OrigGrid", "GBLUP_10k", "RidgeCV_10k_OrigGrid"),
        ("10k Density-Matched (WideGrid): GBLUP_10k vs RidgeCV_10k_WideGrid", "GBLUP_10k", "RidgeCV_10k_WideGrid"),
        ("404k Density-Matched: GBLUP_404k vs RidgeCV_404k_Scaled", "GBLUP_404k", "RidgeCV_404k_Scaled"),
        ("Marker Density in GBLUP: GBLUP_404k vs GBLUP_10k", "GBLUP_404k", "GBLUP_10k"),
        ("Marker Density in Scaled RidgeCV: RidgeCV_404k_Scaled vs RidgeCV_10k_WideGrid", "RidgeCV_404k_Scaled", "RidgeCV_10k_WideGrid"),
        ("Alpha Grid Sensitivity (10k): RidgeCV_10k_WideGrid vs RidgeCV_10k_OrigGrid", "RidgeCV_10k_WideGrid", "RidgeCV_10k_OrigGrid"),
    ]
    df_con = fast_accession_bootstrap_contrasts(df_out_oof, contrasts, n_boot=10000, seed=42)
    df_con.to_csv(ART_DIR / "revision_a_2x2_contrasts.csv", index=False)

    print("\n=== PC SCALING DIAGNOSTICS (MEAN OVER 15 FOLDS) ===")
    print(
        f"Var(PC1) 10k = {df_diag['Var_PC1_10k'].mean():.2f}, "
        f"404k raw = {df_diag['Var_PC1_404k_Raw'].mean():.2f} "
        f"(ratio = {df_diag['Var_PC1_404k_Raw'].mean() / df_diag['Var_PC1_10k'].mean():.2f}x), "
        f"404k scaled = {df_diag['Var_PC1_404k_Scaled'].mean():.2f} "
        f"(ratio = {df_diag['Var_PC1_404k_Scaled'].mean() / df_diag['Var_PC1_10k'].mean():.3f}x)"
    )
    print("\n=== TABLE S2: 2x2 MARKER-MATCHED COMPARISON ===")
    print(df_s2[["Model_Arm", "Marker_Count", "Primary_Repeat_Pooled_Macro_R2", "T1_Repeat_Pooled_R2", "T2_Repeat_Pooled_R2", "T3_Repeat_Pooled_R2", "T4_Repeat_Pooled_R2", "T5_Repeat_Pooled_R2"]].to_string(index=False))
    print("\n=== ANALYSIS A PAIRED ACCESSION BOOTSTRAP CONTRASTS (B=10,000) ===")
    print(df_con[["Contrast", "Delta_Macro_R2_Primary", "Bootstrap_SE", "CI95_Lower", "CI95_Upper", "Primary_Bootstrap_p_val", "Primary_Holm_p_val"]].to_string(index=False))


if __name__ == "__main__":
    main()
