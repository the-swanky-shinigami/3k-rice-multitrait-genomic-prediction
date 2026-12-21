#!/usr/bin/env python3
"""
Step 2 of Revision Plan Execution (Analysis C1 + Table S4):
  - Exact single-component GREML using the full 404,388-marker VanRaden GRM
  - Evaluates T1-T5 and H1-H4 with:
      (1) Intercept-only fixed effects
      (2) Intercept + top 5 full-GRM PCs fixed effects
  - Reports h2_SNP +- SE (exact Fisher information / profile second derivative),
    95% profile-likelihood confidence intervals, LRT p-value vs h2=0,
    plus cohort N, h_SNP = sqrt(h2_SNP), Pearson r(y, g_hat), inferred genetic
    selection accuracy r(g, g_hat) = r(y, g_hat) / sqrt(h2_SNP), and favorable-tail
    20% observed shifts joined from Analysis C2.
"""

import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
from pandas_plink import read_plink1_bin
from scipy import linalg, optimize, stats

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ART_DIR = BASE_DIR / "artifacts"
LOCAL_CACHE_PATH = BASE_DIR / "scratch" / "vanraden_404k_raw.npy"

ALL_STUDY_TRAITS = [
    ("T1", "T1_Drought_Resistance_Grade"),
    ("T2", "T2_Heat_Survival_Rate"),
    ("T3", "T3_Heat_Leaf_Score"),
    ("T4", "T4_Sheath_Blight_Lesion_Height"),
    ("T5", "T5_Sheath_Blight_Relative_Lesion_Height"),
    ("H1", "H1_Thousand_Grain_Weight"),
    ("H2", "H2_Grain_Length"),
    ("H3", "H3_Grain_Width"),
    ("H4", "H4_Grain_Length_Width_Ratio"),
]


def load_or_compute_full_grm(use_local_cache: bool = False) -> np.ndarray:
    if use_local_cache and LOCAL_CACHE_PATH.exists():
        K = np.load(LOCAL_CACHE_PATH)
        if K.shape == (3024, 3024):
            print(f"Loaded local cached 404k VanRaden GRM: {K.shape}")
            return K

    bed_path = DATA_DIR / "base_filtered_v0.7_0.8_10kb_1_0.8_50_1.bed"
    t0 = time.time()
    G = read_plink1_bin(str(bed_path), ref="a0", verbose=False)
    n_ind, n_snp = G.shape
    print(f"Loaded PLINK bed shape: ({n_ind}, {n_snp}) in {time.time() - t0:.2f}s")

    # Compute exact VanRaden GRM in chunks matching core_engine.build_vanraden_grm
    # p = clip(nanmean(X, axis=0) / 2.0, 0.005, 0.995)
    # Z = nan_to_num(X - 2*p, nan=0.0)
    # K = (Z @ Z.T) / max(1.0, 2.0 * sum(p * (1 - p)))
    K_accum = np.zeros((n_ind, n_ind), dtype=np.float64)
    denom_sum = 0.0
    chunk = 20000
    t1 = time.time()
    for start in range(0, n_snp, chunk):
        end = min(n_snp, start + chunk)
        Xc = G.isel(variant=slice(start, end)).values.astype(np.float64)
        p = np.clip(np.nanmean(Xc, axis=0) / 2.0, 0.005, 0.995)
        denom_sum += float(np.sum(p * (1.0 - p)))
        Zc = np.nan_to_num(Xc - 2.0 * p[None, :], nan=0.0)
        K_accum += Zc @ Zc.T
    denom = max(1.0, 2.0 * denom_sum)
    K = K_accum / denom
    K = 0.5 * (K + K.T)
    if use_local_cache:
        LOCAL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.save(LOCAL_CACHE_PATH, K)
        print(f"Computed & cached 404k VanRaden GRM to {LOCAL_CACHE_PATH} in {time.time() - t1:.2f}s (diag mean={np.diag(K).mean():.4f})")
    else:
        print(f"Computed 404k VanRaden GRM in memory in {time.time() - t1:.2f}s (diag mean={np.diag(K).mean():.4f})")
    return K


def exact_reml_1comp(y: np.ndarray, K_sub: np.ndarray, X: np.ndarray, verify_direct: bool = False):
    """
    Exact REML via Patterson-Thompson orthogonal complement Q_perp of X.
    Returns dict with h2, se_h2, ci95_low, ci95_high, sigma_g2, sigma_e2, lrt, pval.
    """
    n, q = X.shape
    df = n - q

    # Orthonormal basis Q_perp (n x (n - q)) orthogonal to columns of X
    # Full QR of X gives Q_full (n x n); columns q: span col(X)^perp
    Q_full, _ = np.linalg.qr(X, mode="complete")
    Q_perp = Q_full[:, q:]

    K_perp = Q_perp.T @ K_sub @ Q_perp
    K_perp = 0.5 * (K_perp + K_perp.T)
    d, U = np.linalg.eigh(K_perp)
    # Clip tiny numerical negatives
    d = np.maximum(d, 0.0)
    z = U.T @ (Q_perp.T @ y)
    z2 = z ** 2

    def reml_ll(h2: float) -> float:
        w = h2 * d + (1.0 - h2)
        if np.any(w <= 1e-15):
            return -1e30
        sigma2_hat = float(np.sum(z2 / w) / df)
        if sigma2_hat <= 1e-20:
            return -1e30
        return -0.5 * (df * np.log(sigma2_hat) + float(np.sum(np.log(w))) + df)

    if verify_direct:
        # Cross-check log-likelihood difference between h2=0.4 and h2=0.0 against explicit full matrix form
        def direct_ll(h2: float) -> float:
            V = h2 * K_sub + (1.0 - h2) * np.eye(n)
            L = np.linalg.cholesky(V)
            logdet_V = 2.0 * float(np.sum(np.log(np.diag(L))))
            Vinv_X = linalg.cho_solve((L, True), X)
            XtVinvX = X.T @ Vinv_X
            _, logdet_XtVinvX = np.linalg.slogdet(XtVinvX)
            Vinv_y = linalg.cho_solve((L, True), y)
            beta = np.linalg.solve(XtVinvX, X.T @ Vinv_y)
            r = y - X @ beta
            Vinv_r = linalg.cho_solve((L, True), r)
            yPy = float(r @ Vinv_r)
            sigma2 = yPy / df
            return -0.5 * (logdet_V + logdet_XtVinvX + df * np.log(sigma2) + df)

        diff_eig = reml_ll(0.4) - reml_ll(0.0)
        diff_dir = direct_ll(0.4) - direct_ll(0.0)
        assert abs(diff_eig - diff_dir) < 1e-8, f"REML eig vs direct mismatch: {abs(diff_eig - diff_dir)}"

    # Fine grid search + Brent optimization to guarantee global optimum in [0, 0.9999]
    grid = np.linspace(0.0, 0.999, 200)
    vals = [reml_ll(h) for h in grid]
    best_idx = int(np.argmax(vals))
    lo = grid[max(0, best_idx - 2)]
    hi = grid[min(len(grid) - 1, best_idx + 2)]
    res = optimize.minimize_scalar(lambda h: -reml_ll(h), bounds=(lo, hi), method="bounded", options={"xatol": 1e-9})
    h2_hat = float(res.x)
    ll_hat = float(-res.fun)
    if reml_ll(0.0) > ll_hat:
        h2_hat = 0.0
        ll_hat = reml_ll(0.0)

    ll_0 = reml_ll(0.0)
    lrt = max(0.0, 2.0 * (ll_hat - ll_0))
    # One-sided mixture (0.5 * chi2(0) + 0.5 * chi2(1)) for variance component >= 0
    pval_mix = 0.5 if lrt <= 0.0 else float(0.5 * stats.chi2.sf(lrt, df=1))

    # Observed Fisher information for h2 via analytical d2(reml_ll)/d(h2)^2
    # Also verify with observed 2x2 AI matrix / delta method
    def sigma2_of(h2: float) -> float:
        w = h2 * d + (1.0 - h2)
        return float(np.sum(z2 / w) / df)

    w_hat = h2_hat * d + (1.0 - h2_hat)
    s2_hat = float(np.sum(z2 / w_hat) / df)
    sigma_g2 = h2_hat * s2_hat
    sigma_e2 = (1.0 - h2_hat) * s2_hat

    # 2x2 exact observed REML Hessian w.r.t. (sigma_g2, sigma_e2) for variance components:
    # d2 ell / d(theta_j d theta_k) where V_perp = sigma_g2 D + sigma_e2 I
    # E_inf / Observed Info via explicit centered finite differences on (sigma_g2, sigma_e2) AND 1D profile curvature
    eps = 1e-4
    h_lo = max(1e-5, h2_hat - eps)
    h_hi = min(0.9998, h2_hat + eps)
    # Profile log-likelihood second derivative: I_prof = - d2 ell_prof / d h2^2
    if 0.001 < h2_hat < 0.998:
        d2_ll = (reml_ll(h2_hat + eps) - 2.0 * ll_hat + reml_ll(h2_hat - eps)) / (eps ** 2)
        se_prof = float(1.0 / np.sqrt(max(1e-12, -d2_ll)))
    else:
        # One-sided step if near boundary
        d2_ll = (reml_ll(min(0.9998, h2_hat + 2 * eps)) - 2.0 * reml_ll(h2_hat + eps) + reml_ll(h2_hat)) / (eps ** 2)
        se_prof = float(1.0 / np.sqrt(max(1e-12, -d2_ll)))

    # 2x2 analytical Fisher/Average Information Matrix for (sg2, se2) -> delta method SE(h2)
    denom_v = np.maximum(1e-12, sigma_g2 * d + sigma_e2)
    # Expected (Fisher) Information for REML: 0.5 * tr(P dV_j P dV_k) = 0.5 * sum(d_i^a / denom_v_i^2)
    I_gg = 0.5 * float(np.sum((d ** 2) / (denom_v ** 2)))
    I_ge = 0.5 * float(np.sum(d / (denom_v ** 2)))
    I_ee = 0.5 * float(np.sum(1.0 / (denom_v ** 2)))
    Info = np.array([[I_gg, I_ge], [I_ge, I_ee]])
    Cov_vc = np.linalg.inv(Info)
    grad_h2 = np.array([sigma_e2 / (s2_hat ** 2), -sigma_g2 / (s2_hat ** 2)])
    se_fisher = float(np.sqrt(max(0.0, float(grad_h2 @ Cov_vc @ grad_h2))))

    # 95% profile-likelihood confidence interval: ll(h2) >= ll_hat - 0.5 * chi2.ppf(0.95, 1)
    cutoff = ll_hat - 0.5 * float(stats.chi2.ppf(0.95, df=1))
    if reml_ll(0.0) >= cutoff:
        ci_low = 0.0
    else:
        ci_low = float(optimize.brentq(lambda h: reml_ll(h) - cutoff, 0.0, h2_hat))
    if reml_ll(0.9995) >= cutoff:
        ci_high = 0.9995
    else:
        ci_high = float(optimize.brentq(lambda h: reml_ll(h) - cutoff, h2_hat, 0.9995))

    return {
        "N": n,
        "q_FixedEff": q,
        "h2_SNP": h2_hat,
        "SE_Profile": se_prof,
        "SE_Fisher": se_fisher,
        "CI95_Prof_Lower": ci_low,
        "CI95_Prof_Upper": ci_high,
        "Sigma_g2": sigma_g2,
        "Sigma_e2": sigma_e2,
        "REML_LL_hat": ll_hat,
        "REML_LL_null": ll_0,
        "LRT": lrt,
        "LRT_p_value": pval_mix,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-grm", action="store_true", help="Optionally cache 404k GRM in local scratch/")
    args = parser.parse_args()
    K_full = load_or_compute_full_grm(use_local_cache=args.cache_grm)
    can = pd.read_csv(DATA_DIR / "canonical_phenotypes.csv")
    c2_df = pd.read_csv(ART_DIR / "revision_selection_accuracy_oof.csv")

    # Compute top 5 PCs of full 3024 x 3024 VanRaden GRM
    evals_k, evecs_k = np.linalg.eigh(K_full)
    # Top 5 eigenvectors descending
    pcs5_full = evecs_k[:, -5:][:, ::-1]

    greml_rows = []
    for idx, (code, col) in enumerate(ALL_STUDY_TRAITS):
        mask = can[col].notna().values
        obs_idx = np.where(mask)[0]
        y = can.loc[mask, col].values.astype(np.float64)
        K_sub = K_full[np.ix_(obs_idx, obs_idx)]

        # Arm 1: Intercept only
        X_int = np.ones((len(obs_idx), 1), dtype=np.float64)
        res_int = exact_reml_1comp(y, K_sub, X_int, verify_direct=(idx == 0))

        # Arm 2: Intercept + top 5 full-GRM PCs
        X_pc5 = np.column_stack([X_int, pcs5_full[obs_idx, :]])
        res_pc5 = exact_reml_1comp(y, K_sub, X_pc5, verify_direct=(idx == 0))

        for spec, res in [("Intercept_Only", res_int), ("Intercept_Plus_5PCs", res_pc5)]:
            greml_rows.append({
                "Trait_Code": code,
                "Trait": col,
                "Fixed_Effects": spec,
                "N_Observed": res["N"],
                "q_FixedEff": res["q_FixedEff"],
                "h2_SNP": round(res["h2_SNP"], 4),
                "SE_Profile": round(res["SE_Profile"], 4),
                "SE_Fisher": round(res["SE_Fisher"], 4),
                "CI95_Prof_Lower": round(res["CI95_Prof_Lower"], 4),
                "CI95_Prof_Upper": round(res["CI95_Prof_Upper"], 4),
                "Sigma_g2": round(res["Sigma_g2"], 6),
                "Sigma_e2": round(res["Sigma_e2"], 6),
                "LRT": round(res["LRT"], 3),
                "LRT_p_value": res["LRT_p_value"],
            })

    df_greml = pd.DataFrame(greml_rows)
    df_greml.to_csv(ART_DIR / "revision_greml_heritability.csv", index=False)

    # Build Table S4 combining T1-T5 GREML (both intercept-only & +5PCs) with OOF selection metrics
    # Primary model reported alongside in Table S4: Single_Trait_RidgeCV, Single_Trait_GBLUP_Full, Helper_Stacking_Ridge_OOF
    df_int = df_greml[(df_greml["Fixed_Effects"] == "Intercept_Only") & (df_greml["Trait_Code"].str.startswith("T"))].copy()
    df_pc5 = df_greml[(df_greml["Fixed_Effects"] == "Intercept_Plus_5PCs") & (df_greml["Trait_Code"].str.startswith("T"))].copy()

    # Main Table S4 rows: one row per target T1-T5 (and H1-H4 rows below without OOF target metrics)
    s4_rows = []
    for code, col in ALL_STUDY_TRAITS:
        r_int = df_greml[(df_greml["Trait_Code"] == code) & (df_greml["Fixed_Effects"] == "Intercept_Only")].iloc[0]
        r_pc5 = df_greml[(df_greml["Trait_Code"] == code) & (df_greml["Fixed_Effects"] == "Intercept_Plus_5PCs")].iloc[0]
        h_int = float(np.sqrt(r_int["h2_SNP"])) if r_int["h2_SNP"] > 0 else np.nan
        h_pc5 = float(np.sqrt(r_pc5["h2_SNP"])) if r_pc5["h2_SNP"] > 0 else np.nan

        rec = {
            "Trait_Code": code,
            "Trait": col,
            "N_Observed": int(r_int["N_Observed"]),
            "h2_SNP_NoPC": r_int["h2_SNP"],
            "h2_SE_NoPC": r_int["SE_Profile"],
            "h2_SE_Fisher_NoPC": r_int["SE_Fisher"],
            "h2_CI95_NoPC": f"[{r_int['CI95_Prof_Lower']:.3f}, {r_int['CI95_Prof_Upper']:.3f}]",
            "LRT_p_NoPC": f"{r_int['LRT_p_value']:.2e}",
            "h2_SNP_5PC": r_pc5["h2_SNP"],
            "h2_SE_5PC": r_pc5["SE_Profile"],
            "h2_SE_Fisher_5PC": r_pc5["SE_Fisher"],
            "h2_CI95_5PC": f"[{r_pc5['CI95_Prof_Lower']:.3f}, {r_pc5['CI95_Prof_Upper']:.3f}]",
            "LRT_p_5PC": f"{r_pc5['LRT_p_value']:.2e}",
            "h_SNP_NoPC": round(h_int, 4) if np.isfinite(h_int) else np.nan,
            "h_SNP_5PC": round(h_pc5, 4) if np.isfinite(h_pc5) else np.nan,
        }

        if code.startswith("T"):
            c2_ridge = c2_df[(c2_df["Trait_Code"] == code) & (c2_df["Model"] == "Single_Trait_RidgeCV")].iloc[0]
            c2_gblup = c2_df[(c2_df["Trait_Code"] == code) & (c2_df["Model"] == "Single_Trait_GBLUP_Full")].iloc[0]
            c2_mtl = c2_df[(c2_df["Trait_Code"] == code) & (c2_df["Model"] == "Uncertainty_Weighted_MTL")].iloc[0]

            rec["Favorable_Direction"] = c2_ridge["Favorable_Direction"]
            rec["RidgeCV_Repeat_Pooled_R2"] = c2_ridge["Repeat_Pooled_R2"]
            rec["RidgeCV_Pearson_r"] = c2_ridge["Pearson_r_Mean3Rep"]
            rec["RidgeCV_r_g_ghat_NoPC"] = round(float(c2_ridge["Pearson_r_Mean3Rep"]) / h_int, 4)
            rec["RidgeCV_r_g_ghat_5PC"] = round(float(c2_ridge["Pearson_r_Mean3Rep"]) / h_pc5, 4)
            rec["RidgeCV_Fav20_Shift_Native"] = c2_ridge["Fav20_Raw_Delta"]
            rec["RidgeCV_Fav20_Gain_SD"] = c2_ridge["Fav20_Gain_SD"]
            rec["RidgeCV_Fav20_Gain_Pct"] = c2_ridge["Fav20_Gain_Pct"]

            rec["GBLUP_Repeat_Pooled_R2"] = c2_gblup["Repeat_Pooled_R2"]
            rec["GBLUP_Pearson_r"] = c2_gblup["Pearson_r_Mean3Rep"]
            rec["GBLUP_r_g_ghat_NoPC"] = round(float(c2_gblup["Pearson_r_Mean3Rep"]) / h_int, 4)
            rec["GBLUP_r_g_ghat_5PC"] = round(float(c2_gblup["Pearson_r_Mean3Rep"]) / h_pc5, 4)
            rec["GBLUP_Fav20_Shift_Native"] = c2_gblup["Fav20_Raw_Delta"]
            rec["GBLUP_Fav20_Gain_SD"] = c2_gblup["Fav20_Gain_SD"]
            rec["GBLUP_Fav20_Gain_Pct"] = c2_gblup["Fav20_Gain_Pct"]

            rec["MTL_Uncert_Pearson_r"] = c2_mtl["Pearson_r_Mean3Rep"]
            rec["MTL_Uncert_r_g_ghat_NoPC"] = round(float(c2_mtl["Pearson_r_Mean3Rep"]) / h_int, 4)
            rec["MTL_Uncert_Fav20_Gain_SD"] = c2_mtl["Fav20_Gain_SD"]
            rec["MTL_Uncert_Fav20_Gain_Pct"] = c2_mtl["Fav20_Gain_Pct"]
        else:
            rec["Favorable_Direction"] = "helper"

        s4_rows.append(rec)

    df_s4 = pd.DataFrame(s4_rows)
    df_s4.to_csv(ART_DIR / "table_s4_heritability_selection.csv", index=False)

    print("\n=== GREML SNP-HERITABILITY (ALL 9 TRAITS) ===")
    print(
        df_s4[[
            "Trait_Code", "N_Observed",
            "h2_SNP_NoPC", "h2_SE_NoPC", "h2_SE_Fisher_NoPC", "LRT_p_NoPC",
            "h2_SNP_5PC", "h2_SE_5PC", "LRT_p_5PC"
        ]].to_string(index=False)
    )
    print("\n=== TABLE S4 TARGET SELECTION ACCURACY (T1-T5) ===")
    print(
        df_s4[df_s4["Trait_Code"].str.startswith("T")][[
            "Trait_Code", "h2_SNP_NoPC", "h2_SNP_5PC",
            "RidgeCV_Pearson_r", "RidgeCV_r_g_ghat_NoPC", "RidgeCV_r_g_ghat_5PC",
            "RidgeCV_Fav20_Gain_SD", "RidgeCV_Fav20_Gain_Pct",
            "GBLUP_Pearson_r", "GBLUP_r_g_ghat_NoPC", "GBLUP_Fav20_Gain_SD", "GBLUP_Fav20_Gain_Pct"
        ]].to_string(index=False)
    )


if __name__ == "__main__":
    main()
