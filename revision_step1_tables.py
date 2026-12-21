#!/usr/bin/env python3
"""
Step 1 of Revision Plan Execution:
  - Table S1: Screen of all 87 non-study traits (72 continuous + 15 categorical)
  - Table S5: Per-cluster R2 and NRMSE across all 9 benchmark models
  - Analysis C2: Repeat-pooled selection accuracy r(y, g_hat) and favorable-tail 20% shifts
All outputs are written strictly as new revision_* / table_s* artifacts so original
provenance-manifest deliverables remain untouched.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ART_DIR = BASE_DIR / "artifacts"
PARENT_DIR = BASE_DIR.parent

CANONICAL_STUDY_COLS_RAW = [
    "1_s2_0_S2590346225001312_mmc3__Thousand_grain_weight__Thousand_grain_weight",
    "1_s2_0_S2590346225001312_mmc4__Grain_length__Grain_length",
    "1_s2_0_S2590346225001312_mmc4__Grain_width__Grain_width",
    "1_s2_0_S2590346225001312_mmc4__Ratio_of_grain_length_to_grain__Ratio_of_grain_length_to_grain_width",
    "1_s2_0_S2590346225001312_mmc5__Drought_tolerance__Drought_resistance_grade",
    "1_s2_0_S2590346225001312_mmc5__Heat_tolerance__Survival_rate",
    "1_s2_0_S2590346225001312_mmc5__Heat_tolerance__Leaf_score_of_heat_tolerance",
    "1_s2_0_S2590346225001312_mmc6__Sheath_blight__Lesion_height",
    "1_s2_0_S2590346225001312_mmc6__Sheath_blight__Relative_lesion_height",
]

TARGETS = [
    ("T1", "T1_Drought_Resistance_Grade", "lower"),
    ("T2", "T2_Heat_Survival_Rate", "higher"),
    ("T3", "T3_Heat_Leaf_Score", "lower"),
    ("T4", "T4_Sheath_Blight_Lesion_Height", "lower"),
    ("T5", "T5_Sheath_Blight_Relative_Lesion_Height", "lower"),
]

MODEL_PRED_COLS = [
    ("Helper_Stacking_Ridge_OOF", "Pred_Helper_Stacking_Ridge_OOF"),
    ("Single_Trait_RidgeCV", "Pred_Single_Trait_RidgeCV"),
    ("Single_Trait_GBLUP_Full", "Pred_Single_Trait_GBLUP_Full"),
    ("Uncertainty_Weighted_MTL", "Pred_Uncertainty_Weighted_MTL"),
    ("Standardized_MTL", "Pred_Standardized_MTL"),
    ("CVaR_MTL", "Pred_CVaR_MTL"),
    ("Group_DRO_MTL", "Pred_Group_DRO_MTL"),
    ("Naive_MTL", "Pred_Naive_MTL"),
    ("Training_Mean", "Pred_Training_Mean"),
]


def parse_raw_trait_name(col_name: str):
    parts = col_name.split("__")
    sheet = parts[0].split("_")[-1] if "_" in parts[0] else parts[0]
    cat = parts[1] if len(parts) > 1 else ""
    trait = parts[2] if len(parts) > 2 else col_name
    return sheet, cat, trait


def build_table_s1():
    pheno_path = DATA_DIR / "base_filtered_v0.7_0.8_10kb_1_0.8_50_1_consolidated_phenotypes.csv"
    tt_path = PARENT_DIR / "base_filtered_v0.7_0.8_10kb_1_0.8_50_1_report_trait_types.csv"
    can_path = DATA_DIR / "canonical_phenotypes.csv"

    pheno = pd.read_csv(pheno_path)
    tt = pd.read_csv(tt_path)
    can = pd.read_csv(can_path)

    if len(pheno) != 3024 or len(can) != 3024:
        raise ValueError(f"Expected 3024 rows, got pheno={len(pheno)}, can={len(can)}")
    if not (pheno["IID"].astype(str).values == can["IID"].astype(str).values).all():
        raise ValueError("FID/IID alignment mismatch between consolidated_phenotypes and canonical_phenotypes")

    type_map = dict(zip(tt["phenotype"], tt["trait_type"]))
    all_raw_cols = list(pheno.columns[2:])
    non_study_cols = [c for c in all_raw_cols if c not in CANONICAL_STUDY_COLS_RAW]
    assert len(non_study_cols) == 87, f"Expected 87 non-study traits, got {len(non_study_cols)}"

    rows = []
    for col in non_study_cols:
        trait_type = type_map[col]
        sheet, cat, clean_name = parse_raw_trait_name(col)
        s = pheno[col]
        n_obs = int(s.notna().sum())
        cov_pct = 100.0 * n_obs / len(pheno)
        n_uniq = int(s.dropna().nunique())

        rec = {
            "Raw_Column_Name": col,
            "Source_Sheet": sheet,
            "Trait_Category": cat,
            "Trait_Name": clean_name,
            "Trait_Type": trait_type,
            "N_Observed": n_obs,
            "Coverage_Pct": round(cov_pct, 2),
            "N_Unique_Values": n_uniq,
        }

        if trait_type == "categorical_numeric":
            vc = s.dropna().value_counts().sort_index()
            vc_str = "; ".join(
                f"{int(k) if float(k).is_integer() else k}:{int(v)}" for k, v in vc.items()
            )
            rec["Category_Value_Counts"] = vc_str
            rec["Best_Target"] = ""
            rec["Max_Abs_r_Target"] = np.nan
            rec["Overlap_N_Best_Target"] = np.nan
            for short_t, _, _ in TARGETS:
                rec[f"r_{short_t}"] = np.nan
                rec[f"Overlap_{short_t}"] = np.nan
        else:
            rec["Category_Value_Counts"] = ""
            best_t = ""
            best_abs_r = -1.0
            best_ov = 0
            for short_t, full_t, _ in TARGETS:
                mask = s.notna() & can[full_t].notna()
                ov = int(mask.sum())
                rec[f"Overlap_{short_t}"] = ov
                if ov >= 10 and s[mask].nunique() > 1 and can.loc[mask, full_t].nunique() > 1:
                    r_val, _ = stats.pearsonr(s[mask].values, can.loc[mask, full_t].values)
                    rec[f"r_{short_t}"] = round(float(r_val), 4)
                    if abs(r_val) > best_abs_r:
                        best_abs_r = abs(r_val)
                        best_t = short_t
                        best_ov = ov
                else:
                    rec[f"r_{short_t}"] = np.nan
            rec["Best_Target"] = best_t
            rec["Max_Abs_r_Target"] = round(float(best_abs_r), 4) if best_abs_r >= 0 else np.nan
            rec["Overlap_N_Best_Target"] = best_ov if best_abs_r >= 0 else np.nan

        rows.append(rec)

    df_s1 = pd.DataFrame(rows)
    # Sort: continuous descending by Coverage_Pct then Max_Abs_r_Target; categorical descending by Coverage_Pct
    df_cont = (
        df_s1[df_s1["Trait_Type"] == "continuous"]
        .sort_values(["Coverage_Pct", "Max_Abs_r_Target"], ascending=[False, False])
        .reset_index(drop=True)
    )
    df_cat = (
        df_s1[df_s1["Trait_Type"] == "categorical_numeric"]
        .sort_values(["Coverage_Pct", "Trait_Name"], ascending=[False, True])
        .reset_index(drop=True)
    )
    assert len(df_cont) == 72, f"Expected 72 continuous traits, got {len(df_cont)}"
    assert len(df_cat) == 15, f"Expected 15 categorical traits, got {len(df_cat)}"

    df_s1_out = pd.concat([df_cont, df_cat], ignore_index=True)
    df_s1_out.to_csv(ART_DIR / "table_s1_trait_screen.csv", index=False)
    df_cont.to_csv(ART_DIR / "table_s1_continuous_traits.csv", index=False)
    df_cat.to_csv(ART_DIR / "table_s1_categorical_traits.csv", index=False)

    # Sanity assertions against key manuscript facts
    lw = df_cont[df_cont["Trait_Name"] == "leaf_width"].iloc[0]
    assert abs(lw["Coverage_Pct"] - 58.13) < 0.05, f"Unexpected leaf_width coverage: {lw['Coverage_Pct']}"
    assert abs(abs(lw["r_T1"]) - 0.379) < 0.002, f"Unexpected leaf_width |r_T1|: {lw['r_T1']}"
    assert int(lw["Overlap_T1"]) == 303, f"Unexpected leaf_width overlap_T1: {lw['Overlap_T1']}"

    high_cov = df_cont[df_cont["Coverage_Pct"] >= 60.0]
    max_r_ge60 = float(high_cov["Max_Abs_r_Target"].max())

    print("=== TABLE S1 SUMMARY ===")
    print(f"Total non-study traits: {len(df_s1_out)} (continuous={len(df_cont)}, categorical={len(df_cat)})")
    print(f"Traits with coverage >= 60% (n={len(high_cov)}): max |r| = {max_r_ge60:.4f}")
    print("Top 5 continuous traits by Coverage_Pct:")
    print(df_cont[["Trait_Name", "N_Observed", "Coverage_Pct", "Best_Target", "Max_Abs_r_Target", "Overlap_N_Best_Target"]].head(5).to_string(index=False))
    print("\nContinuous traits with Coverage < 60% and Max_Abs_r_Target >= 0.35:")
    hi_r = df_cont[(df_cont["Coverage_Pct"] < 60.0) & (df_cont["Max_Abs_r_Target"] >= 0.35)].sort_values("Max_Abs_r_Target", ascending=False)
    print(hi_r[["Trait_Name", "N_Observed", "Coverage_Pct", "Best_Target", "Max_Abs_r_Target", "Overlap_N_Best_Target"]].to_string(index=False))
    return df_s1_out


def build_table_s5():
    lb = pd.read_csv(ART_DIR / "master_leaderboard_table.csv")
    sub = pd.read_csv(ART_DIR / "subgroup_robustness_all_models.csv")
    sub_detail = pd.read_csv(ART_DIR / "subgroup_metrics_all_models.csv")

    # Verify subgroup_robustness_all_models equals unweighted mean over (Model, Cluster) from subgroup_metrics_all_models
    recheck = (
        sub_detail.groupby(["Model", "Cluster"], as_index=False)[
            ["N_Cluster_Total_Test", "N_Cluster_Observed_Test", "Trait_R2", "Trait_NRMSE"]
        ]
        .mean()
    )
    merged_check = sub.merge(recheck, on=["Model", "Cluster"])
    assert len(merged_check) == 36
    assert np.allclose(merged_check["Trait_R2_Mean"], merged_check["Trait_R2"], atol=1e-10)
    assert np.allclose(merged_check["Trait_NRMSE_Mean"], merged_check["Trait_NRMSE"], atol=1e-10)

    # Also compute SD across the 15 folds (mean across 5 traits per fold first, or SD across all 75 fold-trait entries)
    fold_cluster = (
        sub_detail.groupby(["Model", "Cluster", "Repeat", "Fold"], as_index=False)[["Trait_R2", "Trait_NRMSE"]]
        .mean()
    )
    fold_sd = (
        fold_cluster.groupby(["Model", "Cluster"], as_index=False)[["Trait_R2", "Trait_NRMSE"]]
        .std(ddof=1)
        .rename(columns={"Trait_R2": "Trait_R2_Fold_SD", "Trait_NRMSE": "Trait_NRMSE_Fold_SD"})
    )

    sub_full = sub.merge(fold_sd, on=["Model", "Cluster"])
    model_order = list(lb["Model"])

    wide_rows = []
    for m in model_order:
        lb_row = lb[lb["Model"] == m].iloc[0]
        rec = {
            "Model": m,
            "Category": lb_row["Category"],
            "Primary_Repeat_Pooled_Macro_R2": round(float(lb_row["Primary_Repeat_Pooled_Macro_R2"]), 4),
            "Worst_Group_R2_Mean": round(float(lb_row["Worst_Group_R2_Mean"]), 4),
            "Worst_Group_NRMSE_Mean": round(float(lb_row["Worst_Group_NRMSE_Mean"]), 4),
        }
        for cl in [0, 1, 2, 3]:
            row = sub_full[(sub_full["Model"] == m) & (sub_full["Cluster"] == cl)].iloc[0]
            rec[f"C{cl}_N_Test_Mean"] = round(float(row["N_Cluster_Total_Mean"]), 1)
            rec[f"C{cl}_N_Obs_Mean"] = round(float(row["N_Cluster_Observed_Mean"]), 2)
            rec[f"C{cl}_R2_Mean"] = round(float(row["Trait_R2_Mean"]), 4)
            rec[f"C{cl}_R2_Fold_SD"] = round(float(row["Trait_R2_Fold_SD"]), 4)
            rec[f"C{cl}_NRMSE_Mean"] = round(float(row["Trait_NRMSE_Mean"]), 4)
            rec[f"C{cl}_NRMSE_Fold_SD"] = round(float(row["Trait_NRMSE_Fold_SD"]), 4)
        wide_rows.append(rec)

    df_s5 = pd.DataFrame(wide_rows)
    df_s5.to_csv(ART_DIR / "table_s5_per_cluster_metrics.csv", index=False)
    print("\n=== TABLE S5 SUMMARY ===")
    cols_show = ["Model", "Primary_Repeat_Pooled_Macro_R2", "C0_R2_Mean", "C1_R2_Mean", "C2_R2_Mean", "C3_R2_Mean", "C0_NRMSE_Mean", "C1_NRMSE_Mean", "C2_NRMSE_Mean", "C3_NRMSE_Mean"]
    print(df_s5[cols_show].to_string(index=False))
    return df_s5


def compute_selection_accuracy_c2():
    oof = pd.read_csv(ART_DIR / "oof_predictions_observed_evaluation.csv")
    rows = []

    for model_name, pred_col in MODEL_PRED_COLS:
        for short_t, trait_name, fav_dir in TARGETS:
            sub_t = oof[oof["Trait"] == trait_name]
            rep_metrics = []
            for rep in sorted(sub_t["Repeat"].unique()):
                sub_r = sub_t[sub_t["Repeat"] == rep].copy()
                # Verify unique accessions per repeat
                assert sub_r["Accession_IID"].nunique() == len(sub_r), "Duplicate accession within repeat"
                y = sub_r["Y_True"].values.astype(float)
                yhat = sub_r[pred_col].values.astype(float)
                n = len(y)
                cohort_mean = float(np.mean(y))
                cohort_sd = float(np.std(y, ddof=1))

                r2 = float(r2_score(y, yhat))
                if np.std(yhat) > 1e-12:
                    r_p, p_p = stats.pearsonr(y, yhat)
                    rho_s, p_s = stats.spearmanr(y, yhat)
                else:
                    r_p, p_p, rho_s, p_s = 0.0, 1.0, 0.0, 1.0

                k = int(np.round(0.20 * n))
                # Sort by favorable predicted score (ascending if lower is favorable, descending if higher)
                if fav_dir == "lower":
                    order_fav = np.argsort(yhat, kind="mergesort")
                    sign_fav = -1.0  # lower y is favorable gain => gain = cohort_mean - y_fav
                else:
                    order_fav = np.argsort(-yhat, kind="mergesort")
                    sign_fav = 1.0   # higher y is favorable gain => gain = y_fav - cohort_mean

                fav_idx = order_fav[:k]
                unfav_idx = order_fav[-k:]

                fav_mean = float(np.mean(y[fav_idx]))
                unfav_mean = float(np.mean(y[unfav_idx]))

                raw_shift_fav = fav_mean - cohort_mean
                fav_gain_native = sign_fav * raw_shift_fav
                fav_gain_sd = fav_gain_native / cohort_sd
                fav_gain_pct = 100.0 * fav_gain_native / cohort_mean

                raw_shift_unfav = unfav_mean - cohort_mean
                # Signed native change relative to cohort mean
                rep_metrics.append({
                    "N": n,
                    "K_20pct": k,
                    "Cohort_Mean": cohort_mean,
                    "Cohort_SD": cohort_sd,
                    "R2": r2,
                    "Pearson_r": float(r_p),
                    "Spearman_rho": float(rho_s),
                    "Fav20_Obs_Mean": fav_mean,
                    "Unfav20_Obs_Mean": unfav_mean,
                    "Fav20_Raw_Delta": raw_shift_fav,
                    "Fav20_Gain_Native": fav_gain_native,
                    "Fav20_Gain_SD": fav_gain_sd,
                    "Fav20_Gain_Pct": fav_gain_pct,
                    "TopVsBot_Diff_SD": sign_fav * (fav_mean - unfav_mean) / cohort_sd,
                })

            rep_df = pd.DataFrame(rep_metrics)
            # Also compute pooled accession-mean prediction across the 3 repeats as sensitivity check
            acc_mean = (
                sub_t.groupby("Accession_IID", as_index=False)
                .agg(Y_True=("Y_True", "first"), Y_Hat=(pred_col, "mean"))
            )
            if acc_mean["Y_Hat"].std() > 1e-12:
                r_acc_avg, _ = stats.pearsonr(acc_mean["Y_True"], acc_mean["Y_Hat"])
            else:
                r_acc_avg = 0.0

            rows.append({
                "Model": model_name,
                "Trait_Code": short_t,
                "Trait": trait_name,
                "Favorable_Direction": fav_dir,
                "N_Observed": int(rep_df["N"].iloc[0]),
                "Top20_Count": int(rep_df["K_20pct"].iloc[0]),
                "Cohort_Mean": round(float(rep_df["Cohort_Mean"].iloc[0]), 4),
                "Cohort_SD": round(float(rep_df["Cohort_SD"].iloc[0]), 4),
                "Repeat_Pooled_R2": round(float(rep_df["R2"].mean()), 4),
                "Pearson_r_Mean3Rep": round(float(rep_df["Pearson_r"].mean()), 4),
                "Pearson_r_SD3Rep": round(float(rep_df["Pearson_r"].std(ddof=1)), 4),
                "Pearson_r_AccAvg": round(float(r_acc_avg), 4),
                "Spearman_rho_Mean3Rep": round(float(rep_df["Spearman_rho"].mean()), 4),
                "Fav20_Obs_Mean": round(float(rep_df["Fav20_Obs_Mean"].mean()), 4),
                "Unfav20_Obs_Mean": round(float(rep_df["Unfav20_Obs_Mean"].mean()), 4),
                "Fav20_Raw_Delta": round(float(rep_df["Fav20_Raw_Delta"].mean()), 4),
                "Fav20_Gain_Native": round(float(rep_df["Fav20_Gain_Native"].mean()), 4),
                "Fav20_Gain_SD": round(float(rep_df["Fav20_Gain_SD"].mean()), 4),
                "Fav20_Gain_Pct": round(float(rep_df["Fav20_Gain_Pct"].mean()), 2),
                "Fav_vs_Unfav_Spread_SD": round(float(rep_df["TopVsBot_Diff_SD"].mean()), 4),
            })

    df_c2 = pd.DataFrame(rows)
    df_c2.to_csv(ART_DIR / "revision_selection_accuracy_oof.csv", index=False)

    print("\n=== ANALYSIS C2: SELECTION ACCURACY (TOP MODELS) ===")
    for m in ["Single_Trait_RidgeCV", "Single_Trait_GBLUP_Full", "Helper_Stacking_Ridge_OOF", "Uncertainty_Weighted_MTL", "Training_Mean"]:
        print(f"\nModel: {m}")
        sub_m = df_c2[df_c2["Model"] == m]
        print(sub_m[["Trait_Code", "Favorable_Direction", "N_Observed", "Repeat_Pooled_R2", "Pearson_r_Mean3Rep", "Fav20_Raw_Delta", "Fav20_Gain_SD", "Fav20_Gain_Pct", "Fav_vs_Unfav_Spread_SD"]].to_string(index=False))
    return df_c2


if __name__ == "__main__":
    build_table_s1()
    build_table_s5()
    compute_selection_accuracy_c2()
