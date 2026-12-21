# 3K Rice Multitrait Genomic Prediction

[![DOI](https://img.shields.io/badge/DOI-10.21203%2Frs.3.rs--10466317%2Fv1-blue.svg)](https://doi.org/10.5281/zenodo.25476792)

This repository contains the source code and selected data-processing resources accompanying the study:

**Sparse Multi-Trait Genomic Prediction in the 3,000 Rice Genomes: An Empirical Evaluation of Linear Baselines, Auxiliary Helper Phenotypes, and Neural Multi-Task Strategies**

The project investigates genomic prediction across multiple rice traits using linear and multi-task learning approaches, with an empirical evaluation of predictive performance under different modelling strategies.

## Repository Structure

```text
3k-rice-multitrait-genomic-prediction/
│
├── README.md
├── LICENSE
├── environment.yml
│
├── core_engine.py
├── step_master_pipeline.py
├── pipeline_config.json
├── revision_step1_tables.py
├── revision_step2_heritability.py
├── revision_step3_matched_2x2.py
├── revision_step4_mtgblup.py
│
├── data/
│   ├── README.md
│   ├── canonical_phenotypes.csv
│   ├── cv_fold_assignments.csv
│   ├── factorial_ablation_per_fold.csv
│   ├── fold_metrics_all_models.csv
│   ├── oof_predictions_observed_evaluation.csv
│   ├── population_cluster_assignments.csv
│   ├── selected_10000_marker_ids.tsv
│   └── revision_results/
│       ├── table_s1_trait_screen.csv
│       ├── table_s1_continuous_traits.csv
│       ├── table_s1_categorical_traits.csv
│       ├── table_s2_marker_matched_2x2.csv
│       ├── table_s3_mtgblup_summary.csv
│       ├── table_s4_heritability_selection.csv
│       ├── table_s5_per_cluster_metrics.csv
│       ├── revision_a_2x2_contrasts.csv
│       ├── revision_a_pc_diagnostics.csv
│       ├── revision_a_2x2_oof.csv
│       ├── revision_b_mtgblup_contrasts.csv
│       ├── revision_b_mtgblup_diagnostics.csv
│       ├── revision_b_mtgblup_oof.csv
│       ├── revision_greml_heritability.csv
│       └── revision_selection_accuracy_oof.csv
│
└── supplementary_code/
    ├── generate_master_figures.py
    └── build_notebook.py
```

## Contents

| File | Description |
|---|---|
| `core_engine.py` | Core computational and modelling implementations used in the primary benchmark (unchanged from v1.0.0). |
| `step_master_pipeline.py` | Main pipeline for executing the primary 15-fold genomic prediction workflow (unchanged from v1.0.0). |
| `pipeline_config.json` | Configuration parameters for the analysis (unchanged from v1.0.0). |
| `revision_step1_tables.py` | Screens all 87 non-study phenotypes (72 continuous, 15 categorical; Table S1), compiles per-cluster `R²`/NRMSE metrics (Table S5), and computes OOF selection accuracy summaries. |
| `revision_step2_heritability.py` | Full 404,388-SNP VanRaden GRM GREML heritability (`h²_SNP`, intercept-only and +5 PCs) and selection-accuracy table builder (Table S4). Computes the GRM in memory by default (optional `--cache-grm`). |
| `revision_step3_matched_2x2.py` | Marker-matched 2×2 comparison crossing 10k vs. 404k SNPs with 120-PC RidgeCV (scaled by `√(404388/10000)` over a widened `α ∈ [1e-3, 1e8]` grid) and VanRaden GBLUP (Table S2). |
| `revision_step4_mtgblup.py` | Regularized multivariate GBLUP (`λ = 0.20` diagonal shrinkage, `y_test = NA`) via Schur-complement REML (grain helpers B1) and dense analytical-gradient REML (five-target B2) (Table S3). |
| `data/revision_results/` | Summary tables (S1–S5), contrast tables, diagnostics, GREML estimates, and out-of-fold predictions produced by `revision_step1–4`. |
| `supplementary_code/generate_master_figures.py` | Updated script for generating Figures 1–8 from saved benchmark artifacts (resolved zero-line label collisions in Figs. 4 and 8, Training Mean bar color in Fig. 5, 100%-retention callouts in Fig. 6, and larger font sizes). |
| `supplementary_code/build_notebook.py` | Utility for generating the analysis notebook. |
| `environment.yml` | Software environment and dependency specifications. |

## Data Availability

The harmonized phenotype data used in this study are provided in the `data/` directory.

The original genotype data were obtained from the publicly available 3,000 Rice Genomes resources. Researchers wishing to reproduce the analysis should obtain the corresponding genotype dataset and ensure that the same dataset version, sample identifiers, marker ordering and preprocessing procedures are used.

The original phenotype sources and their processing are described in the associated publication and supplementary resources.

## Reproducibility

The analysis was implemented in Python. The software environment and required dependencies are specified in `environment.yml`.

To reproduce the analysis:

1. Clone this repository.
2. Obtain the required genotype inputs from the original data source.
3. Set up the software environment using the provided environment specification.
4. Review `pipeline_config.json` and ensure that the input paths and analysis settings are correctly configured.
5. Execute the main pipeline using the instructions and entry point specified in the source code (`step_master_pipeline.py`).
6. To reproduce the revision analyses (Tables S1–S5), ensure the raw consolidated phenotype CSV and PLINK triplet are in `data/` and the primary benchmark artifacts are available in `artifacts/`, then run:
   ```bash
   python revision_step1_tables.py
   python revision_step2_heritability.py
   python revision_step3_matched_2x2.py
   python revision_step4_mtgblup.py
   ```
7. To regenerate publication figures from saved `artifacts/` outputs, copy `supplementary_code/generate_master_figures.py` to the project root (where `base_dir` resolves `artifacts/`) and run `python generate_master_figures.py`.

The pipeline scripts and configuration file provide the implementation of the computational procedures described in the manuscript. Core benchmark scripts (`core_engine.py`, `step_master_pipeline.py`, `pipeline_config.json`) and all primary `data/` inputs and outputs remain unchanged from release `v1.0.0`.

**Note:** Reproduction requires access to the corresponding genotype inputs and the correct input file structure. The phenotype file provided here represents the harmonized phenotype dataset used by the analysis.

## Revision Notes

Post-submission revision analyses added to this repository without altering `v1.0.0` primary benchmark files:

* **Marker-matched 2×2 comparison (`revision_step3_matched_2x2.py`):** Compares 10k vs. 404k SNPs across RidgeCV (scaled by `√(404388/10000)` without per-PC whitening, widened grid `α ∈ [1e-3, 1e8]`) and VanRaden GBLUP.
* **Regularized MT-GBLUP baselines (`revision_step4_mtgblup.py`):** Evaluates grain-helper (`B1`) and five-target (`B2`) multivariate GBLUP with diagonal covariance shrinkage (`λ = 0.20`) and strictly genotype-only test evaluation (`y_test = NA`).
* **GREML heritability and selection accuracy (`revision_step2_heritability.py`):** Estimates full-panel 404k-GRM `h²_SNP` (intercept-only and +5 PCs) alongside repeat-pooled Pearson `r(y, ĝ)`, approximate `r(g, ĝ) ≈ r(y, ĝ) / √h²_SNP`, and direction-aware top-20% favorable shifts.
* **87-trait screen and per-cluster metrics (`revision_step1_tables.py`):** Screens 72 continuous and 15 categorical non-study traits and compiles per-cluster `R²`/NRMSE summaries.
* **Figure generation (`supplementary_code/generate_master_figures.py`):** Updated styling, font sizes, label placements, and 100%-retention callouts.

## Citation

If you use this repository in your research, please cite the associated publication:

[The final published article citation and DOI will be mentioned here when available.]

For software citation, please also cite the archived repository release and its DOI which is available through Zenodo: https://doi.org/10.5281/zenodo.25476792

## License

The source code in this repository is distributed under the MIT License. See `LICENSE` for details.

## Contact

For questions concerning the research methodology or repository, please contact the corresponding author listed in the associated publication.
