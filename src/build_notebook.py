"""Build and execute Deliverable #1: `01_data_science_notebook.ipynb`.

Constructs a structured, self-contained, executable Jupyter Notebook covering
Sections A-H and all Advanced Requirements from `docs/DS 01.pdf`.
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

ROOT_DIR = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT_DIR / "notebooks" / "01_data_science_notebook.ipynb"


def md_cell(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code_cell(code: str):
    return nbf.v4.new_code_cell(code.strip())


def build_notebook() -> None:
    nb = nbf.v4.new_notebook()
    cells = [
        md_cell(
            """
# End-to-End Customer Churn Prediction & Retention Analytics

**Objective**: Build a reproducible, leakage-free machine learning pipeline to rank customers by churn risk, explain individual and global drivers, and optimize retention outreach under a strict **top-20% contact capacity** constraint.

**Sections Covered**:
- **A. Data Audit & Preparation** (`data/raw/customer_churn_advanced_dataset.csv` -> `data/processed/02_cleaned_dataset.csv`)
- **B. Exploratory Data Analysis (EDA)** (nonlinearities, interactions, anomalies, 8 visualizations)
- **C. Feature Engineering & Leakage Verification** (`ChurnFeatureEngineer`, 10 domain features)
- **D. Modeling & Hyperparameter Tuning** (5 model families, 5-fold Stratified CV, untouched 20% test set)
- **E. Class Imbalance, Threshold Selection, Calibration & Robustness**
- **F. Explainability (SHAP + Permutation Importance, Global & 3 Local Cases)**
- **G. Retention Intervention Simulation (Top-20% Lift & Cost-Benefit ROI)**
- **H. Final Model Selection Rationale & Retention Action Plan**
"""
        ),
        code_cell(
            """
import json
import os
import platform
import sys
from pathlib import Path

ROOT_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT_DIR)
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
import xgboost
import lightgbm
import shap
import imblearn

from IPython.display import display, Image

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

print(f"Python: {platform.python_version()}")
print(f"pandas={pd.__version__}, numpy={np.__version__}, sklearn={sklearn.__version__}")
print(f"xgboost={xgboost.__version__}, lightgbm={lightgbm.__version__}, shap={shap.__version__}, imblearn={imblearn.__version__}")
"""
        ),
        md_cell(
            """
## A. Data Audit & Preparation

We audit the raw dataset (`1,200` rows x `20` columns) for dtypes, missingness, duplicates, range validity, cross-field consistency, outliers, and target imbalance. All cleaning decisions are documented in `src/phase1_audit_clean.py`:
1. **Zero silent deletions**: All `1,200` rows are preserved in `data/processed/02_cleaned_dataset.csv`.
2. **`customer_id` excluded**: Treated strictly as an identifier, never as a predictive feature.
3. **Leakage-free imputation**: Raw `NaN` values are preserved in `data/processed/02_cleaned_dataset.csv` with a deterministic `missing_feature_count` flag; median/mode imputation (`SimpleImputer(..., add_indicator=True)`) is fit strictly inside CV training folds.
"""
        ),
        code_cell(
            """
from src.phase1_audit_clean import audit_dataset, clean_dataset, build_preprocessor

raw_df = pd.read_csv("data/raw/customer_churn_advanced_dataset.csv")
audit = audit_dataset(raw_df)
cleaned_df = pd.read_csv("data/processed/02_cleaned_dataset.csv")

print("Raw shape:", raw_df.shape, "| Cleaned shape:", cleaned_df.shape)
print("Duplicate rows:", audit["domain_checks"]["duplicate_rows"], "| Duplicate IDs:", audit["domain_checks"]["duplicate_customer_id"])
print("Target counts:", audit["target_distribution"]["counts"])
print("Target proportions:", audit["target_distribution"]["proportions"])
print("\\nMissing summary:")
display(pd.DataFrame(audit["missing_summary"]).T)
print("\\nCross-field consistency flags:")
display(pd.Series(audit["consistency_checks"], name="count"))
"""
        ),
        md_cell(
            """
## B. Exploratory Data Analysis (EDA)

We inspect churn patterns across contract type, tenure, monthly/total charges, satisfaction, complaints, late payments, usage, payment method, nonlinear transitions, two-way interactions, and unusual observations (`outputs/figures/fig01`–`fig08`).
"""
        ),
        code_cell(
            """
eda_stats = json.loads(Path("outputs/metrics/phase2_eda_stats.json").read_text())
print("Spearman correlations with churn:")
display(pd.Series(eda_stats["spearman_with_churn"]).sort_values(ascending=False))

print("\\nNonlinear usage bins:")
display(pd.DataFrame(eda_stats["usage_nonlinear_bins"]))

for fig_name in eda_stats["figures_generated"]:
    print(f"--- {fig_name} ---")
    display(Image(filename=f"outputs/figures/{fig_name}", width=850))
"""
        ),
        md_cell(
            """
## C. Feature Engineering & Target-Leakage Audit

We engineer **10 domain-grounded features** inside `ChurnFeatureEngineer` (`src/phase3_features.py`):
- `charge_per_tenure`, `charge_spike_ratio`, `net_monthly_charge`, `payment_risk_index`, `complaint_intensity`, `service_friction_index`, `usage_per_dollar`, `high_delinquency_flag`, `support_coverage_count`, and `is_month_to_month_fiber`.

All computations are strictly row-local and verified against target exclusion, target-permutation invariance, single-row transform invariance, and single-feature ROC-AUC bounds.
"""
        ),
        code_cell(
            """
from src.phase3_features import ChurnFeatureEngineer, verify_no_leakage, FEATURE_RATIONALE

leakage_report = verify_no_leakage(cleaned_df)
print("Leakage audit passed:", leakage_report["leakage_free_passed"])
print("Target-permutation max abs diff:", leakage_report["target_permutation_max_abs_diff"])
print("Single-row vs batch max abs diff:", leakage_report["single_row_batch_max_abs_diff"])

fe_summary = pd.DataFrame(FEATURE_RATIONALE).T
fe_summary["single_feature_roc_auc"] = fe_summary.index.map(leakage_report["single_feature_roc_auc"])
display(fe_summary)
"""
        ),
        md_cell(
            """
## D & E. Modeling, Imbalance Handling, Threshold Selection, Calibration & Robustness

- **Split**: Stratified `80/20` (`960` train / `240` test, `random_state=42`). The test set remained strictly untouched until final evaluation.
- **Why Accuracy Alone Is Insufficient**: Because `86.33%` of customers churn (`6.32:1` imbalance where retained customers `0` are the minority), a trivial majority-class classifier scores `86.33%` accuracy with `0.50` ROC-AUC and `0%` retained-customer recall. Furthermore, the company can contact only the **top 20%** of customers, requiring calibrated risk ranking (`ROC-AUC`, `PR-AUC`) and threshold tuning rather than a `0.50` cutoff.
"""
        ),
        code_cell(
            """
m_res = json.loads(Path("outputs/metrics/phase4_model_results.json").read_text())

print("=== 1. Feature Engineering Ablation (5-Fold CV) ===")
display(pd.DataFrame(m_res["ablation"]).T[["cv_roc_auc_mean", "cv_pr_auc_mean", "cv_f1_macro_mean", "cv_brier_mean"]])

print("=== 2. Baseline vs. Tuned Models (5-Fold Stratified CV) ===")
base_df = pd.DataFrame(m_res["baseline_cv"])[["cv_roc_auc_mean", "cv_pr_auc_mean", "cv_brier_mean"]].T if False else pd.DataFrame(m_res["baseline_cv"]).T[["cv_roc_auc_mean", "cv_pr_auc_mean", "cv_f1_macro_mean", "cv_brier_mean"]]
tuned_df = pd.DataFrame(m_res["tuned_cv"]).T[["search_strategy", "cv_roc_auc_mean", "cv_roc_auc_std", "cv_pr_auc_mean", "cv_brier_mean"]]
print("Baseline CV:")
display(base_df)
print("Tuned CV:")
display(tuned_df)

print("=== 3. In-Fold Class Imbalance Comparison (5-Fold CV) ===")
display(pd.DataFrame(m_res["imbalance_cv_comparison"]).T[["cv_roc_auc_mean", "cv_pr_auc_mean", "cv_f1_macro_mean", "cv_brier_mean"]])
"""
        ),
        code_cell(
            """
print("=== 4. Threshold Sweep on Tuned XGBoost (CV Out-of-Fold) ===")
th_df = pd.DataFrame(m_res["threshold_sweep_oof"])[
    ["threshold", "accuracy", "precision_churn", "recall_churn", "specificity_retained_recall", "f1_churn", "macro_f1"]
]
display(th_df)

print("=== 5. Untouched Test Set Evaluation (Final Artifact: outputs/models/03_model_artifact.joblib) ===")
final_test_summary = pd.DataFrame({
    "Default (0.50)": m_res["test_evaluation"]["final_artifact_at_0_50"],
    "CV Macro-F1 Optimal (0.68)": m_res["test_evaluation"]["final_artifact_at_macro_f1_th"],
    "Top-20% Capacity Cutoff (0.9881)": m_res["test_evaluation"]["final_artifact_at_top20_th"],
}).T
display(final_test_summary.drop(columns=["confusion_matrix"]))

print("Test Confusion Matrix at Operating Threshold 0.68:", m_res["test_evaluation"]["final_artifact_at_macro_f1_th"]["confusion_matrix"])
print("Outlier Sensitivity Robustness:", m_res["robustness_outlier_sensitivity"])

display(Image(filename="outputs/figures/fig09_model_comparison_and_thresholds.png", width=900))
display(Image(filename="outputs/figures/fig10_calibration_confusion_robustness.png", width=900))
"""
        ),
        md_cell(
            """
## F. Model Explainability (Global + 3 Individual Customers)

We verify the saved pipeline `outputs/models/03_model_artifact.joblib` using **TreeSHAP** and **test-set Permutation Importance** (`outputs/figures/fig11` & `fig12`), while explicitly distinguishing **predictive association** from **causal intervention**.
"""
        ),
        code_cell(
            """
p5 = json.loads(Path("outputs/metrics/phase5_explainability_and_simulation.json").read_text())

print("Top 10 Global SHAP Features:")
display(pd.DataFrame(p5["explainability"]["top_15_shap"]).head(10))

print("Top 10 Permutation Importance Features (Test ROC-AUC Drop):")
display(pd.DataFrame(p5["explainability"]["top_12_permutation"]).head(10))

print("Three Individual Customer Explanations:")
for case in p5["explainability"]["local_customer_explanations"]:
    print(f"\\n[{case['case_label']}] {case['customer_id']} | P(churn)={case['predicted_prob']} | Actual={case['actual_churn']}")
    print("Profile:", case["profile_snapshot"])
    display(pd.DataFrame(case["top_drivers"]))

display(Image(filename="outputs/figures/fig11_global_explainability.png", width=900))
display(Image(filename="outputs/figures/fig12_local_shap_explanations.png", width=900))
"""
        ),
        md_cell(
            """
## G & H. Top-20% Retention Intervention Simulation & Business Recommendations

We rank the untouched test cohort (`n=240`) by predicted churn probability, target only the **top 20%** (`48` customers), compare against a **random 20% outreach baseline**, and simulate net financial impact under transparent cost/value assumptions (`$20` outreach cost/customer, `$400` retained-customer value, `25%` baseline save rate with `10%–35%` sensitivity).
"""
        ),
        code_cell(
            """
sim = p5["retention_simulation"]
print(f"Top-20% ({sim['top20_customers_contacted']} customers) captured {sim['top20_churners_captured']} actual churners "
      f"({sim['top20_precision']*100:.2f}% precision, {sim['lift_at_20pct']:.2f}x lift vs base rate {sim['test_base_churn_rate']*100:.2f}%).")
print(f"Random 20% expected capture: {sim['random20_expected_churners']} churners (MC: {sim['random20_mc_mean']} +/- {sim['random20_mc_std']}).")
print(f"Model ROI (25% save rate): {sim['model_roi_at_25pct_save']}")
print(f"Random ROI (25% save rate): {sim['random_roi_at_25pct_save']}")
print(f"Incremental Net Benefit on Test Cohort: +${sim['incremental_net_benefit_vs_random_usd']:.2f}")

print("\\nDecile Cumulative Gains Table:")
display(pd.DataFrame(sim["decile_lift_table"]))

print("\\nSave-Rate Sensitivity Table:")
display(pd.DataFrame(sim["save_rate_sensitivity"]))

display(Image(filename="outputs/figures/fig13_retention_simulation.png", width=900))
"""
        ),
        md_cell(
            """
### Final Summary & Recommended Retention Actions (Evidence vs. Assumptions)

1. **Proactive Plan Optimization for Heavy-Usage Accounts (`>70 GB/mo`)**: *Evidence*: Churn jumps from `60.1%` (`<=40 GB`) to `99.4%` (`70–100 GB`); `monthly_usage_gb` and `usage_per_dollar` are top SHAP drivers. *Assumption*: Offering bandwidth/tier upgrades removes usage friction without triggering price sensitivity.
2. **Annual Contract Migration for `Month-to-month + Fiber optic` Customers**: *Evidence*: `93.8%` churn vs. `79.2%–79.4%` on 1–2 year contracts (`70.0%` at `>36m` tenure). *Assumption*: A targeted loyalty discount converts short-term subscribers profitably.
3. **Automated Billing Recovery for `2+` Late Payments / Electronic Check**: *Evidence*: Churn jumps to `92.8%–93.0%` (`95.7%` on Electronic check). *Assumption*: Autopay nudges and flexible grace periods cut payment-related departures.
4. **48-Hour Service Recovery for Multi-Complaint / Low-CSAT Customers**: *Evidence*: `>=3` complaints churns at `95.1%` and `satisfaction_score <= 4` at `93.1%`. *Assumption*: Priority escalation lifts save rates above the `25%` baseline assumption.
"""
        ),
    ]

    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3 (.venv)",
        "language": "python",
        "name": "python3",
    }
    nbf.write(nb, NOTEBOOK_PATH)
    print(f"Wrote notebook: {NOTEBOOK_PATH}")


if __name__ == "__main__":
    build_notebook()
