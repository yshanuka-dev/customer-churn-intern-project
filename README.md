# End-to-End Customer Churn Prediction & Retention Analytics

## Project Overview
This project delivers an end-to-end, leakage-free machine learning solution for predicting subscription customer churn, explaining global and individual risk drivers, and optimizing targeted retention outreach under a **top-20% contact capacity constraint**.

---

## Supervisor Deliverables & Locations

| Deliverable | Path | Description |
|---|---|---|
| `01_data_science_notebook.ipynb` | `notebooks/01_data_science_notebook.ipynb` | Complete executable Jupyter notebook covering audit, EDA, feature engineering, CV modeling, imbalance handling, calibration, robustness, SHAP explainability, and retention simulation. |
| `02_cleaned_dataset.csv` | `data/processed/02_cleaned_dataset.csv` | Standardized `1,200 x 21` dataset with zero silent row deletions and deterministic `missing_feature_count` audit flag. |
| `03_model_artifact.joblib` | `outputs/models/03_model_artifact.joblib` | Saved end-to-end `scikit-learn` `Pipeline` (`ChurnFeatureEngineer` -> `ColumnTransformer` -> tuned `XGBClassifier`). |
| `04_business_report.pdf` | `reports/04_business_report.pdf` | 6-page executive business report detailing findings, model rationale, top-20% simulation, and retention recommendations. |
| `05_README.md` | `05_README.md` | This setup, assumptions, reproducibility, and execution guide. |

---

## Directory Structure

```text
works/
├── 05_README.md                      # Deliverable 5 (Project guide)
├── requirements.txt                  # Pinned & verified Python dependencies
├── .gitignore
├── data/
│   ├── raw/
│   │   └── customer_churn_advanced_dataset.csv
│   └── processed/
│       └── 02_cleaned_dataset.csv    # Deliverable 2
├── docs/
│   └── DS 01.pdf                     # Project specification
├── notebooks/
│   └── 01_data_science_notebook.ipynb # Deliverable 1
├── outputs/
│   ├── audit/                        # Markdown & JSON audit summaries
│   ├── figures/                      # High-DPI visualizations (fig01–fig13)
│   ├── metrics/                      # Leakage, CV, test, SHAP & ROI metrics JSONs
│   └── models/
│       └── 03_model_artifact.joblib  # Deliverable 3
├── reports/
│   └── 04_business_report.pdf        # Deliverable 4
└── src/
    ├── __init__.py
    ├── phase1_audit_clean.py
    ├── phase2_eda.py
    ├── phase3_features.py
    ├── phase4_modeling.py
    ├── phase5_explainability_simulation.py
    ├── build_notebook.py
    └── build_report.py
```

---

## Environment Setup & Pinned Versions

- **Python**: `3.12.12` (local `.venv`)
- **Random Seed**: `RANDOM_STATE = 42` across train/test split, 5-fold `StratifiedKFold`, SMOTE, model estimators, and Monte Carlo simulations.
- **Core Pinned Dependencies** (`requirements.txt`):
  - `pandas==3.1.2`, `numpy==2.5.5`, `scipy==1.18.1`
  - `scikit-learn==1.9.1`, `imbalanced-learn==0.14.2`, `xgboost==3.4.1`, `lightgbm==4.7.0`, `shap==0.54.1`
  - `matplotlib==3.11.2`, `seaborn==0.13.2`, `joblib==1.6.0`, `reportlab==5.1.3`
  - `jupyter==1.1.1`, `nbformat==5.11.1`, `nbconvert==7.17.2`, `ipykernel==7.4.0`

### Setup Commands (PowerShell)
```powershell
uv venv .venv
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
```

---

## Reproducible Execution Order

Run all phases sequentially from the project root:

```powershell
.\.venv\Scripts\python.exe -m src.phase1_audit_clean
.\.venv\Scripts\python.exe -m src.phase2_eda
.\.venv\Scripts\python.exe -m src.phase3_features
.\.venv\Scripts\python.exe -m src.phase4_modeling
.\.venv\Scripts\python.exe -m src.phase5_explainability_simulation
.\.venv\Scripts\python.exe -m src.build_notebook
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_science_notebook.ipynb
.\.venv\Scripts\python.exe -m src.build_report
```

---

## Key Modeling & Business Assumptions

1. **Identifier & Leakage Controls**: `customer_id` is excluded from modeling features; raw `NaN` values are preserved in `data/processed/02_cleaned_dataset.csv` so `SimpleImputer(strategy='median', add_indicator=True)` fits strictly inside training/CV folds.
2. **No Silent Deletions**: All `1,200` observations (including `5` extreme charge spikes and `4` extreme usage anomalies) are retained and verified via outlier-sensitivity testing.
3. **Class Imbalance**: `churn = 1` represents `86.33%` (`1,036` vs. `164` retained, `6.32:1` ratio). Accuracy alone is insufficient; model selection prioritizes `ROC-AUC`, `PR-AUC`, and calibrated `Brier` score, with an operating threshold of `0.68` (or probability-ranked top-20% capacity cutoff `0.9901`) rather than `0.50`.
4. **Retention Simulation Assumptions (Hypothetical)**:
   - Outreach capacity: **Top 20%** (`48` customers in the `240`-customer test set).
   - Contact cost: **`$20`** per contacted customer.
   - Retained-customer value (annual net LTV): **`$400`** per saved churner.
   - Baseline intervention save rate: **`25%`** (with sensitivity checked across `10%–35%`).
5. **Association vs. Causation**: SHAP and permutation importance quantify predictive association only; intervention efficacy should be validated via controlled A/B holdout testing prior to full rollout.

---

## Output Descriptions & Key Results

- **`outputs/audit/`**: Markdown and JSON logs for Phase 1 data quality (`phase1_data_audit_summary.md`), Phase 2 EDA (`phase2_eda_summary.md`), Phase 3 feature & leakage verification (`phase3_feature_engineering_summary.md`), and Phase 5 actions (`phase5_insights_and_actions.md`).
- **`outputs/figures/`**: 13 figures covering target imbalance & missingness (`fig01`), EDA drivers & interactions (`fig02`–`fig08`), model ROC/PR & threshold behavior (`fig09`), calibration & CV stability (`fig10`), global & local SHAP (`fig11`–`fig12`), and top-20% retention lift/ROI (`fig13`).
- **`outputs/metrics/`**: Machine-readable JSON results (`phase2_eda_stats.json`, `phase3_features_and_leakage.json`, `phase4_model_results.json`, `phase5_explainability_and_simulation.json`).
- **Key Verified Results**: Selected `XGBoost` pipeline achieves `0.8875 ± 0.0210` 5-fold CV ROC-AUC and `0.9190` test ROC-AUC (`0.9868` PR-AUC, `0.0827` Brier); top-20% targeting (`48` of `240` test customers) captures `48/48` actual churners (`100.0%` precision, `1.16x` lift) vs. `41.4` random (`+$660` incremental net benefit at a `25%` save rate).
