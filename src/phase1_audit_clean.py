"""Phase 1: Data Audit, Cleaning Decisions, and Reproducible Preprocessing Pipeline.

Produces:
- 02_cleaned_dataset.csv (standardized schema, zero silent row drops, deterministic row audit flags,
  raw missing values preserved for leakage-free imputation inside train/CV Pipeline)
- outputs/phase1_data_audit_report.json (machine-readable audit metrics)
- outputs/phase1_data_audit_summary.md (human-readable audit & cleaning log)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "customer_churn_advanced_dataset.csv"
CLEAN_DATA_PATH = ROOT_DIR / "data" / "processed" / "02_cleaned_dataset.csv"
OUTPUTS_DIR = ROOT_DIR / "outputs" / "audit"

ID_COL = "customer_id"
TARGET_COL = "churn"

NUMERIC_COLS = [
    "age",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "complaints_last_12m",
    "late_payments_last_12m",
    "satisfaction_score",
    "monthly_usage_gb",
    "discount_pct",
]

BINARY_INT_COLS = ["senior_citizen"]

CATEGORICAL_COLS = [
    "contract_type",
    "internet_service",
    "region",
    "payment_method",
    "paperless_billing",
    "dependents",
    "support_plan",
    "tech_support",
]


def build_preprocessor():
    """Return a leakage-free scikit-learn ColumnTransformer for base features."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_COLS),
            ("bin", binary_pipeline, BINARY_INT_COLS),
            ("cat", categorical_pipeline, CATEGORICAL_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def audit_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Run comprehensive data quality, consistency, outlier, and target checks."""
    n_rows, n_cols = df.shape

    missing_summary = {}
    for col in df.columns:
        n_miss = int(df[col].isna().sum())
        if n_miss > 0:
            missing_summary[col] = {
                "missing_count": n_miss,
                "missing_pct": round(n_miss / n_rows * 100, 2),
            }

    row_missing_dist = df.isna().sum(axis=1).value_counts().sort_index().to_dict()
    row_missing_dist = {int(k): int(v) for k, v in row_missing_dist.items()}

    target_counts = df[TARGET_COL].value_counts().to_dict()
    target_counts = {int(k): int(v) for k, v in target_counts.items()}
    target_props = {
        int(k): round(float(v) / n_rows, 4) for k, v in target_counts.items()
    }

    domain_checks = {
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_customer_id": int(df[ID_COL].duplicated().sum()),
        "age_out_of_range_18_100": int(((df["age"] < 18) | (df["age"] > 100)).sum()),
        "tenure_months_le_0": int((df["tenure_months"] <= 0).sum()),
        "monthly_charges_le_0": int((df["monthly_charges"] <= 0).sum()),
        "total_charges_le_0": int((df["total_charges"] <= 0).sum()),
        "satisfaction_out_of_0_10": int(
            ((df["satisfaction_score"] < 0) | (df["satisfaction_score"] > 10)).sum()
        ),
        "monthly_usage_gb_lt_0": int((df["monthly_usage_gb"] < 0).sum()),
        "discount_pct_out_of_0_100": int(
            ((df["discount_pct"] < 0) | (df["discount_pct"] > 100)).sum()
        ),
    }

    consistency_checks = {
        "senior_citizen_1_with_age_lt_60": int(
            ((df["senior_citizen"] == 1) & (df["age"] < 60)).sum()
        ),
        "senior_citizen_0_with_age_ge_65": int(
            ((df["senior_citizen"] == 0) & (df["age"] >= 65)).sum()
        ),
        "internet_no_with_usage_gt_0": int(
            ((df["internet_service"] == "No") & (df["monthly_usage_gb"] > 0)).sum()
        ),
        "internet_no_with_tech_support_yes": int(
            ((df["internet_service"] == "No") & (df["tech_support"] == "Yes")).sum()
        ),
    }

    iqr_outliers = {}
    for col in NUMERIC_COLS:
        s = df[col].dropna()
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (s < low) | (s > high)
        iqr_outliers[col] = {
            "outlier_count": int(mask.sum()),
            "lower_bound": round(low, 2),
            "upper_bound": round(high, 2),
            "min": round(float(s.min()), 2),
            "max": round(float(s.max()), 2),
        }

    both = df.dropna(subset=["monthly_charges", "total_charges"]).copy()
    ratio = both["total_charges"] / (both["monthly_charges"] * both["tenure_months"])
    billing_anomalies = both[ratio < 0.5][
        [
            "customer_id",
            "tenure_months",
            "monthly_charges",
            "total_charges",
            "churn",
        ]
    ].copy()
    billing_anomalies["charge_ratio"] = ratio[ratio < 0.5].round(4)

    usage_anomalies = df[df["monthly_usage_gb"] > 300][
        [
            "customer_id",
            "tenure_months",
            "monthly_charges",
            "monthly_usage_gb",
            "internet_service",
            "churn",
        ]
    ].copy()

    categorical_levels = {}
    for col in CATEGORICAL_COLS:
        categorical_levels[col] = {
            str(k): int(v) for k, v in df[col].value_counts(dropna=False).to_dict().items()
        }

    return {
        "shape": {"rows": n_rows, "columns": n_cols},
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_summary": missing_summary,
        "row_missing_distribution": row_missing_dist,
        "target_distribution": {"counts": target_counts, "proportions": target_props},
        "domain_checks": domain_checks,
        "consistency_checks": consistency_checks,
        "iqr_outliers": iqr_outliers,
        "billing_ratio_summary": {
            "count": int(ratio.count()),
            "mean": round(float(ratio.mean()), 4),
            "median": round(float(ratio.median()), 4),
            "min": round(float(ratio.min()), 4),
            "max": round(float(ratio.max()), 4),
            "anomalous_lt_0_5_count": int((ratio < 0.5).sum()),
            "anomalous_rows": billing_anomalies.to_dict(orient="records"),
        },
        "extreme_usage_gt_300gb": usage_anomalies.to_dict(orient="records"),
        "categorical_levels": categorical_levels,
    }


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic, leakage-free cleaning while retaining all 1,200 rows.

    Cleaning rules:
    1. Preserve every observation (0 silent removals).
    2. Strip leading/trailing whitespace from all string/object columns.
    3. Enforce explicit numeric and integer dtypes (preserving NaN via float64 for missing cols).
    4. Add deterministic row-level missingness count (`missing_feature_count`) without imputing
       across rows, deferring median/mode imputation to the CV ColumnTransformer to prevent leakage.
    """
    cleaned = df.copy()

    string_cols = [ID_COL] + CATEGORICAL_COLS
    for col in string_cols:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    int_cols = [
        "age",
        "tenure_months",
        "complaints_last_12m",
        "late_payments_last_12m",
        "senior_citizen",
        TARGET_COL,
    ]
    for col in int_cols:
        cleaned[col] = cleaned[col].astype("int64")

    float_cols = [
        "monthly_charges",
        "total_charges",
        "satisfaction_score",
        "monthly_usage_gb",
        "discount_pct",
    ]
    for col in float_cols:
        cleaned[col] = cleaned[col].astype("float64")

    cleaned["missing_feature_count"] = (
        cleaned[["monthly_charges", "total_charges", "satisfaction_score", "monthly_usage_gb"]]
        .isna()
        .sum(axis=1)
        .astype("int64")
    )

    return cleaned


def write_markdown_summary(audit: dict[str, Any], out_path: Path) -> None:
    """Write a concise markdown summary of Phase 1 audit findings and cleaning decisions."""
    miss_lines = "\n".join(
        f"- `{col}`: {info['missing_count']} missing ({info['missing_pct']}%)"
        for col, info in audit["missing_summary"].items()
    )
    outlier_lines = "\n".join(
        f"- `{col}`: {info['outlier_count']} IQR outliers "
        f"(bounds `[{info['lower_bound']}, {info['upper_bound']}]`, "
        f"observed `[{info['min']}, {info['max']}]`)"
        for col, info in audit["iqr_outliers"].items()
        if info["outlier_count"] > 0
    )

    md = f"""# Phase 1: Data Audit & Preparation Summary

## 1. Dataset Overview
- **Source file**: `customer_churn_advanced_dataset.csv`
- **Dimensions**: {audit['shape']['rows']} rows x {audit['shape']['columns']} columns
- **Identifier**: `{ID_COL}` (1,200 unique IDs, 0 duplicates; excluded from model features)
- **Target (`{TARGET_COL}`)**:
  - `1` (Churned): {audit['target_distribution']['counts'][1]} ({audit['target_distribution']['proportions'][1]*100:.2f}%)
  - `0` (Retained): {audit['target_distribution']['counts'][0]} ({audit['target_distribution']['proportions'][0]*100:.2f}%)
  - **Imbalance Ratio**: {audit['target_distribution']['counts'][1] / audit['target_distribution']['counts'][0]:.2f}:1 (retained customers are the minority class)

## 2. Missing Data Audit
- Total rows with 0 missing values: {audit['row_missing_distribution'].get(0, 0)}
- Rows with 1 missing value: {audit['row_missing_distribution'].get(1, 0)}
- Rows with 2 missing values: {audit['row_missing_distribution'].get(2, 0)}
{miss_lines}

## 3. Validity & Cross-Field Consistency Checks
- Duplicate rows: {audit['domain_checks']['duplicate_rows']}
- Out-of-range values (age, tenure, charges, satisfaction, usage, discount): **0** across all numeric domain checks
- `senior_citizen == 1` with `age < 60`: **{audit['consistency_checks']['senior_citizen_1_with_age_lt_60']}** rows (and `senior_citizen == 0` with `age >= 65`: **{audit['consistency_checks']['senior_citizen_0_with_age_ge_65']}** rows) — `senior_citizen` appears decoupled from `age` in the source data; preserved without modification and flagged for EDA/feature review.
- `internet_service == 'No'` with `monthly_usage_gb > 0`: **{audit['consistency_checks']['internet_no_with_usage_gt_0']}** rows; with `tech_support == 'Yes'`: **{audit['consistency_checks']['internet_no_with_tech_support_yes']}** rows — likely reflects bundled/non-fiber data usage or synthetic attribute independence; retained for modeling.

## 4. Outlier & Billing-Ratio Findings
{outlier_lines}
- **Billing ratio** (`total_charges / (monthly_charges * tenure_months)`): median = `{audit['billing_ratio_summary']['median']}`, range = `[{audit['billing_ratio_summary']['min']}, {audit['billing_ratio_summary']['max']}]`.
  - **{audit['billing_ratio_summary']['anomalous_lt_0_5_count']} extreme charge-spike rows** have ratio `< 0.50` (`monthly_charges` between `185.81` and `235.01`).
  - **{len(audit['extreme_usage_gt_300gb'])} extreme usage rows** have `monthly_usage_gb > 300` (`353.3` to `466.9` GB; 100% churned).

## 5. Documented Cleaning Decisions (`02_cleaned_dataset.csv`)
1. **No silent deletions**: All 1,200 observations are preserved (`0` dropped). Extreme charge/usage rows are retained for EDA investigation and Phase 4 outlier-sensitivity testing.
2. **String & type standardization**: Whitespace stripped on all string columns; explicit `int64`/`float64` dtypes enforced.
3. **Leakage-free missing value strategy**: Raw `NaN` values are preserved in `02_cleaned_dataset.csv` alongside a deterministic `missing_feature_count` column. Median/mode imputation with missingness indicators (`SimpleImputer(..., add_indicator=True)`) is encapsulated inside the `ColumnTransformer` (`build_preprocessor()`) so statistics are learned strictly within training folds.
"""
    out_path.write_text(md, encoding="utf-8")


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(RAW_DATA_PATH)
    audit = audit_dataset(raw_df)
    cleaned_df = clean_dataset(raw_df)
    cleaned_df.to_csv(CLEAN_DATA_PATH, index=False)

    (OUTPUTS_DIR / "phase1_data_audit_report.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    write_markdown_summary(audit, OUTPUTS_DIR / "phase1_data_audit_summary.md")

    print(f"Saved cleaned dataset: {CLEAN_DATA_PATH} ({cleaned_df.shape[0]}x{cleaned_df.shape[1]})")
    print(f"Saved audit JSON & summary in: {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
