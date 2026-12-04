"""Phase 3: Domain Feature Engineering & Target-Leakage Verification.

Defines a scikit-learn compatible transformer (`ChurnFeatureEngineer`) that creates
9 strictly row-local, non-leaking engineered features and a `build_full_preprocessor()`
factory combining feature engineering with fold-safe ColumnTransformer imputation/scaling.

Also runs automated target-leakage verification tests and saves documentation to
`outputs/metrics/phase3_features_and_leakage.json` and
`outputs/audit/phase3_feature_engineering_summary.md`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.phase1_audit_clean import (
    BINARY_INT_COLS,
    CATEGORICAL_COLS,
    ID_COL,
    NUMERIC_COLS,
    TARGET_COL,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
CLEAN_DATA_PATH = ROOT_DIR / "data" / "processed" / "02_cleaned_dataset.csv"
AUDIT_DIR = ROOT_DIR / "outputs" / "audit"
METRICS_DIR = ROOT_DIR / "outputs" / "metrics"

ENGINEERED_NUMERIC_COLS = [
    "charge_per_tenure",
    "charge_spike_ratio",
    "net_monthly_charge",
    "payment_risk_index",
    "complaint_intensity",
    "service_friction_index",
    "usage_per_dollar",
]

ENGINEERED_BINARY_COLS = [
    "high_delinquency_flag",
    "support_coverage_count",
    "is_month_to_month_fiber",
]

FEATURE_RATIONALE = {
    "charge_per_tenure": {
        "formula": "total_charges / tenure_months",
        "rationale": "Estimates historical average monthly spend; smooths single-month billing noise.",
    },
    "charge_spike_ratio": {
        "formula": "monthly_charges / (total_charges / tenure_months)",
        "rationale": "Measures current bill relative to historical monthly average to capture sudden price hikes or billing shocks.",
    },
    "net_monthly_charge": {
        "formula": "monthly_charges * (1 - discount_pct / 100)",
        "rationale": "Captures effective post-discount out-of-pocket monthly cost burden.",
    },
    "payment_risk_index": {
        "formula": "late_payments_last_12m + 1 * (payment_method == 'Electronic check')",
        "rationale": "Combines delinquency history with high-friction non-autopay/electronic-check billing.",
    },
    "complaint_intensity": {
        "formula": "complaints_last_12m / min(tenure_months, 12)",
        "rationale": "Normalizes complaint frequency by active months in the trailing 12-month window.",
    },
    "service_friction_index": {
        "formula": "complaints_last_12m * (10 - satisfaction_score)",
        "rationale": "Interaction capturing compounding churn risk when high complaints coincide with low satisfaction.",
    },
    "usage_per_dollar": {
        "formula": "monthly_usage_gb / monthly_charges",
        "rationale": "Measures data utilization per dollar spent; captures heavy-usage congestion/value mismatch.",
    },
    "high_delinquency_flag": {
        "formula": "1 if late_payments_last_12m >= 2 else 0",
        "rationale": "Encodes the EDA-observed step-jump in churn (~92.8%-93.0%) once late payments reach 2+.",
    },
    "support_coverage_count": {
        "formula": "(support_plan == 'Yes') + (tech_support == 'Yes')",
        "rationale": "Counts active support protections (0, 1, or 2) available to resolve service issues.",
    },
    "is_month_to_month_fiber": {
        "formula": "1 if (contract_type == 'Month-to-month' and internet_service == 'Fiber optic') else 0",
        "rationale": "Captures the highest-risk EDA segment (93.8% churn) combining zero contract lock-in with Fiber optic.",
    },
}


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless, row-local domain feature engineer with zero target or cross-row leakage."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ChurnFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        if ID_COL in out.columns:
            out = out.drop(columns=[ID_COL])
        if TARGET_COL in out.columns:
            out = out.drop(columns=[TARGET_COL])

        tenure_safe = out["tenure_months"].astype(float).clip(lower=1.0)
        avg_hist_charge = out["total_charges"].astype(float) / tenure_safe

        out["charge_per_tenure"] = avg_hist_charge
        out["charge_spike_ratio"] = np.where(
            avg_hist_charge > 0,
            out["monthly_charges"].astype(float) / avg_hist_charge,
            np.nan,
        )
        out["net_monthly_charge"] = out["monthly_charges"].astype(float) * (
            1.0 - out["discount_pct"].astype(float) / 100.0
        )
        out["payment_risk_index"] = out["late_payments_last_12m"].astype(float) + (
            out["payment_method"] == "Electronic check"
        ).astype(float)
        out["complaint_intensity"] = out["complaints_last_12m"].astype(float) / np.minimum(
            tenure_safe, 12.0
        )
        out["service_friction_index"] = out["complaints_last_12m"].astype(float) * (
            10.0 - out["satisfaction_score"].astype(float)
        )
        out["usage_per_dollar"] = np.where(
            out["monthly_charges"].astype(float) > 0,
            out["monthly_usage_gb"].astype(float) / out["monthly_charges"].astype(float),
            np.nan,
        )
        out["high_delinquency_flag"] = (out["late_payments_last_12m"] >= 2).astype("int64")
        out["support_coverage_count"] = (
            (out["support_plan"] == "Yes").astype("int64")
            + (out["tech_support"] == "Yes").astype("int64")
        )
        out["is_month_to_month_fiber"] = (
            (out["contract_type"] == "Month-to-month")
            & (out["internet_service"] == "Fiber optic")
        ).astype("int64")

        return out


def build_feature_preprocessor(include_engineered: bool = True) -> Pipeline:
    """Build leakage-free Pipeline: feature engineering -> fold-fitted ColumnTransformer."""
    num_cols = list(NUMERIC_COLS)
    bin_cols = list(BINARY_INT_COLS) + ["missing_feature_count"]
    if include_engineered:
        num_cols = num_cols + ENGINEERED_NUMERIC_COLS
        bin_cols = bin_cols + ENGINEERED_BINARY_COLS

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

    col_tx = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("bin", binary_pipeline, bin_cols),
            ("cat", categorical_pipeline, CATEGORICAL_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    steps = []
    if include_engineered:
        steps.append(("feature_engineer", ChurnFeatureEngineer()))
    steps.append(("column_transformer", col_tx))
    return Pipeline(steps=steps)


def verify_no_leakage(df: pd.DataFrame) -> dict[str, Any]:
    """Run deterministic checks verifying engineered features do not leak the target."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    fe = ChurnFeatureEngineer()
    full_t = fe.fit_transform(X, y)

    # 1. Target & ID exclusion check
    assert TARGET_COL not in full_t.columns
    assert ID_COL not in full_t.columns

    # 2. Target-permutation invariance: fitting with permuted y must yield identical features
    y_perm = y.sample(frac=1.0, random_state=99).reset_index(drop=True)
    perm_t = fe.fit_transform(X, y_perm)
    all_eng = ENGINEERED_NUMERIC_COLS + ENGINEERED_BINARY_COLS
    max_perm_diff = float(
        np.nanmax(
            np.abs(full_t[all_eng].fillna(-99999).to_numpy() - perm_t[all_eng].fillna(-99999).to_numpy())
        )
    )

    # 3. Single-row vs. batch transform invariance (proves zero cross-row statistics)
    single_row_t = fe.transform(X.iloc[[0]])
    max_row_diff = float(
        np.nanmax(
            np.abs(
                full_t.iloc[[0]][all_eng].fillna(-99999).to_numpy()
                - single_row_t[all_eng].fillna(-99999).to_numpy()
            )
        )
    )

    # 4. Single-feature ROC-AUC check (confirms no suspicious proxy leakage near 1.0)
    single_aucs = {}
    for col in all_eng:
        valid = full_t[col].notna()
        auc = roc_auc_score(y[valid], full_t.loc[valid, col])
        auc_dir = max(auc, 1.0 - auc)
        single_aucs[col] = round(float(auc_dir), 4)

    return {
        "target_excluded": TARGET_COL not in full_t.columns,
        "id_excluded": ID_COL not in full_t.columns,
        "target_permutation_max_abs_diff": max_perm_diff,
        "single_row_batch_max_abs_diff": max_row_diff,
        "engineered_feature_count": len(all_eng),
        "single_feature_roc_auc": single_aucs,
        "max_single_feature_auc": max(single_aucs.values()),
        "leakage_free_passed": (
            max_perm_diff == 0.0
            and max_row_diff == 0.0
            and max(single_aucs.values()) < 0.90
        ),
    }


def write_feature_summary(report: dict[str, Any], out_path: Path) -> None:
    rows = "\n".join(
        f"| `{feat}` | `{meta['formula']}` | {meta['rationale']} | {report['single_feature_roc_auc'][feat]:.4f} |"
        for feat, meta in FEATURE_RATIONALE.items()
    )
    md = f"""# Phase 3: Feature Engineering & Leakage Audit

## Engineered Features ({report['engineered_feature_count']} Features Added)

| Feature | Formula | Business / Data Rationale | Single-Feature ROC-AUC |
|---|---|---|---|
{rows}

## Target-Leakage Prevention & Verification
- **Target & ID Exclusion**: `{TARGET_COL}` and `{ID_COL}` are strictly excluded inside `ChurnFeatureEngineer`.
- **Target-Permutation Invariance**: Max absolute difference when fitting with permuted `y` = `{report['target_permutation_max_abs_diff']}`.
- **Row-Local Computation**: Transforming a single row vs. full dataset yields max difference = `{report['single_row_batch_max_abs_diff']}` (zero cross-row aggregation).
- **Fold-Safe Imputation**: Any `NaN` in derived numeric features (e.g., from missing `monthly_charges` or `satisfaction_score`) is preserved until `SimpleImputer(strategy='median', add_indicator=True)` fits strictly inside each training/CV fold.
- **Max Single-Feature ROC-AUC**: `{report['max_single_feature_auc']:.4f}` (well below suspicious proxy levels).
- **Overall Leakage Audit Status**: `{'PASSED' if report['leakage_free_passed'] else 'FAILED'}`
"""
    out_path.write_text(md, encoding="utf-8")


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_DATA_PATH)
    report = verify_no_leakage(df)
    full_pre = build_feature_preprocessor(include_engineered=True)
    Xt = full_pre.fit_transform(df.drop(columns=[TARGET_COL]), df[TARGET_COL])
    report["preprocessed_matrix_shape"] = list(Xt.shape)

    (METRICS_DIR / "phase3_features_and_leakage.json").write_text(
        json.dumps({"rationale": FEATURE_RATIONALE, "leakage_verification": report}, indent=2),
        encoding="utf-8",
    )
    write_feature_summary(report, AUDIT_DIR / "phase3_feature_engineering_summary.md")
    print(f"Leakage audit passed: {report['leakage_free_passed']} | Matrix shape: {Xt.shape}")


if __name__ == "__main__":
    main()
