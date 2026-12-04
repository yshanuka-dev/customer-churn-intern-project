# Phase 1: Data Audit & Preparation Summary

## 1. Dataset Overview
- **Source file**: `customer_churn_advanced_dataset.csv`
- **Dimensions**: 1200 rows x 20 columns
- **Identifier**: `customer_id` (1,200 unique IDs, 0 duplicates; excluded from model features)
- **Target (`churn`)**:
  - `1` (Churned): 1036 (86.33%)
  - `0` (Retained): 164 (13.67%)
  - **Imbalance Ratio**: 6.32:1 (retained customers are the minority class)

## 2. Missing Data Audit
- Total rows with 0 missing values: 1068
- Rows with 1 missing value: 126
- Rows with 2 missing values: 6
- `monthly_charges`: 30 missing (2.5%)
- `total_charges`: 24 missing (2.0%)
- `satisfaction_score`: 48 missing (4.0%)
- `monthly_usage_gb`: 36 missing (3.0%)

## 3. Validity & Cross-Field Consistency Checks
- Duplicate rows: 0
- Out-of-range values (age, tenure, charges, satisfaction, usage, discount): **0** across all numeric domain checks
- `senior_citizen == 1` with `age < 60`: **143** rows (and `senior_citizen == 0` with `age >= 65`: **170** rows) — `senior_citizen` appears decoupled from `age` in the source data; preserved without modification and flagged for EDA/feature review.
- `internet_service == 'No'` with `monthly_usage_gb > 0`: **147** rows; with `tech_support == 'Yes'`: **56** rows — likely reflects bundled/non-fiber data usage or synthetic attribute independence; retained for modeling.

## 4. Outlier & Billing-Ratio Findings
- `monthly_charges`: 12 IQR outliers (bounds `[5.62, 135.82]`, observed `[20.0, 235.01]`)
- `total_charges`: 14 IQR outliers (bounds `[-2829.97, 7701.22]`, observed `[22.73, 8853.76]`)
- `complaints_last_12m`: 41 IQR outliers (bounds `[-1.5, 2.5]`, observed `[0.0, 5.0]`)
- `late_payments_last_12m`: 57 IQR outliers (bounds `[-1.5, 2.5]`, observed `[0.0, 4.0]`)
- `satisfaction_score`: 4 IQR outliers (bounds `[2.0, 11.6]`, observed `[1.0, 10.0]`)
- `monthly_usage_gb`: 5 IQR outliers (bounds `[-31.05, 161.55]`, observed `[2.0, 466.9]`)
- `discount_pct`: 2 IQR outliers (bounds `[-11.6, 28.87]`, observed `[0.0, 32.89]`)
- **Billing ratio** (`total_charges / (monthly_charges * tenure_months)`): median = `1.0016`, range = `[0.2414, 1.1498]`.
  - **5 extreme charge-spike rows** have ratio `< 0.50` (`monthly_charges` between `185.81` and `235.01`).
  - **4 extreme usage rows** have `monthly_usage_gb > 300` (`353.3` to `466.9` GB; 100% churned).

## 5. Documented Cleaning Decisions (`02_cleaned_dataset.csv`)
1. **No silent deletions**: All 1,200 observations are preserved (`0` dropped). Extreme charge/usage rows are retained for EDA investigation and Phase 4 outlier-sensitivity testing.
2. **String & type standardization**: Whitespace stripped on all string columns; explicit `int64`/`float64` dtypes enforced.
3. **Leakage-free missing value strategy**: Raw `NaN` values are preserved in `02_cleaned_dataset.csv` alongside a deterministic `missing_feature_count` column. Median/mode imputation with missingness indicators (`SimpleImputer(..., add_indicator=True)`) is encapsulated inside the `ColumnTransformer` (`build_preprocessor()`) so statistics are learned strictly within training folds.
