# Phase 3: Feature Engineering & Leakage Audit

## Engineered Features (10 Features Added)

| Feature | Formula | Business / Data Rationale | Single-Feature ROC-AUC |
|---|---|---|---|
| `charge_per_tenure` | `total_charges / tenure_months` | Estimates historical average monthly spend; smooths single-month billing noise. | 0.5611 |
| `charge_spike_ratio` | `monthly_charges / (total_charges / tenure_months)` | Measures current bill relative to historical monthly average to capture sudden price hikes or billing shocks. | 0.5448 |
| `net_monthly_charge` | `monthly_charges * (1 - discount_pct / 100)` | Captures effective post-discount out-of-pocket monthly cost burden. | 0.5648 |
| `payment_risk_index` | `late_payments_last_12m + 1 * (payment_method == 'Electronic check')` | Combines delinquency history with high-friction non-autopay/electronic-check billing. | 0.5612 |
| `complaint_intensity` | `complaints_last_12m / min(tenure_months, 12)` | Normalizes complaint frequency by active months in the trailing 12-month window. | 0.5425 |
| `service_friction_index` | `complaints_last_12m * (10 - satisfaction_score)` | Interaction capturing compounding churn risk when high complaints coincide with low satisfaction. | 0.5578 |
| `usage_per_dollar` | `monthly_usage_gb / monthly_charges` | Measures data utilization per dollar spent; captures heavy-usage congestion/value mismatch. | 0.7782 |
| `high_delinquency_flag` | `1 if late_payments_last_12m >= 2 else 0` | Encodes the EDA-observed step-jump in churn (~92.8%-93.0%) once late payments reach 2+. | 0.5543 |
| `support_coverage_count` | `(support_plan == 'Yes') + (tech_support == 'Yes')` | Counts active support protections (0, 1, or 2) available to resolve service issues. | 0.5057 |
| `is_month_to_month_fiber` | `1 if (contract_type == 'Month-to-month' and internet_service == 'Fiber optic') else 0` | Captures the highest-risk EDA segment (93.8% churn) combining zero contract lock-in with Fiber optic. | 0.5988 |

## Target-Leakage Prevention & Verification
- **Target & ID Exclusion**: `churn` and `customer_id` are strictly excluded inside `ChurnFeatureEngineer`.
- **Target-Permutation Invariance**: Max absolute difference when fitting with permuted `y` = `0.0`.
- **Row-Local Computation**: Transforming a single row vs. full dataset yields max difference = `0.0` (zero cross-row aggregation).
- **Fold-Safe Imputation**: Any `NaN` in derived numeric features (e.g., from missing `monthly_charges` or `satisfaction_score`) is preserved until `SimpleImputer(strategy='median', add_indicator=True)` fits strictly inside each training/CV fold.
- **Max Single-Feature ROC-AUC**: `0.7782` (well below suspicious proxy levels).
- **Overall Leakage Audit Status**: `PASSED`
