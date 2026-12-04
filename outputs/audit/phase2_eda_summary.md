# Phase 2: Exploratory Data Analysis (EDA) Summary

## Visualizations Created (`outputs/figures/`)
1. `fig01_target_and_missingness.png` — Target class imbalance (`86.33%` churn vs. `13.67%` retained) and missing-data rates (`2.0%–4.0%`).
2. `fig02_categorical_churn_drivers.png` — Churn rates with 95% Wilson confidence intervals across `contract_type`, `internet_service`, `payment_method`, and `support_plan`.
3. `fig03_tenure_charges_distributions.png` — Tenure bands, monthly-charge bands, and total-charges distributions by churn outcome.
4. `fig04_usage_nonlinear_churn.png` — Nonlinear usage curve showing sharp risk escalation between `20–70 GB` and near-total churn (`~99%`) above `70 GB`.
5. `fig05_satisfaction_complaints_late_payments.png` — Churn progression across satisfaction bands, complaint counts (`3–5` complaints -> `95.1%`), and late payments (`2+` late payments -> `92.8%–93.0%`).
6. `fig06_interaction_heatmaps.png` — Two-way risk matrices: `contract_type x internet_service`, `contract_type x tenure_band`, and `payment_method x delinquency`.
7. `fig07_correlation_and_unusual_cases.png` — Spearman correlation matrix and billing-anomaly scatter plot (`5` customers with `total_charges / expected < 0.50`).
8. `fig08_regional_and_demographic_check.png` — Regional churn spread (`81.2%` Central to `91.2%` Southern) and `senior_citizen` vs. `age` audit.

## Key Empirical Findings & Unusual-Case Assessment
- **Dominant nonlinear usage driver**: Spearman `r` with churn for `monthly_usage_gb` is `0.42`. Churn climbs from `60.1%` (`<=40 GB`) to `87.3%` (`40–70 GB`) and saturates at `99.4%` (`70–100 GB`) and `98.9%` (`>100 GB`).
- **Contract lock-in & service tier**: `Month-to-month` churn is `91.2%` vs. `79.2%` (`One year`) and `79.4%` (`Two year`); `Month-to-month + Fiber optic` reaches `93.8%`, whereas `Two year` at `>36m` tenure drops to `70.0%`.
- **Friction & delinquency thresholds**: `late_payments_last_12m >= 2` produces a step-jump to `92.8%–93.0%` churn (`95.7%` with `Electronic check`); `complaints_last_12m >= 3` reaches `95.1%`; `satisfaction_score <= 4` reaches `93.1%`.
- **Unusual observations — Errors vs. Legitimate Cases**:
  - *5 billing-spike rows* (`monthly_charges` `$185.81–$235.01`, billing ratio `0.24–0.36`): Legitimate recent plan upgrades or billing anomalies (3 churned, 2 retained); retained for modeling and tested in Phase 4 outlier sensitivity.
  - *4 extreme-usage rows* (`353.3–466.9 GB`, 100% churned): Plausible heavy-user tail consistent with the monotonic usage-churn pattern; retained.
  - *`senior_citizen` vs. `age` decoupling* & *`internet_service == 'No'` with usage*: Likely reflects legacy flag coding or bundled non-fiber services; preserved without fabrication and evaluated objectively by model feature importance.
