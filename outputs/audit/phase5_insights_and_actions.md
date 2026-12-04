# Phase 5: Explainability, Retention Simulation & Action Plan

## 1. Global & Local Explainability (Association vs. Causation)
- **Top Global Predictors (SHAP + Permutation)**: `monthly_usage_gb`, `usage_per_dollar`, `contract_type_Month-to-month`, `satisfaction_score`, `late_payments_last_12m`, `is_month_to_month_fiber`, `tenure_months`, and `complaints_last_12m` dominate risk ranking.
- **Individual Customer Explanations (Test Cohort)**:
- **High-Risk Churned Customer (`CUST101045`)**: `P(churn) = 0.994`, actual = `1`. Top drivers: `monthly_usage_gb` (+2.536), `usage_per_dollar` (+0.302), `contract_type_Month-to-month` (-0.207), `satisfaction_score` (+0.198)
- **Borderline Risk Customer (`CUST100980`)**: `P(churn) = 0.678`, actual = `0`. Top drivers: `monthly_usage_gb` (-1.859), `satisfaction_score` (+0.454), `contract_type_Month-to-month` (+0.310), `net_monthly_charge` (+0.216)
- **Low-Risk Retained Customer (`CUST101087`)**: `P(churn) = 0.201`, actual = `0`. Top drivers: `monthly_usage_gb` (-1.850), `satisfaction_score` (-0.580), `contract_type_Month-to-month` (-0.277), `net_monthly_charge` (-0.228)
- **Association vs. Causation Guardrail**: SHAP and permutation importance measure *predictive association* inside the model, not causal treatment effect. For example, high `monthly_usage_gb` strongly signals elevated churn risk, likely because heavy users hit network throttling or pricing friction—restricting usage would worsen churn, whereas proactive tier upgrades or quality checks address the underlying experience.

## 2. Top-20% Retention Intervention Simulation (Untouched Test Set, n=240)
- **Top-20% Capacity (`48` customers, cutoff `P >= 0.9901`)**:
  - **Model targeting captures**: `48` actual churners (`100.00%` precision; `23.19%` of all churners; **1.16x lift** over the `86.25%` base rate).
  - **Random 20% targeting captures**: `41.4` expected churners (MC mean `41.37 ± 2.1`).
  - **Incremental capture**: `+6.6` additional true churners reached at zero extra outreach volume.
- **Cost–Benefit Simulation (Hypothetical: `$20` contact cost, `$400` retained-customer value, `25%` assumed save rate)**:
  - **Model Top-20%**: `12.0` saved -> `$4800` gross value − `$960` cost = **`$3840` net benefit** (`400.0%` ROI).
  - **Random 20%**: `10.35` saved -> **`$3180` net benefit**.
  - **Incremental Net Value**: **`+$660`** per `240`-customer cohort (scales to `~+$2750` per `1,000` customers).

## 3. Proposed Retention Actions (Evidence vs. Business Assumptions)
1. **High-Usage Tier Upgrade & Congestion Check (`>70 GB/mo`, especially Fiber/DSL)**
   - *Data Evidence*: Churn jumps from `60.1%` (`<=40 GB`) to `99.4%` (`70–100 GB`) and `monthly_usage_gb` / `usage_per_dollar` are top SHAP drivers.
   - *Business Assumption*: Offering high-usage customers proactive speed/cap optimization or unlimited-tier migration will reduce friction-driven departures at a net positive margin.
2. **Contract Migration Incentives for `Month-to-month + Fiber optic` Customers**
   - *Data Evidence*: `Month-to-month` churn is `91.2%` overall and `93.8%` on `Fiber optic`, versus `79.2%–79.4%` on annual/two-year contracts (`70.0%` at `>36m` tenure).
   - *Business Assumption*: Targeted 12-month loyalty discounts (`~10–15%`) convert high-risk month-to-month subscribers into multi-quarter retention without eroding margin.
3. **Early Billing-Delinquency Intervention (`2+` Late Payments & Electronic Check)**
   - *Data Evidence*: Churn jumps from `84.1%–85.5%` (`0–1` late payments) to `92.8%–93.0%` (`2+` late payments), reaching `95.7%` on `Electronic check`.
   - *Business Assumption*: Automated autopay/credit-card enrollment reminders and grace-period payment plans reduce involuntary and friction-driven churn.
4. **Closed-Loop Service Recovery for Multi-Complaint / Low-Satisfaction Accounts**
   - *Data Evidence*: Customers with `>=3` complaints churn at `95.1%`, and `satisfaction_score <= 4` churns at `93.1%`; `service_friction_index` is a key predictive driver.
   - *Business Assumption*: Priority support outreach within 48 hours of a 2nd complaint or low CSAT survey improves recovery rates above the baseline `25%` save assumption.
