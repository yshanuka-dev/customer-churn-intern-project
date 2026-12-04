"""Phase 5: Global & Local Explainability (SHAP + Permutation) & Retention Simulation.

Produces:
- fig11_global_explainability.png (SHAP global importance + test permutation importance)
- fig12_local_shap_explanations.png (3 individual test-customer SHAP explanations)
- fig13_retention_simulation.png (Top-20% cumulative gains/lift + cost-benefit ROI sensitivity)
- outputs/metrics/phase5_explainability_and_simulation.json
- outputs/audit/phase5_insights_and_actions.md
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from src.phase1_audit_clean import ID_COL, TARGET_COL

ROOT_DIR = Path(__file__).resolve().parent.parent
CLEAN_DATA_PATH = ROOT_DIR / "data" / "processed" / "02_cleaned_dataset.csv"
MODEL_ARTIFACT_PATH = ROOT_DIR / "outputs" / "models" / "03_model_artifact.joblib"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"
METRICS_DIR = ROOT_DIR / "outputs" / "metrics"
AUDIT_DIR = ROOT_DIR / "outputs" / "audit"

RANDOM_STATE = 42
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"


def clean_feature_name(raw_name: str) -> str:
    """Strip ColumnTransformer prefixes for readable plots."""
    for prefix in ("num__", "bin__", "cat__"):
        if raw_name.startswith(prefix):
            return raw_name[len(prefix) :]
    return raw_name


def compute_shap_and_permutation(
    model_pipe: Any, X_train: pd.DataFrame, X_test: pd.DataFrame, y_test: pd.Series
) -> dict[str, Any]:
    """Compute TreeExplainer SHAP values on transformed X_test and raw-column permutation importance."""
    fe = model_pipe.named_steps["feature_engineer"]
    ct = model_pipe.named_steps["column_transformer"]
    clf = model_pipe.named_steps["clf"]

    X_test_fe = fe.transform(X_test)
    X_test_mat = ct.transform(X_test_fe)
    feat_names = [clean_feature_name(n) for n in ct.get_feature_names_out()]

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_test_mat)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_value = float(np.ravel(base_value)[-1])
    else:
        base_value = float(base_value)

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_df = (
        pd.DataFrame({"feature": feat_names, "mean_abs_shap": mean_abs_shap})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    perm = permutation_importance(
        model_pipe,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=20,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    perm_df = (
        pd.DataFrame(
            {
                "feature": X_test.columns,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    # Plot Fig 11: Global Explainability (SHAP + Permutation)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    top_shap = shap_df.head(15).iloc[::-1]
    axes[0].barh(top_shap["feature"], top_shap["mean_abs_shap"], color="#2b7bba", edgecolor="black")
    axes[0].set_title("Global SHAP Importance (Top 15 Transformed Features)", fontweight="bold")
    axes[0].set_xlabel("Mean |SHAP Value| (log-odds impact)")

    top_perm = perm_df.head(12).iloc[::-1]
    axes[1].barh(
        top_perm["feature"],
        top_perm["importance_mean"],
        xerr=top_perm["importance_std"],
        color="#d95f02",
        edgecolor="black",
        capsize=3,
    )
    axes[1].set_title("Permutation Importance on Test Set (ROC-AUC Drop)", fontweight="bold")
    axes[1].set_xlabel("Mean Decrease in Test ROC-AUC (20 repeats)")

    plt.suptitle("Fig 11: Global Feature Importance (SHAP & Permutation)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig11_global_explainability.png")
    plt.close(fig)

    # Select 3 distinct test customers for local explanations:
    # 1) High-risk churner (highest prob), 2) Borderline customer (nearest 0.68), 3) Low-risk retained (lowest prob among y_test==0)
    probs = model_pipe.predict_proba(X_test)[:, 1]
    high_idx = int(np.argmax(probs))
    border_idx = int(np.argmin(np.abs(probs - 0.68)))
    retained_positions = np.where(y_test.to_numpy() == 0)[0]
    low_idx = int(retained_positions[np.argmin(probs[retained_positions])])

    local_cases = [
        ("High-Risk Churned Customer", high_idx),
        ("Borderline Risk Customer", border_idx),
        ("Low-Risk Retained Customer", low_idx),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    local_details = []
    for ax, (title, idx) in zip(axes, local_cases):
        row_shap = shap_values[idx]
        order = np.argsort(np.abs(row_shap))[::-1][:10][::-1]
        names_top = [feat_names[i] for i in order]
        vals_top = [float(row_shap[i]) for i in order]
        colors = ["#d95f02" if v > 0 else "#2b7bba" for v in vals_top]

        ax.barh(names_top, vals_top, color=colors, edgecolor="black")
        ax.axvline(0, color="black", linewidth=0.9)
        cust_id = str(X_test.iloc[idx][ID_COL])
        pred_p = float(probs[idx])
        actual_y = int(y_test.iloc[idx])
        ax.set_title(
            f"{title}\n{cust_id} | P(churn)={pred_p:.3f} | Actual={actual_y}",
            fontweight="bold",
            fontsize=9.5,
        )
        ax.set_xlabel("SHAP Contribution (log-odds)")

        raw_record = X_test.iloc[idx].to_dict()
        local_details.append(
            {
                "case_label": title,
                "customer_id": cust_id,
                "predicted_prob": round(pred_p, 4),
                "actual_churn": actual_y,
                "base_value_log_odds": round(base_value, 4),
                "top_drivers": [
                    {"feature": feat_names[i], "shap_value": round(float(row_shap[i]), 4)}
                    for i in np.argsort(np.abs(row_shap))[::-1][:6]
                ],
                "profile_snapshot": {
                    k: (None if pd.isna(v) else v)
                    for k, v in raw_record.items()
                    if k
                    in {
                        "tenure_months",
                        "contract_type",
                        "internet_service",
                        "monthly_charges",
                        "monthly_usage_gb",
                        "satisfaction_score",
                        "complaints_last_12m",
                        "late_payments_last_12m",
                        "payment_method",
                    }
                },
            }
        )

    plt.suptitle(
        "Fig 12: Individual Customer SHAP Explanations (Orange = Increases Churn Risk, Blue = Reduces Risk)",
        fontsize=12.5,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig12_local_shap_explanations.png")
    plt.close(fig)

    return {
        "top_15_shap": shap_df.head(15).round(4).to_dict(orient="records"),
        "top_12_permutation": perm_df.head(12).round(4).to_dict(orient="records"),
        "local_customer_explanations": local_details,
    }


def run_retention_simulation(model_pipe: Any, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    """Simulate targeting top 20% highest-risk customers vs. random 20% outreach on untouched test set."""
    probs = model_pipe.predict_proba(X_test)[:, 1]
    n_total = len(y_test)
    n_target = int(round(0.20 * n_total))  # 48 out of 240
    total_churners = int(y_test.sum())
    base_churn_rate = float(y_test.mean())

    order = np.argsort(probs)[::-1]
    y_sorted = y_test.to_numpy()[order]
    p_sorted = probs[order]

    top20_churners_captured = int(y_sorted[:n_target].sum())
    top20_precision = top20_churners_captured / n_target
    top20_capture_recall = top20_churners_captured / total_churners

    # Random 20% baseline (exact expectation + 2,000 Monte Carlo draws for empirical CI)
    rng = np.random.default_rng(RANDOM_STATE)
    random_expected_churners = 0.20 * total_churners
    mc_captures = np.array(
        [rng.choice(y_test.to_numpy(), size=n_target, replace=False).sum() for _ in range(2000)]
    )

    lift_at_20 = top20_precision / base_churn_rate
    extra_churners_captured = top20_churners_captured - random_expected_churners

    # Cost-Benefit Assumptions (clearly documented hypotheticals)
    contact_cost_per_customer = 20.0
    retained_customer_value = 400.0
    assumed_save_rate = 0.25

    def calc_roi(captured_churners: float, contacted: int, save_rate: float) -> dict[str, float]:
        saved = captured_churners * save_rate
        gross_benefit = saved * retained_customer_value
        total_cost = contacted * contact_cost_per_customer
        net_benefit = gross_benefit - total_cost
        roi_pct = (net_benefit / total_cost) * 100.0 if total_cost > 0 else 0.0
        return {
            "expected_customers_saved": round(float(saved), 2),
            "gross_retained_value_usd": round(float(gross_benefit), 2),
            "outreach_cost_usd": round(float(total_cost), 2),
            "net_benefit_usd": round(float(net_benefit), 2),
            "roi_pct": round(float(roi_pct), 1),
        }

    model_roi = calc_roi(top20_churners_captured, n_target, assumed_save_rate)
    random_roi = calc_roi(random_expected_churners, n_target, assumed_save_rate)

    save_rates = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
    sensitivity = []
    for sr in save_rates:
        m_s = calc_roi(top20_churners_captured, n_target, sr)
        r_s = calc_roi(random_expected_churners, n_target, sr)
        sensitivity.append(
            {
                "save_rate": sr,
                "model_net_benefit_usd": m_s["net_benefit_usd"],
                "random_net_benefit_usd": r_s["net_benefit_usd"],
                "incremental_net_gain_usd": round(
                    m_s["net_benefit_usd"] - r_s["net_benefit_usd"], 2
                ),
            }
        )

    # Decile capture / cumulative gains table
    decile_rows = []
    for pct in [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
        k = int(round(pct / 100.0 * n_total))
        cap = int(y_sorted[:k].sum())
        decile_rows.append(
            {
                "population_pct": pct,
                "customers_contacted": k,
                "churners_captured": cap,
                "capture_rate_pct": round(cap / total_churners * 100.0, 2),
                "precision_pct": round(cap / k * 100.0, 2),
                "lift": round((cap / k) / base_churn_rate, 3),
            }
        )

    # Plot Fig 13: Retention Simulation
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    pcts = [0] + [r["population_pct"] for r in decile_rows]
    cap_model = [0] + [r["capture_rate_pct"] for r in decile_rows]
    axes[0].plot(pcts, cap_model, marker="o", linewidth=2.3, color="#d95f02", label="XGBoost Risk Ranking")
    axes[0].plot([0, 100], [0, 100], "k--", linewidth=1.2, label="Random Outreach Baseline")
    axes[0].axvline(20, color="#2b7bba", linestyle="-.", linewidth=1.4, label="Top 20% Capacity Limit")
    axes[0].scatter([20], [top20_capture_recall * 100], color="#2b7bba", s=90, zorder=5)
    axes[0].annotate(
        f"Top 20%: {top20_churners_captured}/{n_target} churners\n({top20_precision*100:.1f}% precision, {lift_at_20:.2f}x lift)",
        xy=(20, top20_capture_recall * 100),
        xytext=(34, 34),
        arrowprops={"arrowstyle": "->", "color": "#2b7bba"},
        fontsize=8.5,
        fontweight="bold",
    )
    axes[0].set_title("Cumulative Churn Capture (Test Set, n=240)", fontweight="bold")
    axes[0].set_xlabel("% of Customers Contacted")
    axes[0].set_ylabel("% of Actual Churners Captured")
    axes[0].legend(fontsize=8, loc="lower right")

    sr_pcts = [int(r["save_rate"] * 100) for r in sensitivity]
    axes[1].plot(
        sr_pcts,
        [r["model_net_benefit_usd"] for r in sensitivity],
        marker="o",
        linewidth=2.3,
        color="#1b9e77",
        label="Top-20% Model Targeting",
    )
    axes[1].plot(
        sr_pcts,
        [r["random_net_benefit_usd"] for r in sensitivity],
        marker="s",
        linewidth=2.0,
        linestyle="--",
        color="#7570b3",
        label="Random 20% Targeting",
    )
    axes[1].set_title("Net Retention Value Sensitivity (Cost=$20, LTV=$400)", fontweight="bold")
    axes[1].set_xlabel("Assumed Intervention Save Rate (%)")
    axes[1].set_ylabel("Net Benefit on Test Cohort ($)")
    axes[1].legend(fontsize=8.5)

    plt.suptitle("Fig 13: Top-20% Retention Outreach Lift & Cost-Benefit Simulation", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig13_retention_simulation.png")
    plt.close(fig)

    return {
        "test_cohort_size": n_total,
        "test_total_churners": total_churners,
        "test_base_churn_rate": round(base_churn_rate, 4),
        "top20_customers_contacted": n_target,
        "top20_cutoff_prob": round(float(p_sorted[n_target - 1]), 4),
        "top20_churners_captured": top20_churners_captured,
        "top20_precision": round(float(top20_precision), 4),
        "top20_capture_recall": round(float(top20_capture_recall), 4),
        "random20_expected_churners": round(float(random_expected_churners), 2),
        "random20_mc_mean": round(float(mc_captures.mean()), 2),
        "random20_mc_std": round(float(mc_captures.std()), 2),
        "lift_at_20pct": round(float(lift_at_20), 4),
        "extra_churners_captured_vs_random": round(float(extra_churners_captured), 2),
        "assumptions": {
            "contact_cost_per_customer_usd": contact_cost_per_customer,
            "retained_customer_value_usd": retained_customer_value,
            "baseline_save_rate": assumed_save_rate,
        },
        "model_roi_at_25pct_save": model_roi,
        "random_roi_at_25pct_save": random_roi,
        "incremental_net_benefit_vs_random_usd": round(
            model_roi["net_benefit_usd"] - random_roi["net_benefit_usd"], 2
        ),
        "save_rate_sensitivity": sensitivity,
        "decile_lift_table": decile_rows,
    }


def write_final_insights_md(
    expl: dict[str, Any], sim: dict[str, Any], out_path: Path
) -> None:
    local_lines = "\n".join(
        f"- **{c['case_label']} (`{c['customer_id']}`)**: `P(churn) = {c['predicted_prob']:.3f}`, actual = `{c['actual_churn']}`. Top drivers: "
        + ", ".join(f"`{d['feature']}` ({d['shap_value']:+.3f})" for d in c["top_drivers"][:4])
        for c in expl["local_customer_explanations"]
    )

    md = f"""# Phase 5: Explainability, Retention Simulation & Action Plan

## 1. Global & Local Explainability (Association vs. Causation)
- **Top Global Predictors (SHAP + Permutation)**: `monthly_usage_gb`, `usage_per_dollar`, `contract_type_Month-to-month`, `satisfaction_score`, `late_payments_last_12m`, `is_month_to_month_fiber`, `tenure_months`, and `complaints_last_12m` dominate risk ranking.
- **Individual Customer Explanations (Test Cohort)**:
{local_lines}
- **Association vs. Causation Guardrail**: SHAP and permutation importance measure *predictive association* inside the model, not causal treatment effect. For example, high `monthly_usage_gb` strongly signals elevated churn risk, likely because heavy users hit network throttling or pricing friction—restricting usage would worsen churn, whereas proactive tier upgrades or quality checks address the underlying experience.

## 2. Top-20% Retention Intervention Simulation (Untouched Test Set, n={sim['test_cohort_size']})
- **Top-20% Capacity (`{sim['top20_customers_contacted']}` customers, cutoff `P >= {sim['top20_cutoff_prob']:.4f}`)**:
  - **Model targeting captures**: `{sim['top20_churners_captured']}` actual churners (`{sim['top20_precision']*100:.2f}%` precision; `{sim['top20_capture_recall']*100:.2f}%` of all churners; **{sim['lift_at_20pct']:.2f}x lift** over the `{sim['test_base_churn_rate']*100:.2f}%` base rate).
  - **Random 20% targeting captures**: `{sim['random20_expected_churners']}` expected churners (MC mean `{sim['random20_mc_mean']} ± {sim['random20_mc_std']}`).
  - **Incremental capture**: `+{sim['extra_churners_captured_vs_random']}` additional true churners reached at zero extra outreach volume.
- **Cost–Benefit Simulation (Hypothetical: `$20` contact cost, `$400` retained-customer value, `25%` assumed save rate)**:
  - **Model Top-20%**: `{sim['model_roi_at_25pct_save']['expected_customers_saved']}` saved -> `${sim['model_roi_at_25pct_save']['gross_retained_value_usd']:.0f}` gross value − `${sim['model_roi_at_25pct_save']['outreach_cost_usd']:.0f}` cost = **`${sim['model_roi_at_25pct_save']['net_benefit_usd']:.0f}` net benefit** (`{sim['model_roi_at_25pct_save']['roi_pct']}%` ROI).
  - **Random 20%**: `{sim['random_roi_at_25pct_save']['expected_customers_saved']}` saved -> **`${sim['random_roi_at_25pct_save']['net_benefit_usd']:.0f}` net benefit**.
  - **Incremental Net Value**: **`+${sim['incremental_net_benefit_vs_random_usd']:.0f}`** per `240`-customer cohort (scales to `~+${(sim['incremental_net_benefit_vs_random_usd']/240*1000):.0f}` per `1,000` customers).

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
"""
    out_path.write_text(md, encoding="utf-8")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_DATA_PATH)
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    model_pipe = joblib.load(MODEL_ARTIFACT_PATH)
    expl = compute_shap_and_permutation(model_pipe, X_train, X_test, y_test)
    sim = run_retention_simulation(model_pipe, X_test, y_test)

    payload = {"explainability": expl, "retention_simulation": sim}
    (METRICS_DIR / "phase5_explainability_and_simulation.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    write_final_insights_md(expl, sim, AUDIT_DIR / "phase5_insights_and_actions.md")

    print(
        f"Top-20% captured {sim['top20_churners_captured']}/{sim['top20_customers_contacted']} "
        f"churners ({sim['top20_precision']*100:.2f}% precision, {sim['lift_at_20pct']:.2f}x lift) "
        f"vs random {sim['random20_expected_churners']}"
    )
    print(f"Incremental net benefit vs random (25% save rate): +${sim['incremental_net_benefit_vs_random_usd']:.2f}")


if __name__ == "__main__":
    main()
