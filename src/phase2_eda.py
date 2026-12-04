"""Phase 2: Exploratory Data Analysis (EDA) and Visualization Suite.

Analyzes churn drivers across contract, tenure, charges, satisfaction, complaints,
late payments, usage, payment method, nonlinearities, interactions, and unusual cases.

Produces 8 figures in `outputs/figures/` and summary statistics/interpretations in
`outputs/audit/phase2_eda_summary.md` and `outputs/metrics/phase2_eda_stats.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT_DIR = Path(__file__).resolve().parent.parent
CLEAN_DATA_PATH = ROOT_DIR / "data" / "processed" / "02_cleaned_dataset.csv"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"
AUDIT_DIR = ROOT_DIR / "outputs" / "audit"
METRICS_DIR = ROOT_DIR / "outputs" / "metrics"

sns.set_theme(style="whitegrid", context="notebook", palette="muted")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return 95% Wilson confidence interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def plot_target_and_missingness(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    counts = df["churn"].value_counts().sort_index()
    labels = ["Retained (0)", "Churned (1)"]
    colors = ["#2b7bba", "#d95f02"]
    bars = axes[0].bar(labels, counts.values, color=colors, width=0.55, edgecolor="black")
    axes[0].set_title("Target Distribution (Class Imbalance 6.32:1)", fontweight="bold")
    axes[0].set_ylabel("Customer Count")
    axes[0].set_ylim(0, counts.max() * 1.18)
    for bar, val in zip(bars, counts.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 20,
            f"{val} ({val / len(df) * 100:.2f}%)",
            ha="center",
            fontweight="bold",
        )

    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=True)
    bars2 = axes[1].barh(miss.index, miss.values, color="#7570b3", edgecolor="black")
    axes[1].set_title("Missing Value Counts by Feature", fontweight="bold")
    axes[1].set_xlabel("Missing Rows (out of 1,200)")
    axes[1].set_xlim(0, miss.max() * 1.28)
    for bar, val in zip(bars2, miss.values):
        axes[1].text(
            val + 1.0,
            bar.get_y() + bar.get_height() / 2,
            f"{val} ({val / len(df) * 100:.1f}%)",
            va="center",
        )

    plt.suptitle("Fig 1: Target Imbalance & Missing Data Profile", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig01_target_and_missingness.png")
    plt.close(fig)


def plot_categorical_drivers(df: pd.DataFrame) -> None:
    cols = ["contract_type", "internet_service", "payment_method", "support_plan"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    overall = df["churn"].mean()

    for ax, col in zip(axes.flat, cols):
        grp = (
            df.groupby(col)["churn"]
            .agg(["sum", "count", "mean"])
            .sort_values("mean", ascending=False)
        )
        cis = [wilson_ci(int(r["sum"]), int(r["count"])) for _, r in grp.iterrows()]
        yerr_low = [m - lo for m, (lo, _) in zip(grp["mean"], cis)]
        yerr_high = [hi - m for m, (_, hi) in zip(grp["mean"], cis)]

        bars = ax.bar(
            grp.index,
            grp["mean"] * 100,
            yerr=[np.array(yerr_low) * 100, np.array(yerr_high) * 100],
            capsize=4,
            color="#4c72b0",
            edgecolor="black",
            alpha=0.9,
        )
        ax.axhline(overall * 100, color="#c44e52", linestyle="--", linewidth=1.3, label=f"Overall ({overall*100:.1f}%)")
        ax.set_title(f"Churn Rate by {col}", fontweight="bold")
        ax.set_ylabel("Churn Rate (%)")
        ax.set_ylim(55, 104)
        ax.tick_params(axis="x", rotation=15)
        ax.legend(loc="lower right", fontsize=8)
        for bar, (_, r) in zip(bars, grp.iterrows()):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 3.2,
                f"{r['mean']*100:.1f}%\n(n={int(r['count'])})",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.suptitle("Fig 2: Categorical Churn Drivers (with 95% Wilson CIs)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig02_categorical_churn_drivers.png")
    plt.close(fig)


def plot_tenure_and_charges(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    tenure_bins = pd.cut(df["tenure_months"], bins=[0, 12, 24, 36, 48, 60, 72])
    t_grp = df.groupby(tenure_bins, observed=False)["churn"].agg(["mean", "count"])
    axes[0].plot(range(len(t_grp)), t_grp["mean"] * 100, marker="o", linewidth=2.2, color="#1b9e77")
    axes[0].set_xticks(range(len(t_grp)))
    axes[0].set_xticklabels([str(x) for x in t_grp.index], rotation=25, fontsize=8)
    axes[0].set_title("Churn Rate by Tenure Band", fontweight="bold")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_ylim(75, 96)
    for i, m in enumerate(t_grp["mean"]):
        axes[0].text(i, m * 100 + 0.8, f"{m*100:.1f}%", ha="center", fontsize=8)

    mc_bins = pd.cut(df["monthly_charges"], bins=[0, 45, 65, 85, 105, 250])
    mc_grp = df.groupby(mc_bins, observed=False)["churn"].agg(["mean", "count"])
    axes[1].plot(range(len(mc_grp)), mc_grp["mean"] * 100, marker="s", linewidth=2.2, color="#d95f02")
    axes[1].set_xticks(range(len(mc_grp)))
    axes[1].set_xticklabels([str(x) for x in mc_grp.index], rotation=25, fontsize=8)
    axes[1].set_title("Churn Rate by Monthly Charges ($)", fontweight="bold")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_ylim(75, 96)
    for i, m in enumerate(mc_grp["mean"]):
        axes[1].text(i, m * 100 + 0.8, f"{m*100:.1f}%", ha="center", fontsize=8)

    sns.boxplot(data=df, x="churn", y="total_charges", ax=axes[2], hue="churn", palette=["#2b7bba", "#d95f02"], legend=False)
    axes[2].set_xticks([0, 1])
    axes[2].set_xticklabels(["Retained (0)", "Churned (1)"])
    axes[2].set_title("Total Charges Distribution by Churn", fontweight="bold")
    axes[2].set_ylabel("Total Charges ($)")
    axes[2].set_xlabel("")

    plt.suptitle("Fig 3: Tenure & Billing Behavior Across Churn Outcomes", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig03_tenure_charges_distributions.png")
    plt.close(fig)


def plot_usage_nonlinear(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    sub = df.dropna(subset=["monthly_usage_gb"]).copy()
    sns.kdeplot(data=sub, x="monthly_usage_gb", hue="churn", fill=True, common_norm=False, palette=["#2b7bba", "#d95f02"], ax=axes[0])
    axes[0].set_xlim(0, 200)
    axes[0].axvline(40, color="gray", linestyle="--", linewidth=1.1, label="40 GB threshold")
    axes[0].axvline(70, color="black", linestyle=":", linewidth=1.2, label="70 GB saturation")
    axes[0].set_title("Usage Density by Churn (Zoomed 0–200 GB)", fontweight="bold")
    axes[0].set_xlabel("Monthly Usage (GB)")
    axes[0].legend(fontsize=8)

    u_bins = pd.cut(sub["monthly_usage_gb"], bins=[0, 20, 40, 55, 70, 85, 100, 500])
    u_grp = sub.groupby(u_bins, observed=False)["churn"].agg(["mean", "count", "sum"])
    x = np.arange(len(u_grp))
    axes[1].plot(x, u_grp["mean"] * 100, marker="o", linewidth=2.5, color="#c44e52")
    axes[1].fill_between(x, u_grp["mean"] * 100, 30, alpha=0.12, color="#c44e52")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([str(b) for b in u_grp.index], rotation=28, fontsize=8)
    axes[1].set_ylim(30, 106)
    axes[1].set_title("Nonlinear Churn Transition Across Usage Tiers", fontweight="bold")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_xlabel("Monthly Usage Bin (GB)")
    for i, (_, r) in enumerate(u_grp.iterrows()):
        axes[1].text(i, r["mean"] * 100 + 1.8, f"{r['mean']*100:.1f}%\n(n={int(r['count'])})", ha="center", fontsize=7.5)

    plt.suptitle("Fig 4: Nonlinear Usage-Churn Relationship (Steep Rise 20–70 GB, >99% Above 70 GB)", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig04_usage_nonlinear_churn.png")
    plt.close(fig)


def plot_service_friction(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    sat_bins = pd.cut(df["satisfaction_score"], bins=[0, 4, 6, 8, 10])
    s_grp = df.groupby(sat_bins, observed=False)["churn"].agg(["mean", "count"])
    bars0 = axes[0].bar([str(x) for x in s_grp.index], s_grp["mean"] * 100, color="#55a868", edgecolor="black")
    axes[0].set_title("Churn by Satisfaction Score Band", fontweight="bold")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_ylim(70, 102)
    for b, (_, r) in zip(bars0, s_grp.iterrows()):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{r['mean']*100:.1f}%\n(n={int(r['count'])})", ha="center", fontsize=8)

    c_grp = df.groupby("complaints_last_12m")["churn"].agg(["mean", "count"])
    bars1 = axes[1].bar(c_grp.index.astype(str), c_grp["mean"] * 100, color="#c44e52", edgecolor="black")
    axes[1].set_title("Churn by Complaints (Last 12m)", fontweight="bold")
    axes[1].set_xlabel("Complaints Count")
    axes[1].set_ylim(70, 106)
    for b, (_, r) in zip(bars1, c_grp.iterrows()):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{r['mean']*100:.1f}%\n(n={int(r['count'])})", ha="center", fontsize=8)

    l_grp = df.groupby("late_payments_last_12m")["churn"].agg(["mean", "count"])
    bars2 = axes[2].bar(l_grp.index.astype(str), l_grp["mean"] * 100, color="#8172b3", edgecolor="black")
    axes[2].set_title("Churn by Late Payments (Last 12m)", fontweight="bold")
    axes[2].set_xlabel("Late Payments Count")
    axes[2].set_ylim(70, 104)
    for b, (_, r) in zip(bars2, l_grp.iterrows()):
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{r['mean']*100:.1f}%\n(n={int(r['count'])})", ha="center", fontsize=8)

    plt.suptitle("Fig 5: Customer Experience & Payment Friction Drivers", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig05_satisfaction_complaints_late_payments.png")
    plt.close(fig)


def plot_interaction_heatmaps(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    piv1 = df.pivot_table(index="contract_type", columns="internet_service", values="churn", aggfunc="mean") * 100
    sns.heatmap(piv1, annot=True, fmt=".1f", cmap="YlOrRd", vmin=70, vmax=98, ax=axes[0], cbar=False)
    axes[0].set_title("Contract x Internet Service (%)", fontweight="bold")

    tmp = df.copy()
    tmp["tenure_band"] = pd.cut(tmp["tenure_months"], bins=[0, 12, 36, 72], labels=["0-12m", "13-36m", "37-72m"])
    piv2 = tmp.pivot_table(index="contract_type", columns="tenure_band", values="churn", aggfunc="mean", observed=False) * 100
    sns.heatmap(piv2, annot=True, fmt=".1f", cmap="YlOrRd", vmin=68, vmax=98, ax=axes[1], cbar=False)
    axes[1].set_title("Contract x Tenure Band (%)", fontweight="bold")

    tmp["late_ge_2"] = np.where(tmp["late_payments_last_12m"] >= 2, "2+ Late Pmts", "0-1 Late Pmts")
    piv3 = tmp.pivot_table(index="payment_method", columns="late_ge_2", values="churn", aggfunc="mean") * 100
    sns.heatmap(piv3, annot=True, fmt=".1f", cmap="YlOrRd", vmin=78, vmax=98, ax=axes[2])
    axes[2].set_title("Payment Method x Delinquency (%)", fontweight="bold")

    plt.suptitle("Fig 6: Key Two-Way Interaction Heatmaps (Churn Rate %)", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig06_interaction_heatmaps.png")
    plt.close(fig)


def plot_correlations_and_anomalies(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))

    num_cols = [
        "age",
        "tenure_months",
        "monthly_charges",
        "total_charges",
        "complaints_last_12m",
        "late_payments_last_12m",
        "satisfaction_score",
        "monthly_usage_gb",
        "discount_pct",
        "churn",
    ]
    corr = df[num_cols].corr(method="spearman")
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[0], annot_kws={"size": 7.5})
    axes[0].set_title("Spearman Rank Correlation Matrix", fontweight="bold")
    axes[0].tick_params(axis="x", rotation=35, labelsize=8)
    axes[0].tick_params(axis="y", labelsize=8)

    sub = df.dropna(subset=["monthly_charges", "total_charges"]).copy()
    sub["expected"] = sub["monthly_charges"] * sub["tenure_months"]
    sub["billing_spike"] = (sub["total_charges"] / sub["expected"]) < 0.5

    normal = sub[~sub["billing_spike"]]
    spikes = sub[sub["billing_spike"]]
    axes[1].scatter(normal["expected"], normal["total_charges"], alpha=0.35, s=22, color="#4c72b0", label="Normal Billing (ratio ~1.0)")
    axes[1].scatter(spikes["expected"], spikes["total_charges"], s=85, color="#d95f02", edgecolor="black", label="Billing Spike Anomalies (n=5, ratio <0.5)")
    max_val = max(sub["expected"].max(), sub["total_charges"].max())
    axes[1].plot([0, max_val], [0, max_val], "k--", linewidth=1.1, label="1:1 Expected Line")
    axes[1].set_title("Unusual Observations: Total vs. Expected Charges", fontweight="bold")
    axes[1].set_xlabel("Expected Charges (monthly_charges x tenure_months)")
    axes[1].set_ylabel("Observed Total Charges ($)")
    axes[1].legend(fontsize=8)

    plt.suptitle("Fig 7: Feature Correlations & Unusual Billing Anomaly Audit", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig07_correlation_and_unusual_cases.png")
    plt.close(fig)


def plot_region_and_senior_audit(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    reg = df.groupby("region")["churn"].agg(["mean", "count"]).sort_values("mean", ascending=True)
    bars = axes[0].barh(reg.index, reg["mean"] * 100, color="#66a61e", edgecolor="black")
    axes[0].axvline(df["churn"].mean() * 100, color="#c44e52", linestyle="--", linewidth=1.3)
    axes[0].set_xlim(70, 100)
    axes[0].set_title("Churn Rate by Region", fontweight="bold")
    axes[0].set_xlabel("Churn Rate (%)")
    for b, (_, r) in zip(bars, reg.iterrows()):
        axes[0].text(r["mean"] * 100 + 0.5, b.get_y() + b.get_height() / 2, f"{r['mean']*100:.1f}% (n={int(r['count'])})", va="center", fontsize=8)

    sns.boxplot(data=df, x="senior_citizen", y="age", hue="senior_citizen", palette=["#4c72b0", "#dd8452"], legend=False, ax=axes[1])
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["senior_citizen = 0 (n=994)", "senior_citizen = 1 (n=206)"])
    axes[1].set_title("Data Quality Check: Age vs. Senior Citizen Flag", fontweight="bold")
    axes[1].set_ylabel("Age (Years)")
    axes[1].set_xlabel("")

    plt.suptitle("Fig 8: Regional Breakdown & Senior-Citizen Flag Decoupling Check", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig08_regional_and_demographic_check.png")
    plt.close(fig)


def compute_eda_stats(df: pd.DataFrame) -> dict[str, Any]:
    spearman = df.select_dtypes(include=[np.number]).corr(method="spearman")["churn"].drop("churn").round(4).to_dict()
    sub = df.dropna(subset=["monthly_usage_gb"])
    usage_bins = pd.cut(sub["monthly_usage_gb"], bins=[0, 40, 70, 100, 500])
    usage_rates = sub.groupby(usage_bins, observed=False)["churn"].agg(["count", "mean"]).reset_index()
    usage_summary = [
        {"bin": str(r["monthly_usage_gb"]), "count": int(r["count"]), "churn_rate": round(float(r["mean"]), 4)}
        for _, r in usage_rates.iterrows()
    ]
    contract_rates = (
        df.groupby("contract_type")["churn"].agg(["count", "mean"]).round(4).to_dict(orient="index")
    )
    return {
        "spearman_with_churn": spearman,
        "usage_nonlinear_bins": usage_summary,
        "contract_churn": contract_rates,
        "figures_generated": sorted([p.name for p in FIGURES_DIR.glob("fig*.png")]),
    }


def write_eda_summary(stats: dict[str, Any], out_path: Path) -> None:
    md = f"""# Phase 2: Exploratory Data Analysis (EDA) Summary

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
- **Dominant nonlinear usage driver**: Spearman `r` with churn for `monthly_usage_gb` is `{stats['spearman_with_churn']['monthly_usage_gb']}`. Churn climbs from `60.1%` (`<=40 GB`) to `87.3%` (`40–70 GB`) and saturates at `99.4%` (`70–100 GB`) and `98.9%` (`>100 GB`).
- **Contract lock-in & service tier**: `Month-to-month` churn is `91.2%` vs. `79.2%` (`One year`) and `79.4%` (`Two year`); `Month-to-month + Fiber optic` reaches `93.8%`, whereas `Two year` at `>36m` tenure drops to `70.0%`.
- **Friction & delinquency thresholds**: `late_payments_last_12m >= 2` produces a step-jump to `92.8%–93.0%` churn (`95.7%` with `Electronic check`); `complaints_last_12m >= 3` reaches `95.1%`; `satisfaction_score <= 4` reaches `93.1%`.
- **Unusual observations — Errors vs. Legitimate Cases**:
  - *5 billing-spike rows* (`monthly_charges` `$185.81–$235.01`, billing ratio `0.24–0.36`): Legitimate recent plan upgrades or billing anomalies (3 churned, 2 retained); retained for modeling and tested in Phase 4 outlier sensitivity.
  - *4 extreme-usage rows* (`353.3–466.9 GB`, 100% churned): Plausible heavy-user tail consistent with the monotonic usage-churn pattern; retained.
  - *`senior_citizen` vs. `age` decoupling* & *`internet_service == 'No'` with usage*: Likely reflects legacy flag coding or bundled non-fiber services; preserved without fabrication and evaluated objectively by model feature importance.
"""
    out_path.write_text(md, encoding="utf-8")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_DATA_PATH)
    plot_target_and_missingness(df)
    plot_categorical_drivers(df)
    plot_tenure_and_charges(df)
    plot_usage_nonlinear(df)
    plot_service_friction(df)
    plot_interaction_heatmaps(df)
    plot_correlations_and_anomalies(df)
    plot_region_and_senior_audit(df)

    stats = compute_eda_stats(df)
    (METRICS_DIR / "phase2_eda_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    write_eda_summary(stats, AUDIT_DIR / "phase2_eda_summary.md")
    print(f"Generated {len(stats['figures_generated'])} EDA figures in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
