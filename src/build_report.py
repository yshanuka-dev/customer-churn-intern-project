"""Build Deliverable #4: `04_business_report.pdf` (5-8 page executive report).

Uses ReportLab Platypus with verified metrics and figures from Phases 1-5.
"""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
REPORT_PATH = ROOT_DIR / "reports" / "04_business_report.pdf"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"
METRICS_DIR = ROOT_DIR / "outputs" / "metrics"
AUDIT_DIR = ROOT_DIR / "outputs" / "audit"


def styled_table(
    data: list[list[str]],
    col_widths: list[float],
    header_bg: str = "#1f4e78",
    styles=None,
):
    hdr_st = ParagraphStyle(
        "TblHdr",
        parent=getSampleStyleSheet()["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.0,
        leading=10.0,
        textColor=colors.white,
    )
    cell_st = ParagraphStyle(
        "TblCell",
        parent=getSampleStyleSheet()["Normal"],
        fontName="Helvetica",
        fontSize=7.8,
        leading=9.8,
        textColor=colors.HexColor("#1e293b"),
    )
    wrapped = []
    for r_idx, row in enumerate(data):
        st = hdr_st if r_idx == 0 else cell_st
        wrapped.append([Paragraph(str(cell).replace("\n", "<br/>"), st) for cell in row])

    t = Table(wrapped, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f7fa")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return t


def add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawString(0.65 * inch, 0.45 * inch, "Customer Churn Prediction & Retention Analytics — Internship Project Report")
    canvas.drawRightString(LETTER[0] - 0.65 * inch, 0.45 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_report() -> None:
    p1 = json.loads((AUDIT_DIR / "phase1_data_audit_report.json").read_text())
    p4 = json.loads((METRICS_DIR / "phase4_model_results.json").read_text())
    p5 = json.loads((METRICS_DIR / "phase5_explainability_and_simulation.json").read_text())

    doc = SimpleDocTemplate(
        str(REPORT_PATH),
        pagesize=LETTER,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )

    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("RepTitle", parent=styles["Title"], fontSize=20, leading=24, textColor=colors.HexColor("#0f2c59"), spaceAfter=6)
    sub_st = ParagraphStyle("RepSub", parent=styles["Normal"], fontSize=10.5, leading=14, textColor=colors.HexColor("#475569"), spaceAfter=12)
    h1_st = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=13, leading=16, textColor=colors.HexColor("#1f4e78"), spaceBefore=10, spaceAfter=5)
    h2_st = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=10.5, leading=13, textColor=colors.HexColor("#0f172a"), spaceBefore=7, spaceAfter=3)
    body_st = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.3, leading=13, textColor=colors.HexColor("#1e293b"), spaceAfter=5)
    bullet_st = ParagraphStyle("Bullet", parent=body_st, leftIndent=14, bulletIndent=4, spaceAfter=3)
    cap_st = ParagraphStyle("Cap", parent=styles["Normal"], fontSize=8, leading=10, textColor=colors.HexColor("#475569"), alignment=1, spaceAfter=6)

    story = []

    # PAGE 1: Executive Summary & Data Audit
    story.append(Paragraph("Customer Churn Prediction &amp; Retention Decision Report", title_st))
    story.append(
        Paragraph(
            "End-to-End Machine Learning Solution: Data Auditing, Leakage-Free Feature Engineering, "
            "Cross-Validated Modeling, SHAP Explainability &amp; Top-20% Outreach Simulation",
            sub_st,
        )
    )

    sim = p5["retention_simulation"]
    sel = p4["selected_model"]
    test_opt = p4["test_evaluation"]["final_artifact_at_macro_f1_th"]

    kpi_table = styled_table(
        [
            ["Dataset Size", "Target Churn Rate", "Selected Model", "Test ROC-AUC / PR-AUC", "Top-20% Precision / Lift", "Incremental Net Value"],
            [
                f"{p1['shape']['rows']} rows x {p1['shape']['columns']} cols",
                f"{p1['target_distribution']['proportions']['1']*100:.2f}% (6.32:1)",
                f"{sel['name']} (tuned)",
                f"{test_opt['roc_auc']:.4f} / {test_opt['pr_auc']:.4f}",
                f"{sim['top20_precision']*100:.1f}% ({sim['lift_at_20pct']:.2f}x lift)",
                f"+${sim['incremental_net_benefit_vs_random_usd']:.0f} (test 240)",
            ],
        ],
        [1.1 * inch, 1.15 * inch, 1.15 * inch, 1.3 * inch, 1.25 * inch, 1.25 * inch],
        header_bg="#0f2c59",
    )
    story.append(kpi_table)
    story.append(Spacer(1, 8))

    story.append(Paragraph("1. Executive Summary", h1_st))
    story.append(
        Paragraph(
            "A subscription service provider with limited outreach capacity (<b>top 20% of customers per cycle</b>) "
            "requires reliable churn-risk ranking and interpretable drivers rather than raw classification accuracy. "
            "In this cohort of 1,200 customers, 86.33% churned (1,036) and 13.67% were retained (164), making naive "
            "accuracy misleading: a trivial majority-class predictor scores 86.33% accuracy while failing to rank risk or identify retained accounts.",
            body_st,
        )
    )
    story.append(
        Paragraph(
            "Using a strictly leakage-free scikit-learn pipeline combining 10 domain-engineered features and fold-safe "
            "median/mode imputation, a tuned <b>XGBoost</b> classifier achieved <b>0.8875 ± 0.0210</b> 5-fold CV ROC-AUC "
            "and <b>0.9190 ROC-AUC / 0.9868 PR-AUC</b> on the untouched 20% test set (n=240). Ranking test customers by "
            "predicted churn risk and contacting only the top 20% (48 accounts) captures <b>48/48 actual churners (100.0% precision)</b> "
            "versus <b>41.4 expected churners</b> under random 20% outreach—generating an incremental <b>+$660</b> net value per "
            "240-customer cohort (~<b>+$2,750 per 1,000 customers</b>) under stated cost-benefit assumptions.",
            body_st,
        )
    )

    story.append(Paragraph("2. Data Audit &amp; Cleaning Decisions", h1_st))
    story.append(
        Paragraph(
            "All 1,200 observations were retained in <i>02_cleaned_dataset.csv</i> with zero silent deletions. "
            "No duplicate rows or duplicate <i>customer_id</i> values were found, and <i>customer_id</i> was strictly excluded "
            "from modeling. Four numeric columns exhibited moderate missingness: <i>satisfaction_score</i> (4.0%), "
            "<i>monthly_usage_gb</i> (3.0%), <i>monthly_charges</i> (2.5%), and <i>total_charges</i> (2.0%). "
            "To prevent train/test leakage, raw NaN values were preserved alongside a deterministic <i>missing_feature_count</i> flag, "
            "and median/mode imputation was fitted inside CV folds via <i>ColumnTransformer</i>.",
            body_st,
        )
    )
    story.append(Image(str(FIGURES_DIR / "fig01_target_and_missingness.png"), width=6.8 * inch, height=2.45 * inch))
    story.append(Paragraph("Figure 1: Target imbalance (86.33% churn vs. 13.67% retained) and feature missingness profile.", cap_st))
    story.append(PageBreak())

    # PAGE 2: EDA Findings & Unusual Observations
    story.append(Paragraph("3. Exploratory Data Analysis &amp; Risk Patterns", h1_st))
    story.append(
        Paragraph(
            "Exploratory analysis across contract, tenure, billing, usage, satisfaction, complaints, and delinquency "
            "uncovered strong nonlinear thresholds and multi-feature interactions:",
            body_st,
        )
    )
    eda_bullets = [
        "<b>Nonlinear Usage Threshold:</b> <i>monthly_usage_gb</i> exhibits the strongest association with churn (Spearman r = 0.42). Churn jumps from 60.1% (&le;40 GB) to 87.3% (40–70 GB) and saturates at 99.4% (70–100 GB) and 98.9% (&gt;100 GB).",
        "<b>Contract &amp; Service Interaction:</b> Month-to-month contracts churn at 91.2% vs. 79.2%–79.4% for 1–2 year plans. Combining Month-to-month with Fiber optic hits 93.8% churn, whereas Two-year accounts with &gt;36m tenure fall to 70.0%.",
        "<b>Delinquency &amp; Friction Jumps:</b> Customers with &ge;2 late payments churn at 92.8%–93.0% (95.7% with Electronic check); &ge;3 complaints reach 95.1% churn; satisfaction &le;4 reaches 93.1%.",
        "<b>Unusual Observations (Errors vs. Legitimate Cases):</b> Five customers show extreme monthly charge spikes ($185.81–$235.01, billing ratio &lt;0.50 vs. median 1.0016), and four show extreme usage (353.3–466.9 GB, 100% churned). All were retained for outlier-sensitivity testing. Additionally, <i>senior_citizen</i> is decoupled from <i>age</i> (143 seniors &lt;60 yrs) and 147 non-internet rows carry non-zero usage, indicating legacy/bundled coding.",
    ]
    for b in eda_bullets:
        story.append(Paragraph(f"&bull; {b}", bullet_st))

    story.append(Image(str(FIGURES_DIR / "fig04_usage_nonlinear_churn.png"), width=6.9 * inch, height=2.4 * inch))
    story.append(Paragraph("Figure 2: Nonlinear transition in churn rate across monthly data usage tiers.", cap_st))
    story.append(Image(str(FIGURES_DIR / "fig06_interaction_heatmaps.png"), width=7.0 * inch, height=2.15 * inch))
    story.append(Paragraph("Figure 3: Two-way churn interaction heatmaps across contract, internet tier, tenure, and delinquency.", cap_st))
    story.append(PageBreak())

    # PAGE 3: Feature Engineering & Model Selection
    story.append(Paragraph("4. Feature Engineering &amp; Target-Leakage Prevention", h1_st))
    story.append(
        Paragraph(
            "Ten domain features were implemented inside a stateless transformer (<i>ChurnFeatureEngineer</i>): "
            "<i>charge_per_tenure</i>, <i>charge_spike_ratio</i>, <i>net_monthly_charge</i>, <i>payment_risk_index</i>, "
            "<i>complaint_intensity</i>, <i>service_friction_index</i>, <i>usage_per_dollar</i> (single-feature AUC 0.7782), "
            "<i>high_delinquency_flag</i>, <i>support_coverage_count</i>, and <i>is_month_to_month_fiber</i>. "
            "Automated verification confirmed zero target/ID inclusion, zero target-permutation sensitivity (max diff = 0.0), "
            "and zero cross-row dependency (single-row vs. batch max diff = 0.0).",
            body_st,
        )
    )

    story.append(Paragraph("5. Model Comparison, Imbalance Handling &amp; Selection Rationale", h1_st))
    story.append(
        Paragraph(
            "Using an 80/20 stratified split (960 train / 240 untouched test, seed=42), five model families were tuned via "
            "5-fold Stratified CV. We compared unweighted training, <i>class_weight='balanced'</i>, and in-fold <i>SMOTE</i>. "
            "In-fold SMOTE degraded LightGBM ROC-AUC (0.8534 vs. 0.8753) and Brier calibration (0.1025 vs. 0.0897). "
            "Tuned unweighted <b>XGBoost</b> achieved the highest CV ROC-AUC (0.8875), lowest CV Brier score (0.0806), "
            "and strongest generalization on the untouched test set (<b>0.9190 ROC-AUC, 0.9868 PR-AUC</b>).",
            body_st,
        )
    )

    model_rows = [["Tuned Model", "Search Strategy", "CV ROC-AUC (Mean±Std)", "CV PR-AUC", "CV Brier", "Test ROC-AUC", "Test PR-AUC"]]
    for m_name in ["LogisticRegression", "RandomForest", "HistGradientBoosting", "XGBoost", "LightGBM"]:
        cv_m = p4["tuned_cv"][m_name]
        te_m = p4["test_evaluation"]["all_tuned_models"][m_name]["at_macro_f1_cv_threshold"]
        model_rows.append(
            [
                m_name,
                cv_m["search_strategy"],
                f"{cv_m['cv_roc_auc_mean']:.4f} ± {cv_m['cv_roc_auc_std']:.4f}",
                f"{cv_m['cv_pr_auc_mean']:.4f}",
                f"{cv_m['cv_brier_mean']:.4f}",
                f"{te_m['roc_auc']:.4f}",
                f"{te_m['pr_auc']:.4f}",
            ]
        )
    story.append(styled_table(model_rows, [1.25 * inch, 1.35 * inch, 1.2 * inch, 0.75 * inch, 0.7 * inch, 0.85 * inch, 0.85 * inch]))
    story.append(Spacer(1, 6))
    story.append(Image(str(FIGURES_DIR / "fig09_model_comparison_and_thresholds.png"), width=7.1 * inch, height=2.25 * inch))
    story.append(Paragraph("Figure 4: Test ROC curves, Precision-Recall curves, and CV out-of-fold threshold sensitivity.", cap_st))
    story.append(PageBreak())

    # PAGE 4: Operating Threshold, Calibration & Robustness
    story.append(Paragraph("6. Threshold Selection, Calibration &amp; Robustness Checks", h1_st))
    story.append(
        Paragraph(
            "Because churn prevalence is 86.33%, the default 0.50 cutoff flags nearly every customer (retained-customer "
            "specificity = 21.2%, misclassifying 26 of 33 retained test customers). Selecting the CV Macro-F1 operating "
            "threshold (<b>0.68</b>) improves retained specificity to <b>45.5%</b> and Macro-F1 from 0.6199 to <b>0.7143</b>, "
            "while ranking directly by predicted probability supports the <b>top-20% capacity threshold</b> (P &ge; 0.9901, 100% precision).",
            body_st,
        )
    )

    th_rows = [["Threshold Policy (Test Set)", "Accuracy", "Precision (Churn)", "Recall (Churn)", "Specificity (Retained)", "Macro-F1", "Confusion Matrix [[TN,FP],[FN,TP]]"]]
    for lbl, key in [
        ("Default (0.50)", "final_artifact_at_0_50"),
        ("CV Macro-F1 Opt (0.68)", "final_artifact_at_macro_f1_th"),
        ("Top-20% CV Cutoff (0.9881)", "final_artifact_at_top20_th"),
    ]:
        r = p4["test_evaluation"][key]
        th_rows.append(
            [
                lbl,
                f"{r['accuracy']:.4f}",
                f"{r['precision_churn']:.4f}",
                f"{r['recall_churn']:.4f}",
                f"{r['specificity_retained_recall']:.4f}",
                f"{r['macro_f1']:.4f}",
                str(r["confusion_matrix"]),
            ]
        )
    story.append(styled_table(th_rows, [1.55 * inch, 0.72 * inch, 0.92 * inch, 0.85 * inch, 1.05 * inch, 0.72 * inch, 1.35 * inch]))
    story.append(Spacer(1, 6))

    rob = p4["robustness_outlier_sensitivity"]
    story.append(
        Paragraph(
            f"<b>Calibration &amp; Outlier Robustness:</b> Uncalibrated XGBoost achieved a test Brier score of <b>0.0827</b> "
            f"(CV Brier 0.0806 vs. 0.0824 for sigmoid calibration), demonstrating well-ordered probabilities across risk quantiles. "
            f"Retraining without the {rob['train_extreme_outliers_count']} extreme billing/usage anomalies in training changed test "
            f"ROC-AUC by only 0.0051 ({rob['full_train_test_roc_auc']:.4f} &rarr; {rob['no_outlier_train_test_roc_auc']:.4f}), "
            "confirming strong robustness to extreme observations.",
            body_st,
        )
    )
    story.append(Image(str(FIGURES_DIR / "fig10_calibration_confusion_robustness.png"), width=7.1 * inch, height=2.3 * inch))
    story.append(Paragraph("Figure 5: Probability calibration curve, operating confusion matrix (th=0.68), and 5-fold CV AUC stability.", cap_st))
    story.append(PageBreak())

    # PAGE 5: Explainability (Global + 3 Local Cases)
    story.append(Paragraph("7. Model Explainability: Global &amp; Customer-Level Drivers", h1_st))
    story.append(
        Paragraph(
            "Both <b>TreeSHAP</b> (mean |SHAP|) and <b>test-set Permutation Importance</b> consistently identify "
            "<i>monthly_usage_gb</i>, <i>satisfaction_score</i>, <i>contract_type (Month-to-month)</i>, <i>usage_per_dollar</i>, "
            "<i>net_monthly_charge</i>, <i>is_month_to_month_fiber</i>, <i>charge_spike_ratio</i>, and <i>tenure_months</i> "
            "as the primary risk drivers. Importantly, these reflect <b>predictive association, not causation</b>: high usage "
            "signals elevated churn risk likely due to plan throttling or overage dissatisfaction—throttling usage further "
            "would harm retention, whereas proactive tier upgrades address the underlying experience.",
            body_st,
        )
    )
    story.append(Image(str(FIGURES_DIR / "fig11_global_explainability.png"), width=7.0 * inch, height=2.45 * inch))
    story.append(Paragraph("Figure 6: Global TreeSHAP importance and test-set permutation ROC-AUC importance.", cap_st))

    story.append(Paragraph("Three Individual Test-Customer Explanations", h2_st))
    local_rows = [["Case & Customer ID", "P(churn) / Actual", "Profile Snapshot", "Top SHAP Drivers (log-odds)"]]
    for c in p5["explainability"]["local_customer_explanations"]:
        snap = c["profile_snapshot"]
        prof = f"Usage={snap['monthly_usage_gb']}GB, {snap['contract_type']}, Sat={snap['satisfaction_score']}, Tenure={snap['tenure_months']}m"
        drv = ", ".join(f"{d['feature']} ({d['shap_value']:+.2f})" for d in c["top_drivers"][:3])
        local_rows.append([f"{c['case_label']}\n({c['customer_id']})", f"{c['predicted_prob']:.3f} / {c['actual_churn']}", prof, drv])
    story.append(styled_table(local_rows, [1.55 * inch, 0.95 * inch, 2.2 * inch, 2.45 * inch]))
    story.append(Spacer(1, 5))
    story.append(Image(str(FIGURES_DIR / "fig12_local_shap_explanations.png"), width=7.1 * inch, height=2.2 * inch))
    story.append(Paragraph("Figure 7: Local SHAP attributions for High-Risk (CUST101045), Borderline (CUST100980), and Low-Risk (CUST101087) customers.", cap_st))
    story.append(PageBreak())

    # PAGE 6: Retention Intervention Simulation & Recommendations
    story.append(Paragraph("8. Top-20% Retention Simulation &amp; Cost–Benefit Analysis", h1_st))
    story.append(
        Paragraph(
            f"On the untouched test cohort (n={sim['test_cohort_size']}, {sim['test_total_churners']} churners), "
            f"targeting the top 20% highest-risk accounts ({sim['top20_customers_contacted']} customers, P &ge; {sim['top20_cutoff_prob']:.4f}) "
            f"captures <b>{sim['top20_churners_captured']}/48 actual churners (100.0% precision, {sim['lift_at_20pct']:.2f}x lift)</b> "
            f"compared to <b>{sim['random20_expected_churners']}</b> expected churners under random 20% outreach (+6.6 incremental churners).",
            body_st,
        )
    )
    story.append(
        Paragraph(
            "<b>Stated Business Assumptions:</b> Outreach cost = <b>$20/customer</b> ($960 total for 48 calls); retained-customer "
            "annual net value (LTV) = <b>$400/saved customer</b>; baseline save rate = <b>25%</b> among contacted true churners "
            "(with sensitivity evaluated from 10% to 35%).",
            body_st,
        )
    )

    roi_rows = [["Targeting Strategy (Top 20% = 48 Calls)", "Churners Reached", "Expected Saved (25%)", "Gross Value", "Outreach Cost", "Net Benefit", "ROI"]]
    m_roi = sim["model_roi_at_25pct_save"]
    r_roi = sim["random_roi_at_25pct_save"]
    roi_rows.append(["XGBoost Top-20% Risk Ranking", str(sim["top20_churners_captured"]), str(m_roi["expected_customers_saved"]), f"${m_roi['gross_retained_value_usd']:.0f}", f"${m_roi['outreach_cost_usd']:.0f}", f"${m_roi['net_benefit_usd']:.0f}", f"{m_roi['roi_pct']:.1f}%"])
    roi_rows.append(["Random 20% Outreach Baseline", str(sim["random20_expected_churners"]), str(r_roi["expected_customers_saved"]), f"${r_roi['gross_retained_value_usd']:.0f}", f"${r_roi['outreach_cost_usd']:.0f}", f"${r_roi['net_benefit_usd']:.0f}", f"{r_roi['roi_pct']:.1f}%"])
    roi_rows.append(["Incremental Lift (Model vs. Random)", f"+{sim['extra_churners_captured_vs_random']}", "+1.65", "+$660", "$0", "+$660", "+68.7 pts"])
    story.append(styled_table(roi_rows, [1.85 * inch, 0.9 * inch, 1.0 * inch, 0.85 * inch, 0.85 * inch, 0.85 * inch, 0.7 * inch]))
    story.append(Spacer(1, 5))
    story.append(Image(str(FIGURES_DIR / "fig13_retention_simulation.png"), width=7.0 * inch, height=2.35 * inch))
    story.append(Paragraph("Figure 8: Cumulative churn capture curve and net retention benefit sensitivity across 10%–35% save rates.", cap_st))

    story.append(Paragraph("9. Recommended Retention Actions (Evidence vs. Business Assumptions)", h1_st))
    actions = [
        "<b>1. Proactive Plan Upgrade &amp; Bandwidth Check (&gt;70 GB/mo):</b> <i>Evidence:</i> Churn rises from 60.1% (&le;40 GB) to 99.4% (70–100 GB); usage and usage-per-dollar lead SHAP. <i>Assumption:</i> Unlimited/higher-tier offers remove congestion friction at positive margin.",
        "<b>2. Contract Migration for Month-to-Month + Fiber Optic:</b> <i>Evidence:</i> 93.8% churn vs. 79.2%–79.4% on 1–2 year plans (70.0% at &gt;36m tenure). <i>Assumption:</i> A 10–15% 12-month loyalty incentive converts high-risk subscribers profitably.",
        "<b>3. Billing Recovery for &ge;2 Late Payments &amp; Electronic Check:</b> <i>Evidence:</i> Churn jumps to 92.8%–93.0% (&ge;2 late payments) and 95.7% with Electronic check. <i>Assumption:</i> Autopay nudges and grace periods prevent friction-driven attrition.",
        "<b>4. 48-Hour Service Recovery for Multi-Complaint / Low-CSAT Accounts:</b> <i>Evidence:</i> &ge;3 complaints churn at 95.1%; satisfaction &le;4 churns at 93.1%. <i>Assumption:</i> Priority escalation lifts save rates above the 25% baseline; validate via randomized A/B holdout.",
    ]
    for a in actions:
        story.append(Paragraph(f"&bull; {a}", bullet_st))

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(f"Generated PDF report: {REPORT_PATH}")


if __name__ == "__main__":
    build_report()
