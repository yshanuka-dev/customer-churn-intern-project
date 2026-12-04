"""Phase 4: Model Development, Class-Imbalance Handling, Tuning, Calibration & Robustness.

Implements:
- Stratified 80/20 train/test split (test set untouched until final evaluation)
- 5 model families: LogisticRegression, RandomForest, HistGradientBoosting, XGBoost, LightGBM
- Feature-engineering ablation check (raw vs. engineered features)
- In-fold imbalance treatment comparison (Unweighted vs. class_weight='balanced' vs. SMOTE)
- 5-fold Stratified CV + RandomizedSearchCV/GridSearchCV hyperparameter tuning
- Threshold analysis across [0.10..0.95] and business-assumption threshold selection
- Calibration curve & Brier score check
- Robustness checks: fold-to-fold CV variance + outlier sensitivity test
- Saves final pipeline to `03_model_artifact.joblib` and figures/metrics to `outputs/`.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.phase1_audit_clean import ID_COL, TARGET_COL
from src.phase3_features import build_feature_preprocessor

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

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


def build_model_pipeline(estimator: Any, include_engineered: bool = True, use_smote: bool = False):
    """Wrap preprocessor (+ optional SMOTE strictly inside CV folds) and estimator."""
    pre = build_feature_preprocessor(include_engineered=include_engineered)
    steps = list(pre.steps)
    if use_smote:
        steps.extend([("smote", SMOTE(random_state=RANDOM_STATE)), ("clf", estimator)])
        return ImbPipeline(steps=steps)
    steps.append(("clf", estimator))
    return Pipeline(steps=steps)


def evaluate_probs(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.50) -> dict[str, Any]:
    """Compute comprehensive binary classification and probability metrics."""
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds)
    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision_churn": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall_churn": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1_churn": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 4),
        "specificity_retained_recall": round(
            float(recall_score(1 - y_true, 1 - preds, zero_division=0)), 4
        ),
        "confusion_matrix": cm.tolist(),
    }


def cv_evaluate_model(pipe: Any, X: pd.DataFrame, y: pd.Series, cv: StratifiedKFold) -> dict[str, Any]:
    """Run 5-fold CV returning fold-wise ROC-AUC / PR-AUC and out-of-fold metrics."""
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "accuracy": "accuracy",
        "f1": "f1",
        "f1_macro": "f1_macro",
        "neg_brier": "neg_brier_score",
    }
    res = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=1)
    oof_probs = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    return {
        "cv_roc_auc_mean": round(float(res["test_roc_auc"].mean()), 4),
        "cv_roc_auc_std": round(float(res["test_roc_auc"].std()), 4),
        "cv_pr_auc_mean": round(float(res["test_pr_auc"].mean()), 4),
        "cv_pr_auc_std": round(float(res["test_pr_auc"].std()), 4),
        "cv_f1_macro_mean": round(float(res["test_f1_macro"].mean()), 4),
        "cv_brier_mean": round(float(-res["test_neg_brier"].mean()), 4),
        "fold_roc_aucs": [round(float(v), 4) for v in res["test_roc_auc"]],
        "oof_probs": oof_probs,
    }


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_DATA_PATH)
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int)

    # 1. Stratified Train/Test Split (Test kept completely untouched until final evaluation)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 2. Dummy & Baseline Models (including feature-engineering ablation)
    dummy_res = cv_evaluate_model(
        build_model_pipeline(DummyClassifier(strategy="most_frequent")), X_train, y_train, cv
    )

    lr_raw_res = cv_evaluate_model(
        build_model_pipeline(
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            include_engineered=False,
        ),
        X_train,
        y_train,
        cv,
    )

    baselines = {
        "LogisticRegression": build_model_pipeline(
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
        ),
        "RandomForest": build_model_pipeline(
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=1)
        ),
        "HistGradientBoosting": build_model_pipeline(
            HistGradientBoostingClassifier(random_state=RANDOM_STATE)
        ),
        "XGBoost": build_model_pipeline(
            XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=1,
            )
        ),
        "LightGBM": build_model_pipeline(
            LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                random_state=RANDOM_STATE,
                verbose=-1,
                n_jobs=1,
            )
        ),
    }

    baseline_metrics = {}
    for name, pipe in baselines.items():
        res = cv_evaluate_model(pipe, X_train, y_train, cv)
        baseline_metrics[name] = {k: v for k, v in res.items() if k != "oof_probs"}

    # 3. Class-Imbalance Treatment Comparison (strictly inside training CV folds)
    pos_ratio = float((y_train == 0).sum() / (y_train == 1).sum())
    imbalance_experiments = {
        "LR_unweighted": build_model_pipeline(
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
        ),
        "LR_class_weight_balanced": build_model_pipeline(
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
        ),
        "LR_SMOTE_in_fold": build_model_pipeline(
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE), use_smote=True
        ),
        "LGBM_unweighted": build_model_pipeline(
            LGBMClassifier(n_estimators=200, learning_rate=0.05, random_state=RANDOM_STATE, verbose=-1, n_jobs=1)
        ),
        "LGBM_class_weight_balanced": build_model_pipeline(
            LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                verbose=-1,
                n_jobs=1,
            )
        ),
        "LGBM_SMOTE_in_fold": build_model_pipeline(
            LGBMClassifier(n_estimators=200, learning_rate=0.05, random_state=RANDOM_STATE, verbose=-1, n_jobs=1),
            use_smote=True,
        ),
        "XGB_scale_pos_weight": build_model_pipeline(
            XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                scale_pos_weight=pos_ratio,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=1,
            )
        ),
    }
    imbalance_metrics = {}
    for name, pipe in imbalance_experiments.items():
        res = cv_evaluate_model(pipe, X_train, y_train, cv)
        imbalance_metrics[name] = {k: v for k, v in res.items() if k != "oof_probs"}

    # 4. Hyperparameter Tuning (5-Fold CV on Training Set)
    tuning_specs = {
        "LogisticRegression": (
            build_model_pipeline(LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
            {
                "clf__C": [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
                "clf__class_weight": [None, "balanced"],
            },
            "GridSearchCV",
        ),
        "RandomForest": (
            build_model_pipeline(RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)),
            {
                "clf__n_estimators": [200, 350, 500],
                "clf__max_depth": [4, 6, 8, 12, None],
                "clf__min_samples_leaf": [2, 4, 8, 12],
                "clf__max_features": ["sqrt", 0.5, 0.7],
                "clf__class_weight": [None, "balanced_subsample"],
            },
            "RandomizedSearchCV(n_iter=20)",
        ),
        "HistGradientBoosting": (
            build_model_pipeline(HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
            {
                "clf__learning_rate": [0.02, 0.04, 0.06, 0.1],
                "clf__max_iter": [100, 200, 300],
                "clf__max_leaf_nodes": [15, 25, 31],
                "clf__min_samples_leaf": [10, 20, 35],
                "clf__l2_regularization": [0.0, 0.5, 2.0, 5.0],
            },
            "RandomizedSearchCV(n_iter=20)",
        ),
        "XGBoost": (
            build_model_pipeline(XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1)),
            {
                "clf__n_estimators": [120, 200, 300],
                "clf__max_depth": [2, 3, 4, 5],
                "clf__learning_rate": [0.02, 0.04, 0.06, 0.1],
                "clf__subsample": [0.7, 0.85, 1.0],
                "clf__colsample_bytree": [0.6, 0.8, 1.0],
                "clf__reg_lambda": [1.0, 3.0, 8.0],
            },
            "RandomizedSearchCV(n_iter=24)",
        ),
        "LightGBM": (
            build_model_pipeline(LGBMClassifier(random_state=RANDOM_STATE, verbose=-1, n_jobs=1)),
            {
                "clf__n_estimators": [120, 200, 300],
                "clf__num_leaves": [7, 15, 25, 31],
                "clf__max_depth": [3, 4, 6, -1],
                "clf__learning_rate": [0.02, 0.04, 0.06, 0.1],
                "clf__min_child_samples": [15, 25, 40],
                "clf__reg_lambda": [0.5, 2.0, 5.0],
            },
            "RandomizedSearchCV(n_iter=24)",
        ),
    }

    tuned_results = {}
    best_estimators = {}
    oof_probs_by_model = {}

    for name, (pipe, grid, strategy) in tuning_specs.items():
        if strategy.startswith("Grid"):
            search = GridSearchCV(
                pipe, param_grid=grid, cv=cv, scoring="roc_auc", refit=True, n_jobs=1
            )
        else:
            n_iter = int(strategy.split("n_iter=")[1].rstrip(")"))
            search = RandomizedSearchCV(
                pipe,
                param_distributions=grid,
                n_iter=n_iter,
                cv=cv,
                scoring="roc_auc",
                random_state=RANDOM_STATE,
                refit=True,
                n_jobs=1,
            )
        search.fit(X_train, y_train)
        cv_detail = cv_evaluate_model(search.best_estimator_, X_train, y_train, cv)
        oof_probs_by_model[name] = cv_detail.pop("oof_probs")
        tuned_results[name] = {
            "search_strategy": strategy,
            "best_params": {k: (None if v is None else v) for k, v in search.best_params_.items()},
            **cv_detail,
        }
        best_estimators[name] = search.best_estimator_

    # Select top CV model by ROC-AUC (with PR-AUC & Brier tie-breaking)
    best_model_name = max(
        tuned_results.keys(),
        key=lambda m: (tuned_results[m]["cv_roc_auc_mean"], tuned_results[m]["cv_pr_auc_mean"]),
    )
    final_model = best_estimators[best_model_name]
    best_oof = oof_probs_by_model[best_model_name]

    # 5. Calibration Check (compare raw tuned model vs. sigmoid-calibrated on CV)
    cal_model = CalibratedClassifierCV(final_model, method="sigmoid", cv=5)
    cal_cv = cv_evaluate_model(cal_model, X_train, y_train, cv)
    cal_oof = cal_cv.pop("oof_probs")
    use_calibrated = cal_cv["cv_brier_mean"] < tuned_results[best_model_name]["cv_brier_mean"] - 0.002

    # 6. Operating Threshold Selection using OOF CV probabilities (zero test leakage)
    # Business assumption: Outreach budget covers top 20% highest-risk customers (80th percentile of risk),
    # AND we evaluate F1-macro / precision-recall behavior across thresholds [0.10..0.95].
    threshold_grid = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.93, 0.95]
    threshold_table = [evaluate_probs(y_train.to_numpy(), best_oof, th) for th in threshold_grid]

    top20_oof_threshold = float(np.quantile(best_oof, 0.80))
    # Also compute balanced macro-F1 optimal threshold on OOF CV
    fine_ths = np.linspace(0.30, 0.96, 67)
    macro_f1_best_th = float(
        max(fine_ths, key=lambda t: f1_score(y_train, (best_oof >= t).astype(int), average="macro"))
    )

    # 7. Final Evaluation on Untouched Test Set (n=240)
    final_model.fit(X_train, y_train)
    cal_model.fit(X_train, y_train)

    chosen_artifact = cal_model if use_calibrated else final_model
    test_metrics_by_model = {}
    test_probs_by_model = {}
    for name, est in best_estimators.items():
        est.fit(X_train, y_train)
        p_test = est.predict_proba(X_test)[:, 1]
        test_probs_by_model[name] = p_test
        test_metrics_by_model[name] = {
            "at_0_50": evaluate_probs(y_test.to_numpy(), p_test, 0.50),
            "at_macro_f1_cv_threshold": evaluate_probs(y_test.to_numpy(), p_test, macro_f1_best_th),
            "at_top20_cv_threshold": evaluate_probs(y_test.to_numpy(), p_test, top20_oof_threshold),
        }

    final_test_probs = chosen_artifact.predict_proba(X_test)[:, 1]
    raw_test_probs = final_model.predict_proba(X_test)[:, 1]
    cal_test_probs = cal_model.predict_proba(X_test)[:, 1]

    # 8. Robustness Check 2: Outlier Sensitivity Test
    # Identify extreme outliers (monthly_charges > 170 or monthly_usage_gb > 300)
    train_outlier_mask = (X_train["monthly_charges"].fillna(0) > 170) | (
        X_train["monthly_usage_gb"].fillna(0) > 300
    )
    test_outlier_mask = (X_test["monthly_charges"].fillna(0) > 170) | (
        X_test["monthly_usage_gb"].fillna(0) > 300
    )
    # Retrain clone without extreme outliers in training set, evaluate on full & clean test set
    from sklearn.base import clone

    no_outlier_model = clone(final_model)
    no_outlier_model.fit(X_train[~train_outlier_mask], y_train[~train_outlier_mask])
    p_test_no_out_train = no_outlier_model.predict_proba(X_test)[:, 1]
    robustness = {
        "train_extreme_outliers_count": int(train_outlier_mask.sum()),
        "test_extreme_outliers_count": int(test_outlier_mask.sum()),
        "full_train_test_roc_auc": round(float(roc_auc_score(y_test, raw_test_probs)), 4),
        "no_outlier_train_test_roc_auc": round(float(roc_auc_score(y_test, p_test_no_out_train)), 4),
        "full_train_clean_test_roc_auc": round(
            float(roc_auc_score(y_test[~test_outlier_mask], raw_test_probs[~test_outlier_mask])), 4
        ),
        "max_prob_shift_on_clean_test": round(
            float(np.max(np.abs(raw_test_probs[~test_outlier_mask] - p_test_no_out_train[~test_outlier_mask]))),
            4,
        ),
    }

    # Save Final Model Artifact (Deliverable #3)
    joblib.dump(chosen_artifact, MODEL_ARTIFACT_PATH)

    # Save Figures for Phase 4
    # Fig 9: Threshold & Precision/Recall behavior + Model ROC/PR comparison
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for name, p_test in test_probs_by_model.items():
        fpr, tpr, _ = roc_curve(y_test, p_test)
        auc_v = roc_auc_score(y_test, p_test)
        axes[0].plot(fpr, tpr, linewidth=1.8, label=f"{name} (AUC={auc_v:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[0].set_title("Test ROC Curves (Tuned Models)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=7.5)

    for name, p_test in test_probs_by_model.items():
        prec, rec, _ = precision_recall_curve(y_test, p_test)
        pr_v = average_precision_score(y_test, p_test)
        axes[1].plot(rec, prec, linewidth=1.8, label=f"{name} (PR={pr_v:.3f})")
    axes[1].axhline(y_test.mean(), color="gray", linestyle="--", label=f"Baseline ({y_test.mean():.3f})")
    axes[1].set_title("Test Precision-Recall Curves", fontweight="bold")
    axes[1].set_xlabel("Recall (Churn=1)")
    axes[1].set_ylabel("Precision (Churn=1)")
    axes[1].legend(fontsize=7.5, loc="lower left")

    ths = [r["threshold"] for r in threshold_table]
    axes[2].plot(ths, [r["precision_churn"] for r in threshold_table], marker="o", label="Precision (Churn=1)")
    axes[2].plot(ths, [r["recall_churn"] for r in threshold_table], marker="s", label="Recall (Churn=1)")
    axes[2].plot(ths, [r["specificity_retained_recall"] for r in threshold_table], marker="^", label="Recall (Retained=0)")
    axes[2].plot(ths, [r["macro_f1"] for r in threshold_table], marker="d", linestyle="--", label="Macro-F1")
    axes[2].axvline(0.50, color="gray", linestyle=":", label="Default 0.50")
    axes[2].axvline(macro_f1_best_th, color="#d95f02", linestyle="--", label=f"Macro-F1 Opt ({macro_f1_best_th:.2f})")
    axes[2].axvline(top20_oof_threshold, color="#2b7bba", linestyle="-.", label=f"Top-20% Cap ({top20_oof_threshold:.2f})")
    axes[2].set_title(f"Threshold Behavior ({best_model_name} CV OOF)", fontweight="bold")
    axes[2].set_xlabel("Classification Threshold")
    axes[2].set_ylabel("Score")
    axes[2].legend(fontsize=7, loc="best")

    plt.suptitle("Fig 9: Model Discrimination & Threshold Sensitivity", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig09_model_comparison_and_thresholds.png")
    plt.close(fig)

    # Fig 10: Calibration Curve & Confusion Matrix Comparison + Fold Robustness
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    prob_true_raw, prob_pred_raw = calibration_curve(y_test, raw_test_probs, n_bins=8, strategy="quantile")
    prob_true_cal, prob_pred_cal = calibration_curve(y_test, cal_test_probs, n_bins=8, strategy="quantile")
    axes[0].plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    axes[0].plot(prob_pred_raw, prob_true_raw, marker="o", label=f"Raw {best_model_name} (Brier={brier_score_loss(y_test, raw_test_probs):.3f})")
    axes[0].plot(prob_pred_cal, prob_true_cal, marker="s", label=f"Sigmoid Calibrated (Brier={brier_score_loss(y_test, cal_test_probs):.3f})")
    axes[0].set_title("Test Calibration Curve (Quantile Bins)", fontweight="bold")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Observed Churn Fraction")
    axes[0].legend(fontsize=7.5)

    cm_opt = confusion_matrix(y_test, (final_test_probs >= macro_f1_best_th).astype(int))
    sns.heatmap(
        cm_opt,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred Retained", "Pred Churn"],
        yticklabels=["True Retained", "True Churn"],
        ax=axes[1],
        cbar=False,
    )
    axes[1].set_title(f"Test Confusion Matrix (th={macro_f1_best_th:.2f})", fontweight="bold")

    fold_data = {m: tuned_results[m]["fold_roc_aucs"] for m in tuned_results}
    sns.boxplot(data=pd.DataFrame(fold_data), ax=axes[2], palette="Set2")
    axes[2].set_title("5-Fold CV ROC-AUC Stability", fontweight="bold")
    axes[2].set_ylabel("ROC-AUC")
    axes[2].tick_params(axis="x", rotation=25, labelsize=8)

    plt.suptitle("Fig 10: Probability Calibration, Operating Confusion Matrix & CV Stability", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig10_calibration_confusion_robustness.png")
    plt.close(fig)

    summary_payload = {
        "split": {"train_rows": int(len(X_train)), "test_rows": int(len(X_test)), "random_state": RANDOM_STATE},
        "ablation": {
            "dummy_most_frequent": {k: v for k, v in dummy_res.items() if k != "oof_probs"},
            "lr_raw_features_only": {k: v for k, v in lr_raw_res.items() if k != "oof_probs"},
            "lr_with_engineered_features": baseline_metrics["LogisticRegression"],
        },
        "baseline_cv": baseline_metrics,
        "imbalance_cv_comparison": imbalance_metrics,
        "tuned_cv": tuned_results,
        "selected_model": {
            "name": best_model_name,
            "calibrated_used": bool(use_calibrated),
            "cv_brier_raw": tuned_results[best_model_name]["cv_brier_mean"],
            "cv_brier_calibrated": cal_cv["cv_brier_mean"],
            "operating_threshold_macro_f1": round(macro_f1_best_th, 4),
            "operating_threshold_top20_capacity": round(top20_oof_threshold, 4),
        },
        "threshold_sweep_oof": threshold_table,
        "test_evaluation": {
            "all_tuned_models": test_metrics_by_model,
            "final_artifact_at_0_50": evaluate_probs(y_test.to_numpy(), final_test_probs, 0.50),
            "final_artifact_at_macro_f1_th": evaluate_probs(
                y_test.to_numpy(), final_test_probs, macro_f1_best_th
            ),
            "final_artifact_at_top20_th": evaluate_probs(
                y_test.to_numpy(), final_test_probs, top20_oof_threshold
            ),
        },
        "robustness_outlier_sensitivity": robustness,
    }

    (METRICS_DIR / "phase4_model_results.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    print(f"Best model: {best_model_name} (calibrated={use_calibrated})")
    print(
        f"Test ROC-AUC={summary_payload['test_evaluation']['final_artifact_at_macro_f1_th']['roc_auc']} | "
        f"PR-AUC={summary_payload['test_evaluation']['final_artifact_at_macro_f1_th']['pr_auc']} | "
        f"Brier={summary_payload['test_evaluation']['final_artifact_at_macro_f1_th']['brier_score']}"
    )
    print(f"Saved model artifact: {MODEL_ARTIFACT_PATH}")


if __name__ == "__main__":
    main()
