
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    brier_score_loss,
    log_loss
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


# ==========================================
# 1. PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data/processed/train.csv"
OPTUNA_DIR = ROOT / "reports/optuna"
OUTPUT_DIR = ROOT / "reports/tuned_validation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD TRAINING DATA
# ==========================================

df = pd.read_csv(TRAIN_PATH)

X = df.drop(columns=["LoanID", "Default"])
y = df["Default"]

numeric_cols = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_cols = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\n========== FAIRLEND V2 ==========")
print("TUNED MODEL VALIDATION")
print("================================")

print("Training records:", len(X))
print("Models: XGBoost, LightGBM")
print("Cross-validation: 5 folds")


# ==========================================
# 3. LOAD OPTUNA PARAMETERS
# ==========================================

def load_best_params(model_name):

    filename = (
        f"{model_name.lower()}_original_v1_best.json"
    )

    path = OPTUNA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Optuna configuration missing: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        result = json.load(file)

    return result["Best_Params"]


# ==========================================
# 4. MODEL FACTORY
# ==========================================

def create_model(model_name, params):

    if model_name == "XGBoost":
        return XGBClassifier(
            **params,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=1.0,
            tree_method="hist",
            n_jobs=4,
            random_state=42
        )

    if model_name == "LightGBM":
        return LGBMClassifier(
            **params,
            class_weight=None,
            verbosity=-1,
            n_jobs=4,
            random_state=42
        )

    raise ValueError("Unknown model")


def create_pipeline(model_name, params):

    preprocessor = ColumnTransformer([
        ("num", "passthrough", numeric_cols),
        ("cat", OneHotEncoder(
            handle_unknown="ignore"
        ), categorical_cols)
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", create_model(
            model_name, params
        ))
    ])


# ==========================================
# 5. CLASSIFICATION METRICS
# ==========================================

def calculate_metrics(
    actual, probabilities, threshold
):

    predicted = (
        probabilities >= threshold
    ).astype(int)

    return {
        "Accuracy": accuracy_score(
            actual, predicted
        ),
        "Precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "Recall": recall_score(
            actual, predicted
        ),
        "F1": f1_score(
            actual, predicted
        )
    }


# ==========================================
# 6. VALIDATE TUNED MODELS
# ==========================================

models = ["XGBoost", "LightGBM"]

summary_results = []
fold_results = []
threshold_results = []

for model_name in models:

    print(
        f"\nValidating tuned {model_name}...",
        flush=True
    )

    params = load_best_params(model_name)

    # Out-of-fold probabilities
    oof_probabilities = np.zeros(len(X))

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y), start=1
    ):

        X_tr = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_tr = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        pipeline = create_pipeline(
            model_name, params
        )

        pipeline.fit(X_tr, y_tr)

        probabilities = pipeline.predict_proba(
            X_val
        )[:, 1]

        oof_probabilities[val_idx] = probabilities

        fold_pr_auc = average_precision_score(
            y_val, probabilities
        )

        fold_roc_auc = roc_auc_score(
            y_val, probabilities
        )

        fold_results.append({
            "Model": model_name,
            "Fold": fold,
            "PR_AUC": fold_pr_auc,
            "ROC_AUC": fold_roc_auc
        })

        print(
            f"Fold {fold}/5 | "
            f"PR-AUC={fold_pr_auc:.5f} | "
            f"ROC-AUC={fold_roc_auc:.5f}",
            flush=True
        )

    # --------------------------------------
    # Save OOF predictions
    # --------------------------------------

    oof_df = pd.DataFrame({
        "LoanID": df["LoanID"],
        "Actual_Default": y,
        "OOF_Probability": oof_probabilities
    })

    oof_df.to_csv(
        OUTPUT_DIR / (
            f"{model_name.lower()}_oof.csv"
        ),
        index=False
    )

    # ======================================
    # 7. THRESHOLD OPTIMIZATION
    # ======================================

    precision, recall, thresholds = (
        precision_recall_curve(
            y, oof_probabilities
        )
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (
            precision[:-1]
            + recall[:-1]
            + 1e-12
        )
    )

    best_idx = int(np.argmax(f1_values))
    best_threshold = float(
        thresholds[best_idx]
    )

    # Also evaluate a practical threshold
    # range for later decision-making.
    threshold_grid = np.arange(
        0.05, 0.951, 0.05
    )

    for threshold in threshold_grid:

        metrics = calculate_metrics(
            y, oof_probabilities, threshold
        )

        threshold_results.append({
            "Model": model_name,
            "Threshold": round(float(threshold), 3),
            **metrics
        })

    # Include exact F1-optimal threshold
    best_metrics = calculate_metrics(
        y, oof_probabilities, best_threshold
    )

    threshold_results.append({
        "Model": model_name,
        "Threshold": best_threshold,
        **best_metrics
    })

    default_metrics = calculate_metrics(
        y, oof_probabilities, 0.50
    )

    # ======================================
    # 8. PROBABILITY QUALITY
    # ======================================

    pr_auc = average_precision_score(
        y, oof_probabilities
    )

    roc_auc = roc_auc_score(
        y, oof_probabilities
    )

    brier = brier_score_loss(
        y, oof_probabilities
    )

    loss = log_loss(
        y, oof_probabilities
    )

    summary = {
        "Model": model_name,
        "PR_AUC": pr_auc,
        "ROC_AUC": roc_auc,
        "Brier_Score": brier,
        "Log_Loss": loss,
        "Default_F1": default_metrics["F1"],
        "Best_Threshold": best_threshold,
        "Optimized_F1": best_metrics["F1"],
        "Optimized_Precision": best_metrics["Precision"],
        "Optimized_Recall": best_metrics["Recall"],
        "Optimized_Accuracy": best_metrics["Accuracy"]
    }

    summary_results.append(summary)

    # Save progressively
    pd.DataFrame(summary_results).to_csv(
        OUTPUT_DIR / "validation_summary.csv",
        index=False
    )

    pd.DataFrame(fold_results).to_csv(
        OUTPUT_DIR / "fold_metrics.csv",
        index=False
    )

    pd.DataFrame(threshold_results).to_csv(
        OUTPUT_DIR / "threshold_comparison.csv",
        index=False
    )

    print(f"\n{model_name} summary")
    print(f"PR-AUC: {pr_auc:.5f}")
    print(f"ROC-AUC: {roc_auc:.5f}")
    print(f"Brier score: {brier:.5f}")
    print(f"Best threshold: {best_threshold:.5f}")
    print(f"Optimized F1: {best_metrics['F1']:.5f}")
    print(
        f"Precision: {best_metrics['Precision']:.5f}"
    )
    print(
        f"Recall: {best_metrics['Recall']:.5f}"
    )


results_df = pd.DataFrame(summary_results)

results_df = results_df.sort_values(
    "PR_AUC",
    ascending=False
)

print("\n========== TUNED VALIDATION RESULTS ==========")

print(
    results_df.round(5).to_string(
        index=False
    )
)

print("\nValidation completed.")
print("Reports saved to:", OUTPUT_DIR)
