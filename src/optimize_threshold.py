
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


# ==========================================
# 1. PATHS AND DATASET
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data/processed/train.csv"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(TRAIN_PATH)

X = df.drop(columns=["LoanID", "Default"])
y = df["Default"]

numeric_cols = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_cols = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("\n========== FAIRLEND V2 ==========")
print("DECISION THRESHOLD OPTIMIZATION")
print("================================")

print(f"Training records: {len(X)}")
print(f"Predictive features: {X.shape[1]}")


# ==========================================
# 2. CROSS-VALIDATION
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ==========================================
# 3. MODEL FACTORY
# ==========================================

def create_model(name, weighted, weight_ratio):

    if name == "Logistic Regression":
        return LogisticRegression(
            class_weight="balanced" if weighted else None,
            max_iter=1000,
            random_state=42
        )

    elif name == "XGBoost":
        return XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=weight_ratio if weighted else 1,
            n_jobs=-1,
            random_state=42
        )

    elif name == "LightGBM":
        return LGBMClassifier(
            n_estimators=200,
            learning_rate=0.1,
            class_weight="balanced" if weighted else None,
            verbosity=-1,
            n_jobs=-1,
            random_state=42
        )

    raise ValueError(f"Unknown model: {name}")


# ==========================================
# 4. EVALUATION FUNCTION
# ==========================================

def evaluate(y_true, probabilities, threshold):

    predictions = (probabilities >= threshold).astype(int)

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(y_true, predictions),
        "f1": f1_score(y_true, predictions)
    }


# ==========================================
# 5. TRAIN SIX CONFIGURATIONS
# ==========================================

configurations = [
    ("Logistic Regression", False),
    ("Logistic Regression", True),
    ("XGBoost", False),
    ("XGBoost", True),
    ("LightGBM", False),
    ("LightGBM", True)
]

results = []

for name, weighted in configurations:

    strategy = "Weighted" if weighted else "Original"

    print(
        f"\nTraining: {name} | {strategy}",
        flush=True
    )

    # Each row receives a probability from a model
    # that was not trained on that row.
    oof_probabilities = np.zeros(len(X))

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y), start=1
    ):

        X_tr = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_tr = y.iloc[train_idx]

        negative = (y_tr == 0).sum()
        positive = (y_tr == 1).sum()

        weight_ratio = negative / positive

        preprocessor = ColumnTransformer([
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(
                handle_unknown="ignore"
            ), categorical_cols)
        ])

        model = create_model(
            name, weighted, weight_ratio
        )

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", model)
        ])

        pipeline.fit(X_tr, y_tr)

        probabilities = pipeline.predict_proba(
            X_val
        )[:, 1]

        oof_probabilities[val_idx] = probabilities

        print(
            f"  Fold {fold}/5 complete",
            flush=True
        )

    # ======================================
    # 6. FIND THRESHOLD WITH HIGHEST F1
    # ======================================

    precision, recall, thresholds = (
        precision_recall_curve(
            y, oof_probabilities
        )
    )

    # Final precision/recall entry has no
    # corresponding threshold.
    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (
            precision[:-1]
            + recall[:-1]
            + 1e-12
        )
    )

    best_index = int(np.argmax(f1_values))
    best_threshold = float(thresholds[best_index])

    # Evaluate default and optimized thresholds
    default_metrics = evaluate(
        y, oof_probabilities, 0.50
    )

    optimized_metrics = evaluate(
        y, oof_probabilities, best_threshold
    )

    # Threshold-independent ranking metrics
    roc_auc = roc_auc_score(y, oof_probabilities)

    pr_auc = average_precision_score(
        y, oof_probabilities
    )

    result = {
        "Model": name,
        "Strategy": strategy,
        "Default_Threshold": 0.50,
        "Optimized_Threshold": best_threshold,
        "F1_Default": default_metrics["f1"],
        "F1_Optimized": optimized_metrics["f1"],
        "Recall_Default": default_metrics["recall"],
        "Recall_Optimized": optimized_metrics["recall"],
        "Precision_Default": default_metrics["precision"],
        "Precision_Optimized": optimized_metrics["precision"],
        "Accuracy_Default": default_metrics["accuracy"],
        "Accuracy_Optimized": optimized_metrics["accuracy"],
        "ROC_AUC_OOF": roc_auc,
        "PR_AUC_OOF": pr_auc
    }

    results.append(result)

    # Save summary after each configuration
    pd.DataFrame(results).to_csv(
        REPORT_DIR / "threshold_results.csv",
        index=False
    )

    # Save OOF probabilities for future analysis
    pd.DataFrame({
        "LoanID": df["LoanID"],
        "Actual_Default": y,
        "OOF_Probability": oof_probabilities
    }).to_csv(
        REPORT_DIR / (
            f"oof_{name.lower().replace(' ', '_')}"
            f"_{strategy.lower()}.csv"
        ),
        index=False
    )

    print(f"\n{name} - {strategy}")
    print(f"Best threshold : {best_threshold:.4f}")
    print(f"F1 at 0.50     : {default_metrics['f1']:.4f}")
    print(f"Optimized F1   : {optimized_metrics['f1']:.4f}")
    print(f"Optimized recall: {optimized_metrics['recall']:.4f}")
    print(f"Optimized precision: {optimized_metrics['precision']:.4f}")
    print(f"OOF PR-AUC     : {pr_auc:.4f}")


# ==========================================
# 7. FINAL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "F1_Optimized",
    ascending=False
)

display_cols = [
    "Model",
    "Strategy",
    "Optimized_Threshold",
    "F1_Default",
    "F1_Optimized",
    "Recall_Optimized",
    "Precision_Optimized",
    "PR_AUC_OOF"
]

print("\n========== THRESHOLD COMPARISON ==========")

print(
    results_df[display_cols]
    .round(4)
    .to_string(index=False)
)

results_df.to_csv(
    REPORT_DIR / "threshold_results.csv",
    index=False
)

print("\nThreshold optimization completed.")
print("Results saved to reports/threshold_results.csv")
