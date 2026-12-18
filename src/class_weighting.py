
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


# ==========================================
# 1. PATHS AND DATASET
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
REPORT_PATH = ROOT / "reports" / "weighted_cv_results.csv"

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(TRAIN_PATH)

X = df.drop(columns=["LoanID", "Default"])
y = df["Default"]

print("\n========== FAIRLEND V2 ==========")
print("CLASS-WEIGHTED MODEL TRAINING")
print("=================================")

print(f"Training records: {len(X)}")
print(f"Predictive features: {X.shape[1]}")


# ==========================================
# 2. IDENTIFY FEATURE TYPES
# ==========================================

numeric_cols = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_cols = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print(f"Numerical features: {len(numeric_cols)}")
print(f"Categorical features: {len(categorical_cols)}")


# ==========================================
# 3. STRATIFIED 5-FOLD CROSS-VALIDATION
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ==========================================
# 4. MODELS TO TRAIN
# ==========================================

models = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "XGBoost",
    "LightGBM"
]

results = []
fold_records = []


# ==========================================
# 5. TRAINING LOOP
# ==========================================

for name in models:

    print(f"\n{'=' * 45}")
    print(f"Training: {name}")
    print(f"{'=' * 45}", flush=True)

    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y), start=1
    ):

        # Split current fold
        X_tr = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_tr = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        # Calculate class weight using training fold only
        negative = (y_tr == 0).sum()
        positive = (y_tr == 1).sum()

        weight_ratio = negative / positive

        # Preprocessing fitted only on training fold
        preprocessor = ColumnTransformer([
            (
                "num",
                StandardScaler(),
                numeric_cols
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_cols
            )
        ])

        # ----------------------------------
        # Select class-weighted model
        # ----------------------------------

        if name == "Logistic Regression":

            model = LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=42
            )

        elif name == "Decision Tree":

            model = DecisionTreeClassifier(
                class_weight="balanced",
                random_state=42
            )

        elif name == "Random Forest":

            model = RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                n_jobs=-1,
                random_state=42
            )

        elif name == "XGBoost":

            model = XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                objective="binary:logistic",
                eval_metric="logloss",
                scale_pos_weight=weight_ratio,
                n_jobs=-1,
                random_state=42
            )

        elif name == "LightGBM":

            model = LGBMClassifier(
                n_estimators=200,
                learning_rate=0.1,
                class_weight="balanced",
                verbosity=-1,
                n_jobs=-1,
                random_state=42
            )

        # ----------------------------------
        # Complete ML pipeline
        # ----------------------------------

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", model)
        ])

        pipeline.fit(X_tr, y_tr)

        predictions = pipeline.predict(X_val)
        probabilities = pipeline.predict_proba(X_val)[:, 1]

        # ----------------------------------
        # Evaluate current fold
        # ----------------------------------

        metrics = {
            "accuracy": accuracy_score(
                y_val, predictions
            ),
            "precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_val, predictions
            ),
            "f1": f1_score(
                y_val, predictions
            ),
            "roc_auc": roc_auc_score(
                y_val, probabilities
            ),
            "pr_auc": average_precision_score(
                y_val, probabilities
            )
        }

        fold_results.append(metrics)

        fold_record = {
            "Model": name,
            "Strategy": "Class Weighting",
            "Fold": fold,
            "Weight_Ratio": weight_ratio,
            **metrics
        }

        fold_records.append(fold_record)

        # Save individual fold results
        pd.DataFrame(fold_records).to_csv(
            ROOT / "reports" / "weighted_fold_results.csv",
            index=False
        )

        print(
            f"Fold {fold}/5 | "
            f"Accuracy={metrics['accuracy']:.4f} | "
            f"Recall={metrics['recall']:.4f} | "
            f"F1={metrics['f1']:.4f} | "
            f"PR-AUC={metrics['pr_auc']:.4f}",
            flush=True
        )

    # ======================================
    # 6. CALCULATE MEAN AND STD
    # ======================================

    row = {
        "Model": name,
        "Strategy": "Class Weighting"
    }

    for metric in fold_results[0]:

        values = [
            result[metric]
            for result in fold_results
        ]

        row[f"{metric}_mean"] = np.mean(values)
        row[f"{metric}_std"] = np.std(values)

    results.append(row)

    # Save results after each model
    pd.DataFrame(results).to_csv(
        REPORT_PATH,
        index=False
    )

    print(f"\n{name} - 5-Fold CV Results")

    for metric in fold_results[0]:
        print(
            f"{metric.upper():12}: "
            f"{row[f'{metric}_mean']:.4f} "
            f"(+/- {row[f'{metric}_std']:.4f})"
        )


# ==========================================
# 7. FINAL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="pr_auc_mean",
    ascending=False
)

print("\n=========================================")
print("FINAL CLASS-WEIGHTED MODEL COMPARISON")
print("=========================================")

display_cols = [
    "Model",
    "accuracy_mean",
    "precision_mean",
    "recall_mean",
    "f1_mean",
    "roc_auc_mean",
    "pr_auc_mean"
]

print(
    results_df[display_cols]
    .round(4)
    .to_string(index=False)
)

results_df.to_csv(REPORT_PATH, index=False)

print("\nReports saved:")
print("reports/weighted_cv_results.csv")
print("reports/weighted_fold_results.csv")

print("\n========== TRAINING COMPLETE ==========")
