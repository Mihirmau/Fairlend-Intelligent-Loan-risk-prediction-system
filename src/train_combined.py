
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler, OrdinalEncoder, OneHotEncoder
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score
)

from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


# ==========================================
# 1. PATHS AND DATA
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(
    ROOT / "data" / "processed" / "train.csv"
)

X = df.drop(columns=["LoanID", "Default"])
y = df["Default"]

numeric_cols = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_cols = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

n_numeric = len(numeric_cols)

categorical_indices = list(
    range(n_numeric, n_numeric + len(categorical_cols))
)

# 60% non-default / 40% default
# SMOTENC uses minority/majority ratio
SAMPLING_RATIO = 0.40 / 0.60

print("\n====== FAIRLEND V2 COMBINED TRAINING ======")
print("Training records:", len(X))
print("SMOTENC target: 60:40")
print("Cross-validation: Stratified 5-Fold")


# ==========================================
# 2. CROSS-VALIDATION
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

models = [
    "Logistic Regression",
    "XGBoost",
    "LightGBM"
]

fold_records = []
summary_records = []


# ==========================================
# 3. TRAIN ALL MODELS
# ==========================================

for name in models:

    print(f"\nTraining: {name}", flush=True)

    model_results = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y), start=1
    ):

        X_tr = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_tr = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        # Original class counts in this training fold
        majority_count = int((y_tr == 0).sum())

        # SMOTENC resamples to this minority count
        target_minority = int(
            majority_count * SAMPLING_RATIO
        )

        # Calculate weights from resampled distribution
        weight_ratio = (
            majority_count / target_minority
        )

        class_weights = {
            0: 1.0,
            1: weight_ratio
        }

        # ----------------------------------
        # Preprocessing before SMOTENC
        # ----------------------------------

        before_smote = ColumnTransformer([
            ("num", StandardScaler(), numeric_cols),
            ("cat", OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1
            ), categorical_cols)
        ])

        # ----------------------------------
        # Encoding after SMOTENC
        # ----------------------------------

        after_smote = ColumnTransformer([
            (
                "num",
                "passthrough",
                list(range(n_numeric))
            ),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                categorical_indices
            )
        ])

        # ----------------------------------
        # Select weighted model
        # ----------------------------------

        if name == "Logistic Regression":

            model = LogisticRegression(
                class_weight=class_weights,
                max_iter=1000,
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

        else:

            model = LGBMClassifier(
                n_estimators=200,
                learning_rate=0.1,
                class_weight=class_weights,
                verbosity=-1,
                n_jobs=-1,
                random_state=42
            )

        # ----------------------------------
        # Combined pipeline
        # ----------------------------------

        pipeline = Pipeline([
            ("before_smote", before_smote),
            ("smotenc", SMOTENC(
                categorical_features=categorical_indices,
                sampling_strategy=SAMPLING_RATIO,
                random_state=42,
                k_neighbors=5
            )),
            ("after_smote", after_smote),
            ("classifier", model)
        ])

        # SMOTENC and preprocessing run
        # only on training data during fit
        pipeline.fit(X_tr, y_tr)

        predictions = pipeline.predict(X_val)
        probabilities = pipeline.predict_proba(
            X_val
        )[:, 1]

        # ----------------------------------
        # Evaluate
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

        model_results.append(metrics)

        fold_records.append({
            "Model": name,
            "Strategy": "SMOTENC + Class Weighting",
            "Sampling_Ratio": SAMPLING_RATIO,
            "Fold": fold,
            "Weight_Ratio": weight_ratio,
            **metrics
        })

        pd.DataFrame(fold_records).to_csv(
            REPORT_DIR / "combined_fold_results.csv",
            index=False
        )

        print(
            f"Fold {fold}/5 | "
            f"Recall={metrics['recall']:.4f} | "
            f"F1={metrics['f1']:.4f} | "
            f"PR-AUC={metrics['pr_auc']:.4f}",
            flush=True
        )

    # ======================================
    # 4. MEAN AND STD
    # ======================================

    summary = {
        "Model": name,
        "Strategy": "SMOTENC + Class Weighting",
        "Sampling_Ratio": SAMPLING_RATIO
    }

    for metric in model_results[0]:

        values = [
            result[metric]
            for result in model_results
        ]

        summary[f"{metric}_mean"] = np.mean(values)
        summary[f"{metric}_std"] = np.std(values)

    summary_records.append(summary)

    pd.DataFrame(summary_records).to_csv(
        REPORT_DIR / "combined_cv_results.csv",
        index=False
    )

    print(f"\n{name} completed.", flush=True)


# ==========================================
# 5. FINAL COMPARISON
# ==========================================

results_df = pd.DataFrame(summary_records)

results_df = results_df.sort_values(
    "pr_auc_mean",
    ascending=False
)

display_columns = [
    "Model",
    "accuracy_mean",
    "precision_mean",
    "recall_mean",
    "f1_mean",
    "roc_auc_mean",
    "pr_auc_mean"
]

print("\n========== COMBINED RESULTS ==========")

print(
    results_df[display_columns]
    .round(4)
    .to_string(index=False)
)

results_df.to_csv(
    REPORT_DIR / "combined_cv_results.csv",
    index=False
)

print("\nCombined training completed.")
