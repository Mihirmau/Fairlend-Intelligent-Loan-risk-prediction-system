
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
# 1. LOAD TRAINING DATA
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
n_categorical = len(categorical_cols)

print("\n========== FAIRLEND V2 SMOTENC ==========")
print("Training records:", len(X))
print("Numerical features:", n_numeric)
print("Categorical features:", n_categorical)


# ==========================================
# 2. PREPROCESSING BEFORE SMOTENC
# ==========================================

# Scaling prevents large numerical ranges
# from dominating nearest-neighbor distances.
# Ordinal encoding is temporary, for SMOTENC.

before_smote = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1
    ), categorical_cols)
])

# Numerical columns appear first,
# categorical columns appear after them.
categorical_indices = list(
    range(n_numeric, n_numeric + n_categorical)
)


# ==========================================
# 3. ENCODING AFTER SMOTENC
# ==========================================

after_smote = ColumnTransformer([
    ("num", "passthrough", list(range(n_numeric))),
    ("cat", OneHotEncoder(
        handle_unknown="ignore"
    ), categorical_indices)
])


# ==========================================
# 4. MODEL CONFIGURATIONS
# ==========================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        objective="binary:logistic",
        eval_metric="logloss",
        n_jobs=-1,
        random_state=42
    ),

    "LightGBM": LGBMClassifier(
        n_estimators=200,
        learning_rate=0.1,
        verbosity=-1,
        n_jobs=-1,
        random_state=42
    )
}


# ==========================================
# 5. STRATIFIED CROSS-VALIDATION
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

fold_records = []
summary_records = []

for name, model in models.items():

    print(f"\nTraining: {name}", flush=True)

    model_results = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y), start=1
    ):

        X_train_fold = X.iloc[train_idx]
        X_val_fold = X.iloc[val_idx]

        y_train_fold = y.iloc[train_idx]
        y_val_fold = y.iloc[val_idx]

        pipeline = Pipeline([
            ("before_smote", before_smote),
            ("smotenc", SMOTENC(
                categorical_features=categorical_indices,
                sampling_strategy=1.0,
                random_state=42,
                k_neighbors=5
            )),
            ("after_smote", after_smote),
            ("classifier", model)
        ])

        # SMOTENC runs ONLY during fit()
        pipeline.fit(X_train_fold, y_train_fold)

        predictions = pipeline.predict(X_val_fold)
        probabilities = pipeline.predict_proba(
            X_val_fold
        )[:, 1]

        metrics = {
            "accuracy": accuracy_score(
                y_val_fold, predictions
            ),
            "precision": precision_score(
                y_val_fold, predictions,
                zero_division=0
            ),
            "recall": recall_score(
                y_val_fold, predictions
            ),
            "f1": f1_score(
                y_val_fold, predictions
            ),
            "roc_auc": roc_auc_score(
                y_val_fold, probabilities
            ),
            "pr_auc": average_precision_score(
                y_val_fold, probabilities
            )
        }

        model_results.append(metrics)

        fold_records.append({
            "Model": name,
            "Strategy": "SMOTENC",
            "Sampling_Ratio": 1.0,
            "Fold": fold,
            **metrics
        })

        pd.DataFrame(fold_records).to_csv(
            REPORT_DIR / "smotenc_fold_results.csv",
            index=False
        )

        print(
            f"Fold {fold}/5 | "
            f"Recall={metrics['recall']:.4f} | "
            f"F1={metrics['f1']:.4f} | "
            f"PR-AUC={metrics['pr_auc']:.4f}",
            flush=True
        )

    summary = {
        "Model": name,
        "Strategy": "SMOTENC",
        "Sampling_Ratio": 1.0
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
        REPORT_DIR / "smotenc_cv_results.csv",
        index=False
    )

    print(f"\n{name} complete.", flush=True)


# ==========================================
# 6. FINAL COMPARISON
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

print("\n========== SMOTENC RESULTS ==========")

print(
    results_df[display_columns]
    .round(4)
    .to_string(index=False)
)

results_df.to_csv(
    REPORT_DIR / "smotenc_cv_results.csv",
    index=False
)

print("\nSMOTENC training completed.")
