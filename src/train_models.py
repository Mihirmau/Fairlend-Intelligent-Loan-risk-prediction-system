
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# ----------------------------------------
# 1. Paths and dataset
# ----------------------------------------

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data/processed/train.csv"
REPORT_PATH = ROOT / "reports/advanced_baseline_cv.csv"

df = pd.read_csv(TRAIN_PATH)

X = df.drop(columns=["LoanID", "Default"])
y = df["Default"]

print("Training records:", len(X))
print("Predictive features:", X.shape[1])

# ----------------------------------------
# 2. Feature preprocessing
# ----------------------------------------

numeric_cols = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_cols = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

preprocessor = ColumnTransformer([
    ("num", "passthrough", numeric_cols),
    ("cat", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ), categorical_cols)
])

# ----------------------------------------
# 3. Models (without balancing)
# ----------------------------------------

models = {
    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        n_jobs=-1,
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

# ----------------------------------------
# 4. Stratified 5-Fold CV
# ----------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision"
}

results = []

print("\n========== FAIRLEND V2 MODEL TRAINING ==========")

for name, model in models.items():

    print(f"\nTraining: {name}", flush=True)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise"
    )

    row = {"Model": name}

    for metric in scoring:
        values = scores[f"test_{metric}"]

        row[f"{metric}_mean"] = np.mean(values)
        row[f"{metric}_std"] = np.std(values)

    results.append(row)

    # Save after every completed model
    pd.DataFrame(results).to_csv(
        REPORT_PATH, index=False
    )

    print(f"Accuracy : {row['accuracy_mean']:.4f}")
    print(f"Precision: {row['precision_mean']:.4f}")
    print(f"Recall   : {row['recall_mean']:.4f}")
    print(f"F1       : {row['f1_mean']:.4f}")
    print(f"ROC-AUC  : {row['roc_auc_mean']:.4f}")
    print(f"PR-AUC   : {row['pr_auc_mean']:.4f}")

print("\n========== FINAL COMPARISON ==========")

results_df = pd.DataFrame(results)
print(results_df.round(4).to_string(index=False))

print("\nResults saved to:", REPORT_PATH)

