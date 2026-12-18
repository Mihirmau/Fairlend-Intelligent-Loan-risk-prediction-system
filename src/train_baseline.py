
from pathlib import Path
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier

# Paths
ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

# Load training data only
df = pd.read_csv(TRAIN_PATH)

X = df.drop(columns=["LoanID", "Default"])
y = df["Default"]

# Separate feature types
numeric_cols = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_cols = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

# Preprocessing fitted separately within each CV fold
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(
        handle_unknown="ignore"
    ), categorical_cols)
])

# Baseline models
models = {
    "Dummy": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    )
}

# Stratified 5-Fold CV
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

print("\n========== FAIRLEND V2 BASELINE TRAINING ==========")

for name, model in models.items():

    print(f"\nTraining: {name}")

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
        n_jobs=-1,
        error_score="raise"
    )

    row = {"Model": name}

    for metric in scoring:
        values = scores[f"test_{metric}"]
        row[f"{metric}_mean"] = values.mean()
        row[f"{metric}_std"] = values.std()

    results.append(row)

    print(f"Accuracy: {row['accuracy_mean']:.4f}")
    print(f"Precision: {row['precision_mean']:.4f}")
    print(f"Recall: {row['recall_mean']:.4f}")
    print(f"F1: {row['f1_mean']:.4f}")
    print(f"ROC-AUC: {row['roc_auc_mean']:.4f}")
    print(f"PR-AUC: {row['pr_auc_mean']:.4f}")

# Save comparison
results_df = pd.DataFrame(results)

output_path = REPORT_DIR / "baseline_cv_results.csv"

results_df.to_csv(output_path, index=False)

print("\n========== BASELINE COMPARISON ==========")
print(results_df.round(4).to_string(index=False))

print(f"\nResults saved to: {output_path}")
print("\n========== COMPLETE ==========")
