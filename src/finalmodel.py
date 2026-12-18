
from pathlib import Path
import json
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from xgboost import XGBClassifier


# ==========================================
# 1. PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data/processed/train.csv"
TEST_PATH = ROOT / "data/processed/test.csv"

PARAMS_PATH = (
    ROOT / "reports/optuna/"
    "xgboost_original_v1_best.json"
)

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports/final"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.17461
SEED = 42


# ==========================================
# 2. LOAD DATA
# ==========================================

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

if train_df["LoanID"].duplicated().any():
    raise ValueError("Duplicate LoanIDs in training data")

if test_df["LoanID"].duplicated().any():
    raise ValueError("Duplicate LoanIDs in test data")

overlap = set(train_df["LoanID"]) & set(test_df["LoanID"])

if overlap:
    raise ValueError("Train/test LoanID overlap detected")

feature_cols = [
    col for col in train_df.columns
    if col not in ["LoanID", "Default"]
]

if not set(feature_cols).issubset(test_df.columns):
    raise ValueError("Test dataset is missing model features")

X_train = train_df[feature_cols]
y_train = train_df["Default"]

X_test = test_df[feature_cols]
y_test = test_df["Default"]

numeric_cols = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_cols = X_train.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("\n========== FAIRLEND V2 ==========")
print("FINAL MODEL TRAINING AND EVALUATION")
print("==================================")

print("Training records:", len(X_train))
print("Test records:", len(X_test))
print("Features:", len(feature_cols))
print("Threshold:", THRESHOLD)


# ==========================================
# 3. LOAD BEST OPTUNA PARAMETERS
# ==========================================

with open(PARAMS_PATH, "r", encoding="utf-8") as file:
    tuning_result = json.load(file)

best_params = tuning_result["Best_Params"]

print("\nLoaded optimized hyperparameters:")
print(json.dumps(best_params, indent=2))


# ==========================================
# 4. BUILD COMPLETE PIPELINE
# ==========================================

preprocessor = ColumnTransformer([
    (
        "num",
        "passthrough",
        numeric_cols
    ),
    (
        "cat",
        OneHotEncoder(handle_unknown="ignore"),
        categorical_cols
    )
])

model = XGBClassifier(
    **best_params,
    objective="binary:logistic",
    eval_metric="logloss",
    scale_pos_weight=1.0,
    tree_method="hist",
    n_jobs=4,
    random_state=SEED
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", model)
])


# ==========================================
# 5. TRAIN ON FULL TRAINING DATA
# ==========================================

print("\nTraining final XGBoost model...", flush=True)

pipeline.fit(X_train, y_train)

print("Training completed.", flush=True)


# ==========================================
# 6. TEST EVALUATION
# ==========================================

# Predict test probabilities exactly once.
# No parameter tuning or threshold search
# is performed using test labels.

probabilities = pipeline.predict_proba(
    X_test
)[:, 1]

predictions = (
    probabilities >= THRESHOLD
).astype(int)

metrics = {
    "Accuracy": accuracy_score(
        y_test, predictions
    ),
    "Balanced_Accuracy": balanced_accuracy_score(
        y_test, predictions
    ),
    "Precision": precision_score(
        y_test, predictions,
        zero_division=0
    ),
    "Recall": recall_score(
        y_test, predictions,
        zero_division=0
    ),
    "F1": f1_score(
        y_test, predictions,
        zero_division=0
    ),
    "ROC_AUC": roc_auc_score(
        y_test, probabilities
    ),
    "PR_AUC": average_precision_score(
        y_test, probabilities
    ),
    "Brier_Score": brier_score_loss(
        y_test, probabilities
    ),
    "Log_Loss": log_loss(
        y_test, probabilities
    )
}

print("\n========== FINAL TEST RESULTS ==========")

for name, value in metrics.items():
    print(f"{name:20}: {value:.5f}")


# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test, predictions, labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

print("\n========== CONFUSION MATRIX ==========")
print(cm)

print("\nTrue Negatives :", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives :", tp)

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Non-Default", "Default"],
        zero_division=0
    )
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Non-Default", "Default"]
)

display.plot(
    cmap="Blues",
    values_format="d"
)

plt.title("FairLend V2 - Final Test Confusion Matrix")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "confusion_matrix.png",
    dpi=200
)

plt.close()


# ==========================================
# 8. SAVE TEST REPORTS
# ==========================================

pd.DataFrame([
    metrics
]).to_csv(
    REPORT_DIR / "test_metrics.csv",
    index=False
)

prediction_df = pd.DataFrame({
    "LoanID": test_df["LoanID"],
    "Actual_Default": y_test,
    "Predicted_Probability": probabilities,
    "Predicted_Class": predictions
})

prediction_df.to_csv(
    REPORT_DIR / "test_predictions.csv",
    index=False
)

with open(
    REPORT_DIR / "classification_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Non-Default", "Default"],
            zero_division=0
        )
    )


# ==========================================
# 9. EXPORT FINAL PIPELINE
# ==========================================

MODEL_PATH = MODEL_DIR / "fairlend_xgboost.joblib"

joblib.dump(
    pipeline,
    MODEL_PATH
)

metadata = {
    "project": "FairLend V2",
    "model": "XGBoost",
    "strategy": "Original - Unweighted",
    "threshold": THRESHOLD,
    "threshold_selection": (
        "F1 optimization using training "
        "out-of-fold predictions"
    ),
    "features": feature_cols,
    "numeric_features": numeric_cols,
    "categorical_features": categorical_cols,
    "target": "Default",
    "positive_class": 1,
    "random_state": SEED,
    "training_rows": len(X_train),
    "test_rows": len(X_test),
    "hyperparameters": best_params,
    "test_metrics": metrics
}

with open(
    MODEL_DIR / "model_metadata.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        metadata,
        file,
        indent=4
    )



reloaded_pipeline = joblib.load(MODEL_PATH)

reloaded_probabilities = (
    reloaded_pipeline.predict_proba(X_test)[:, 1]
)

if not np.allclose(
    probabilities,
    reloaded_probabilities
):
    raise RuntimeError(
        "Saved model predictions do not match"
    )

print("\n========== EXPORT COMPLETE ==========")

print("Model saved:", MODEL_PATH)
print("Metadata saved:", MODEL_DIR / "model_metadata.json")
print("Reports saved:", REPORT_DIR)
print("Reload verification: PASSED")
