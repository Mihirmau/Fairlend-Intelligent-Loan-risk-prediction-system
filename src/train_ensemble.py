
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ==========================================
# 1. PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "reports" / "tuned_validation"
OUTPUT_DIR = ROOT / "reports" / "ensemble"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD OUT-OF-FOLD PREDICTIONS
# ==========================================

xgb = pd.read_csv(
    INPUT_DIR / "xgboost_oof.csv"
)

lgb = pd.read_csv(
    INPUT_DIR / "lightgbm_oof.csv"
)

required = {
    "LoanID",
    "Actual_Default",
    "OOF_Probability"
}

for name, frame in [("XGBoost", xgb), ("LightGBM", lgb)]:
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing columns in {name} predictions")

    if frame["LoanID"].isna().any():
        raise ValueError(f"Missing LoanID in {name}")

    if frame["LoanID"].duplicated().any():
        raise ValueError(f"Duplicate LoanID in {name}")

xgb = xgb.rename(columns={
    "Actual_Default": "Actual_XGB",
    "OOF_Probability": "XGB_Probability"
})

lgb = lgb.rename(columns={
    "Actual_Default": "Actual_LGB",
    "OOF_Probability": "LGB_Probability"
})

df = xgb.merge(
    lgb,
    on="LoanID",
    how="inner",
    validate="one_to_one"
)

if len(df) != len(xgb) or len(df) != len(lgb):
    raise ValueError(
        "Prediction files have mismatched LoanIDs"
    )

if not (
    df["Actual_XGB"] == df["Actual_LGB"]
).all():
    raise ValueError(
        "Actual labels do not match between models"
    )

y = df["Actual_XGB"].to_numpy()

xgb_probs = df["XGB_Probability"].to_numpy()
lgb_probs = df["LGB_Probability"].to_numpy()

for name, probs in [
    ("XGBoost", xgb_probs),
    ("LightGBM", lgb_probs)
]:
    if not np.isfinite(probs).all():
        raise ValueError(f"Invalid probabilities: {name}")

    if ((probs < 0) | (probs > 1)).any():
        raise ValueError(f"Probabilities out of range: {name}")

print("\n========== FAIRLEND V2 ==========")
print("ENSEMBLE LEARNING")
print("================================")

print("Records:", len(df))
print("Actual default rate:", round(y.mean(), 5))

correlation = np.corrcoef(
    xgb_probs, lgb_probs
)[0, 1]

print(
    "Prediction correlation:",
    round(float(correlation), 5)
)


# ==========================================
# 3. ENSEMBLE CONFIGURATIONS
# ==========================================

configurations = {
    "XGBoost Only": 1.0,
    "LightGBM Only": 0.0,
    "Soft Voting 50-50": 0.5,
    "Soft Voting 70-30": 0.7,
    "Soft Voting 30-70": 0.3
}

# Weight represents the XGBoost contribution.
# LightGBM receives the remaining contribution.


# ==========================================
# 4. EVALUATION FUNCTIONS
# ==========================================

def evaluate_threshold(actual, probs, threshold):

    predicted = (probs >= threshold).astype(int)

    return {
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "Recall": recall_score(actual, predicted),
        "F1": f1_score(actual, predicted)
    }


def find_best_threshold(actual, probs):

    precision, recall, thresholds = (
        precision_recall_curve(actual, probs)
    )

    f1 = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    index = int(np.argmax(f1))

    return float(thresholds[index])


# ==========================================
# 5. EVALUATE ALL CONFIGURATIONS
# ==========================================

results = []
threshold_records = []

for name, xgb_weight in configurations.items():

    lgb_weight = 1.0 - xgb_weight

    probabilities = (
        xgb_weight * xgb_probs
        + lgb_weight * lgb_probs
    )

    # Threshold-independent metrics
    pr_auc = average_precision_score(
        y, probabilities
    )

    roc_auc = roc_auc_score(
        y, probabilities
    )

    brier = brier_score_loss(
        y, probabilities
    )

    loss = log_loss(
        y, probabilities
    )

    # Find exploratory F1-optimal threshold
    best_threshold = find_best_threshold(
        y, probabilities
    )

    default_metrics = evaluate_threshold(
        y, probabilities, 0.50
    )

    optimized_metrics = evaluate_threshold(
        y, probabilities, best_threshold
    )

    results.append({
        "Model": name,
        "XGB_Weight": xgb_weight,
        "LGB_Weight": lgb_weight,
        "PR_AUC": pr_auc,
        "ROC_AUC": roc_auc,
        "Brier_Score": brier,
        "Log_Loss": loss,
        "Best_Threshold": best_threshold,
        "F1_Default": default_metrics["F1"],
        "F1_Optimized": optimized_metrics["F1"],
        "Precision_Optimized": optimized_metrics["Precision"],
        "Recall_Optimized": optimized_metrics["Recall"],
        "Accuracy_Optimized": optimized_metrics["Accuracy"]
    })

    # Save predictions for later calibration
    df[name + "_Probability"] = probabilities

    # Save threshold comparisons
    for threshold in np.arange(0.05, 0.951, 0.05):

        metrics = evaluate_threshold(
            y, probabilities, threshold
        )

        threshold_records.append({
            "Model": name,
            "Threshold": round(float(threshold), 3),
            **metrics
        })

    threshold_records.append({
        "Model": name,
        "Threshold": best_threshold,
        **optimized_metrics
    })

    print(
        f"{name}: "
        f"PR-AUC={pr_auc:.5f}, "
        f"F1={optimized_metrics['F1']:.5f}, "
        f"Threshold={best_threshold:.5f}",
        flush=True
    )


# ==========================================
# 6. SAVE RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "PR_AUC",
    ascending=False
)

results_df.to_csv(
    OUTPUT_DIR / "ensemble_results.csv",
    index=False
)

pd.DataFrame(threshold_records).to_csv(
    OUTPUT_DIR / "ensemble_thresholds.csv",
    index=False
)

df.to_csv(
    OUTPUT_DIR / "ensemble_oof_predictions.csv",
    index=False
)

print("\n========== ENSEMBLE RESULTS ==========")

display_columns = [
    "Model",
    "PR_AUC",
    "ROC_AUC",
    "Brier_Score",
    "Best_Threshold",
    "F1_Optimized",
    "Precision_Optimized",
    "Recall_Optimized"
]

print(
    results_df[display_columns]
    .round(5)
    .to_string(index=False)
)

print("\nPrediction correlation:", round(
    float(correlation), 5
))

print("\nEnsemble evaluation completed.")
print("Reports saved to:", OUTPUT_DIR)
