
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    average_precision_score,
    roc_auc_score
)


# ==========================================
# 1. PATHS AND CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "reports" / "tuned_validation"
OUTPUT_DIR = ROOT / "reports" / "calibration"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = ["xgboost", "lightgbm"]
N_BINS = 10

summary_results = []


print("\n========== FAIRLEND V2 ==========")
print("PROBABILITY CALIBRATION ANALYSIS")
print("================================")


# ==========================================
# 2. CREATE CALIBRATION PLOT
# ==========================================

plt.figure(figsize=(8, 6))

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Perfect Calibration"
)


# ==========================================
# 3. ANALYZE EACH MODEL
# ==========================================

for model_name in MODELS:

    print(f"\nAnalyzing {model_name.upper()}...")

    file_path = INPUT_DIR / f"{model_name}_oof.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing prediction file: {file_path}"
        )

    df = pd.read_csv(file_path)

    actual = df["Actual_Default"].to_numpy()

    probabilities = df[
        "OOF_Probability"
    ].to_numpy()

    if not np.isfinite(probabilities).all():
        raise ValueError(
            f"Invalid probabilities for {model_name}"
        )

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError(
            f"Probabilities outside [0, 1]: {model_name}"
        )

    # ======================================
    # 4. CALIBRATION CURVE
    # ======================================

    # Quantile bins contain approximately
    # equal numbers of observations.

    observed_rate, mean_prediction = calibration_curve(
        actual,
        probabilities,
        n_bins=N_BINS,
        strategy="quantile"
    )

    plt.plot(
        mean_prediction,
        observed_rate,
        marker="o",
        linewidth=2,
        label=model_name.upper()
    )

    # ======================================
    # 5. EXPECTED CALIBRATION ERROR
    # ======================================

    # Use the same quantile-based grouping
    # to calculate calibration error.

    quantile_edges = np.unique(
        np.quantile(
            probabilities,
            np.linspace(0, 1, N_BINS + 1)
        )
    )

    bin_ids = np.digitize(
        probabilities,
        quantile_edges[1:-1],
        right=True
    )

    ece = 0.0
    calibration_rows = []

    for bin_id in range(
        len(quantile_edges) - 1
    ):

        mask = bin_ids == bin_id

        count = int(mask.sum())

        if count == 0:
            continue

        avg_predicted = float(
            probabilities[mask].mean()
        )

        actual_default_rate = float(
            actual[mask].mean()
        )

        gap = abs(
            avg_predicted - actual_default_rate
        )

        # Weighted average of calibration gaps
        ece += (count / len(actual)) * gap

        calibration_rows.append({
            "Bin": bin_id + 1,
            "Count": count,
            "Mean_Predicted": avg_predicted,
            "Actual_Default_Rate": actual_default_rate,
            "Absolute_Gap": gap
        })

    # Save bin-level calibration data
    bins_df = pd.DataFrame(calibration_rows)

    bins_df.to_csv(
        OUTPUT_DIR / (
            f"{model_name}_calibration_bins.csv"
        ),
        index=False
    )

    # ======================================
    # 6. OVERALL PROBABILITY METRICS
    # ======================================

    brier = brier_score_loss(
        actual,
        probabilities
    )

    loss = log_loss(
        actual,
        probabilities
    )

    pr_auc = average_precision_score(
        actual,
        probabilities
    )

    roc_auc = roc_auc_score(
        actual,
        probabilities
    )

    summary_results.append({
        "Model": model_name.upper(),
        "Brier_Score": brier,
        "Log_Loss": loss,
        "ECE": ece,
        "PR_AUC": pr_auc,
        "ROC_AUC": roc_auc
    })

    print(f"Brier Score : {brier:.5f}")
    print(f"Log Loss    : {loss:.5f}")
    print(f"ECE         : {ece:.5f}")
    print(f"PR-AUC      : {pr_auc:.5f}")
    print(f"ROC-AUC     : {roc_auc:.5f}")


# ==========================================
# 7. SAVE CALIBRATION GRAPH
# ==========================================

plt.xlabel("Mean Predicted Default Probability")
plt.ylabel("Observed Default Rate")

plt.title("FairLend V2 - Calibration Curves")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "calibration_curves.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 8. SAVE SUMMARY
# ==========================================

results_df = pd.DataFrame(
    summary_results
)

results_df = results_df.sort_values(
    by="ECE",
    ascending=True
)

results_df.to_csv(
    OUTPUT_DIR / "calibration_summary.csv",
    index=False
)

print("\n========== CALIBRATION RESULTS ==========")

print(
    results_df.round(5).to_string(
        index=False
    )
)

print("\nCalibration analysis completed.")

print("Reports saved to:")
print(OUTPUT_DIR)
