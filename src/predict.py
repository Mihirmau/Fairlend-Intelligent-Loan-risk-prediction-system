
from pathlib import Path
import argparse
import json

import joblib
import numpy as np
import pandas as pd


# ==========================================
# 1. PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "models" / "fairlend_xgboost.joblib"
)

METADATA_PATH = (
    ROOT / "models" / "model_metadata.json"
)


# ==========================================
# 2. LOAD SAVED MODEL
# ==========================================

class FairLendPredictor:

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )

        if not METADATA_PATH.exists():
            raise FileNotFoundError(
                f"Metadata not found: {METADATA_PATH}"
            )

        # Load only trusted model artifacts.
        self.pipeline = joblib.load(MODEL_PATH)

        with open(
            METADATA_PATH,
            "r",
            encoding="utf-8"
        ) as file:
            self.metadata = json.load(file)

        self.features = self.metadata["features"]

        self.numeric_features = self.metadata[
            "numeric_features"
        ]

        self.categorical_features = self.metadata[
            "categorical_features"
        ]

        self.threshold = float(
            self.metadata["threshold"]
        )

    # ======================================
    # 3. INPUT VALIDATION
    # ======================================

    def validate(self, data):

        if isinstance(data, dict):
            data = [data]

        df = pd.DataFrame(data)

        if df.empty:
            raise ValueError(
                "No borrower records provided."
            )

        missing = [
            col for col in self.features
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required features: {missing}"
            )

        # Ignore extra columns such as LoanID.
        df = df[self.features].copy()

        # Validate numerical features.
        for col in self.numeric_features:

            if df[col].isna().any():
                raise ValueError(
                    f"Missing numerical values: {col}"
                )

            df[col] = pd.to_numeric(
                df[col],
                errors="raise"
            )

            if not np.isfinite(
                df[col].to_numpy(dtype=float)
            ).all():
                raise ValueError(
                    f"Invalid numerical values: {col}"
                )

        # Validate categorical features.
        for col in self.categorical_features:

            if df[col].isna().any():
                raise ValueError(
                    f"Missing categorical values: {col}"
                )

            if not df[col].map(
                lambda value: isinstance(value, str)
            ).all():
                raise ValueError(
                    f"Categorical values must be strings: {col}"
                )

            if df[col].str.strip().eq("").any():
                raise ValueError(
                    f"Empty categorical values: {col}"
                )

        # Model's original training feature order
        return df[self.features]

    # ======================================
    # 4. GENERATE PREDICTIONS
    # ======================================

    def predict(self, data):

        df = self.validate(data)

        probabilities = (
            self.pipeline.predict_proba(df)[:, 1]
        )

        predicted_classes = (
            probabilities >= self.threshold
        ).astype(int)

        results = []

        for probability, predicted_class in zip(
            probabilities, predicted_classes
        ):

            results.append({
                "default_probability": float(
                    probability
                ),
                "predicted_default": int(
                    predicted_class
                ),
                "threshold": self.threshold,
                "risk_label": (
                    "Flagged for review"
                    if predicted_class == 1
                    else "Not flagged"
                )
            })

        return results

    # ======================================
    # 5. BATCH CSV INFERENCE
    # ======================================

    def predict_csv(self, input_path, output_path):

        input_df = pd.read_csv(input_path)

        predictions = self.predict(input_df)

        output_df = input_df.copy()

        output_df["default_probability"] = [
            p["default_probability"]
            for p in predictions
        ]

        output_df["predicted_default"] = [
            p["predicted_default"]
            for p in predictions
        ]

        output_df["risk_label"] = [
            p["risk_label"]
            for p in predictions
        ]

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        output_df.to_csv(
            output_path,
            index=False
        )

        return output_df


# ==========================================
# 6. COMMAND-LINE INTERFACE
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="FairLend V2 prediction"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to input borrower CSV"
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Path to output predictions CSV"
    )

    args = parser.parse_args()

    predictor = FairLendPredictor()

    results = predictor.predict_csv(
        args.input,
        args.output
    )

    print("\n========== FAIRLEND V2 ==========")
    print("BATCH PREDICTION COMPLETED")
    print("================================")

    print("Records processed:", len(results))
    print(
        "Flagged borrowers:",
        int(results["predicted_default"].sum())
    )

    print("Predictions saved to:", args.output)


if __name__ == "__main__":
    main()
