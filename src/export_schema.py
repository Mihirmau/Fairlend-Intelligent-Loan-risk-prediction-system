
from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data/processed/train.csv"
METADATA_PATH = ROOT / "models/model_metadata.json"

OUTPUT_DIR = ROOT / "docs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Load existing model metadata and training data
with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

df = pd.read_csv(TRAIN_PATH)

numeric_features = metadata["numeric_features"]
categorical_features = metadata["categorical_features"]
all_features = metadata["features"]

schema = {
    "project": "FairLend V2",
    "model": metadata["model"],
    "threshold": metadata["threshold"],
    "total_features": len(all_features),
    "features": {}
}

for feature in all_features:

    if feature in numeric_features:

        schema["features"][feature] = {
            "type": "numeric",
            "required": True,
            "training_min": float(df[feature].min()),
            "training_max": float(df[feature].max())
        }

    elif feature in categorical_features:

        categories = sorted(
            df[feature].dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        schema["features"][feature] = {
            "type": "categorical",
            "required": True,
            "training_categories": categories
        }

    else:
        raise ValueError(
            f"Unrecognized feature: {feature}"
        )


# Save JSON schema
output_path = OUTPUT_DIR / "input_schema.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(schema, f, indent=4)


# Print summary
print("\n========== FAIRLEND V2 ==========")
print("INPUT SCHEMA EXPORTED")
print("================================")

print("Total features:", len(all_features))
print("Numerical:", len(numeric_features))
print("Categorical:", len(categorical_features))

print("\nNUMERICAL FEATURES:")
for feature in numeric_features:
    print(" -", feature)

print("\nCATEGORICAL FEATURES:")
for feature in categorical_features:
    print(" -", feature)
    print(
        "   Categories:",
        schema["features"][feature]["training_categories"]
    )

print("\nSchema saved to:", output_path)
