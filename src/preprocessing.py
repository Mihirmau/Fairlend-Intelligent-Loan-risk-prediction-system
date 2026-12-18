
from pathlib import Path
import json

import pandas as pd
from sklearn.model_selection import train_test_split

# Project paths
ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "Loan_default.csv"
OUTPUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Default"
ID_COLUMN = "LoanID"
RANDOM_STATE = 42

NUMERICAL_FEATURES = [
    "Age", "Income", "LoanAmount", "CreditScore",
    "MonthsEmployed", "NumCreditLines", "InterestRate",
    "LoanTerm", "DTIRatio"
]

CATEGORICAL_FEATURES = [
    "Education", "EmploymentType", "MaritalStatus",
    "HasMortgage", "HasDependents", "LoanPurpose",
    "HasCoSigner"
]

EXPECTED_COLUMNS = (
    [ID_COLUMN]
    + NUMERICAL_FEATURES
    + CATEGORICAL_FEATURES
    + [TARGET]
)

print("\n========== FAIRLEND V2 PREPROCESSING ==========")

# 1. Load original data
df = pd.read_csv(RAW_PATH)

print(f"\nOriginal shape: {df.shape}")

# 2. Validate schema
if set(df.columns) != set(EXPECTED_COLUMNS):
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    unexpected = set(df.columns) - set(EXPECTED_COLUMNS)

    raise ValueError(
        f"Schema mismatch. Missing: {missing}; "
        f"Unexpected: {unexpected}"
    )

# 3. Validate data quality
if df.isna().any().any():
    raise ValueError("Dataset contains missing values.")

if df.duplicated().any():
    raise ValueError("Dataset contains duplicate rows.")

if df[ID_COLUMN].isna().any() or not df[ID_COLUMN].is_unique:
    raise ValueError("LoanID must be unique and non-null.")

if not df[TARGET].isin([0, 1]).all():
    raise ValueError("Target must contain only 0 and 1.")

for col in NUMERICAL_FEATURES:
    if not pd.api.types.is_numeric_dtype(df[col]):
        raise ValueError(f"{col} is not numerical.")

# 4. Save validated dataset
clean_df = df[EXPECTED_COLUMNS].copy()

clean_df.to_csv(
    OUTPUT_DIR / "clean.csv",
    index=False
)

print(f"Cleaned dataset saved: {clean_df.shape}")

# 5. Stratified train/test split
train_df, test_df = train_test_split(
    clean_df,
    test_size=0.20,
    stratify=clean_df[TARGET],
    random_state=RANDOM_STATE
)

# 6. Save splits
train_df.to_csv(
    OUTPUT_DIR / "train.csv",
    index=False
)

test_df.to_csv(
    OUTPUT_DIR / "test.csv",
    index=False
)

# 7. Verify no overlap
train_ids = set(train_df[ID_COLUMN])
test_ids = set(test_df[ID_COLUMN])

assert train_ids.isdisjoint(test_ids)

assert len(train_df) + len(test_df) == len(clean_df)

# 8. Create split metadata
def class_distribution(data):
    counts = data[TARGET].value_counts().sort_index()
    percentages = (
        data[TARGET].value_counts(normalize=True)
        .sort_index() * 100
    )

    return {
        str(cls): {
            "count": int(counts.get(cls, 0)),
            "percentage": round(
                float(percentages.get(cls, 0)), 4
            )
        }
        for cls in [0, 1]
    }


metadata = {
    "dataset": "FairLend V2 Loan Default",
    "target": TARGET,
    "identifier": ID_COLUMN,
    "random_state": RANDOM_STATE,
    "test_size": 0.20,
    "total_rows": len(clean_df),
    "train_rows": len(train_df),
    "test_rows": len(test_df),
    "numerical_features": NUMERICAL_FEATURES,
    "categorical_features": CATEGORICAL_FEATURES,
    "total_predictive_features": (
        len(NUMERICAL_FEATURES) + len(CATEGORICAL_FEATURES)
    ),
    "full_distribution": class_distribution(clean_df),
    "train_distribution": class_distribution(train_df),
    "test_distribution": class_distribution(test_df),
    "id_overlap": False
}

with open(
    REPORT_DIR / "split_metadata.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metadata, file, indent=4)

# 9. Print summary
print("\nDATASET SPLIT SUMMARY")
print(f"Cleaned: {len(clean_df):,}")
print(f"Training: {len(train_df):,}")
print(f"Testing: {len(test_df):,}")

print("\nTRAINING CLASS DISTRIBUTION")
print(train_df[TARGET].value_counts())
print(
    (train_df[TARGET].value_counts(normalize=True)
     * 100).round(2)
)

print("\nTEST CLASS DISTRIBUTION")
print(test_df[TARGET].value_counts())
print(
    (test_df[TARGET].value_counts(normalize=True)
     * 100).round(2)
)

print("\nNo train/test ID overlap: True")
print("Split metadata saved to reports/split_metadata.json")
print("\n========== PREPROCESSING COMPLETE ==========")
