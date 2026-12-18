
import pandas as pd
from pathlib import Path

# Dataset location
DATA_PATH = Path("data/raw/Loan_default.csv")

# Load dataset
df = pd.read_csv(DATA_PATH)

print("\n========== FAIRLEND V2 DATASET VALIDATION ==========")

# 1. Dataset dimensions
print("\n1. DATASET SHAPE")
print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")

# 2. Column names and types
print("\n2. COLUMN INFORMATION")
print(df.dtypes.to_string())

# 3. Missing values
print("\n3. MISSING VALUES")
print(df.isnull().sum().to_string())

# 4. Duplicate records
print("\n4. DUPLICATE RECORDS")
print(f"Duplicate rows: {df.duplicated().sum()}")

# 5. Target distribution
print("\n5. TARGET CLASS DISTRIBUTION")
print(df["Default"].value_counts().sort_index())
print("\nClass percentages:")
print((df["Default"].value_counts(normalize=True)
       .sort_index() * 100).round(2))

# 6. Numerical summary
print("\n6. NUMERICAL FEATURE SUMMARY")
print(df.describe().round(2).to_string())

# 7. Categorical features
print("\n7. CATEGORICAL FEATURES")
cat_cols = df.select_dtypes(
    include=["object", "category"]
).columns.drop("LoanID", errors="ignore")

for col in cat_cols:
    print(f"\n{col}:")
    print(df[col].value_counts(dropna=False).to_string())

# 8. Basic validation
print("\n8. BASIC VALIDATION CHECKS")
print("Target contains only 0/1:",
      df["Default"].dropna().isin([0, 1]).all())
print("Loan IDs unique:", df["LoanID"].is_unique)
print("Any missing values:", df.isnull().values.any())

print("\n========== VALIDATION COMPLETE ==========")
