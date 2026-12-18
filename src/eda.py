
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DATA_PATH = Path("data/raw/Loan_default.csv")
OUTPUT_DIR = Path("reports/eda")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

TARGET = "Default"
ID_COL = "LoanID"

numeric_cols = [
    "Age", "Income", "LoanAmount", "CreditScore",
    "MonthsEmployed", "NumCreditLines", "InterestRate",
    "LoanTerm", "DTIRatio"
]

categorical_cols = [
    "Education", "EmploymentType", "MaritalStatus",
    "HasMortgage", "HasDependents", "LoanPurpose",
    "HasCoSigner"
]

sns.set_theme(style="whitegrid")

# 1. Numerical feature distributions
df[numeric_cols].hist(
    bins=30, figsize=(16, 12), edgecolor="black"
)
plt.suptitle("FairLend V2 - Numerical Feature Distributions")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "numerical_distributions.png", dpi=150)
plt.close()

# 2. Correlation heatmap
corr = df[numeric_cols + [TARGET]].corr()

plt.figure(figsize=(12, 9))
sns.heatmap(
    corr, annot=True, fmt=".2f",
    cmap="coolwarm", center=0
)
plt.title("Numerical Feature Correlation Matrix")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)
plt.close()

# 3. Default rate by categorical feature
category_results = []

for col in categorical_cols:
    rates = (
        df.groupby(col)[TARGET]
        .agg(["mean", "count"])
        .reset_index()
    )
    rates["default_rate_percent"] = rates["mean"] * 100
    rates["feature"] = col
    rates = rates.rename(columns={col: "category"})

    category_results.append(
        rates[["feature", "category", "count",
               "default_rate_percent"]]
    )

category_summary = pd.concat(
    category_results, ignore_index=True
)

category_summary.to_csv(
    OUTPUT_DIR / "categorical_default_rates.csv",
    index=False
)

fig, axes = plt.subplots(4, 2, figsize=(16, 18))
axes = axes.flatten()

for i, col in enumerate(categorical_cols):
    rates = (
        df.groupby(col)[TARGET].mean() * 100
    ).sort_values(ascending=False)

    sns.barplot(
        x=rates.index.astype(str),
        y=rates.values,
        ax=axes[i],
        color="steelblue"
    )
    axes[i].set_title(f"Default Rate by {col}")
    axes[i].set_ylabel("Default Rate (%)")
    axes[i].tick_params(axis="x", rotation=25)

axes[-1].axis("off")
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "categorical_default_rates.png",
    dpi=150
)
plt.close()

# 4. Numeric outlier inspection
outlier_results = []

for col in numeric_cols:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    count = ((df[col] < lower) | (df[col] > upper)).sum()

    outlier_results.append({
        "feature": col,
        "lower_bound": lower,
        "upper_bound": upper,
        "outlier_count": int(count),
        "outlier_percent": round(
            count / len(df) * 100, 2
        )
    })

pd.DataFrame(outlier_results).to_csv(
    OUTPUT_DIR / "outlier_summary.csv",
    index=False
)

# 5. Correlation with target
target_corr = (
    corr[TARGET]
    .drop(TARGET)
    .sort_values(key=abs, ascending=False)
)

target_corr.to_csv(
    OUTPUT_DIR / "target_correlations.csv",
    header=["pearson_correlation"]
)

print("\n========== FAIRLEND V2 EDA ==========")

print("\nTarget correlations:")
print(target_corr.round(4).to_string())

print("\nCategorical default rates:")
print(category_summary.to_string(index=False))

print("\nEDA completed successfully!")
print(f"Reports saved to: {OUTPUT_DIR.resolve()}")
