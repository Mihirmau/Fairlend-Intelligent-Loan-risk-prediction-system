

from pathlib import Path
import json

import numpy as np
import pandas as pd
import optuna

from sklearn.model_selection import StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data/processed/train.csv"

OUTPUT_DIR = ROOT / "reports/optuna"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_TRIALS = 15
N_FOLDS = 5
SEED = 42

optuna.logging.set_verbosity(
    optuna.logging.WARNING
)

# ==========================================
# 2. LOAD TRAINING DATA
# ==========================================

df = pd.read_csv(TRAIN_PATH)

X = df.drop(columns=["LoanID", "Default"])
y = df["Default"]

numeric_cols = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_cols = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

cv = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=SEED
)

folds = list(cv.split(X, y))

print("\n========== FAIRLEND V2 OPTUNA ==========")
print("Training records:", len(X))
print("Cross-validation folds:", N_FOLDS)
print("Trials per configuration:", N_TRIALS)


# ==========================================
# 3. MODEL FACTORY
# ==========================================

def create_model(name, weighted, params, ratio):

    if name == "LightGBM":
        return LGBMClassifier(
            **params,
            class_weight="balanced" if weighted else None,
            verbosity=-1,
            n_jobs=4,
            random_state=SEED
        )

    if name == "XGBoost":
        return XGBClassifier(
            **params,
            scale_pos_weight=ratio if weighted else 1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=4,
            random_state=SEED
        )

    raise ValueError("Unknown model")


# ==========================================
# 4. HYPERPARAMETER SEARCH SPACE
# ==========================================

def suggest_parameters(trial, name):

    if name == "LightGBM":
        return {
            "n_estimators": trial.suggest_int(
                "n_estimators", 150, 500
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.02, 0.15, log=True
            ),
            "num_leaves": trial.suggest_int(
                "num_leaves", 15, 63
            ),
            "max_depth": trial.suggest_int(
                "max_depth", 3, 10
            ),
            "min_child_samples": trial.suggest_int(
                "min_child_samples", 20, 100
            ),
            "subsample": trial.suggest_float(
                "subsample", 0.7, 1.0
            ),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.7, 1.0
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", 0.01, 10.0, log=True
            )
        }

    return {
        "n_estimators": trial.suggest_int(
            "n_estimators", 150, 500
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.02, 0.15, log=True
        ),
        "max_depth": trial.suggest_int(
            "max_depth", 3, 8
        ),
        "min_child_weight": trial.suggest_int(
            "min_child_weight", 1, 10
        ),
        "subsample": trial.suggest_float(
            "subsample", 0.7, 1.0
        ),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.7, 1.0
        ),
        "reg_lambda": trial.suggest_float(
            "reg_lambda", 0.01, 10.0, log=True
        )
    }


# ==========================================
# 5. OPTUNA OBJECTIVE FUNCTION
# ==========================================

def make_objective(name, weighted):

    def objective(trial):

        params = suggest_parameters(trial, name)
        fold_scores = []

        for train_idx, val_idx in folds:

            X_tr = X.iloc[train_idx]
            X_val = X.iloc[val_idx]

            y_tr = y.iloc[train_idx]
            y_val = y.iloc[val_idx]

            # Calculate weight from training fold
            negative = (y_tr == 0).sum()
            positive = (y_tr == 1).sum()

            weight_ratio = negative / positive

            # Preprocessing is fitted separately
            # inside every CV training fold.
            preprocessor = ColumnTransformer([
                ("num", "passthrough", numeric_cols),
                ("cat", OneHotEncoder(
                    handle_unknown="ignore"
                ), categorical_cols)
            ])

            model = create_model(
                name, weighted, params, weight_ratio
            )

            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("classifier", model)
            ])

            pipeline.fit(X_tr, y_tr)

            probabilities = pipeline.predict_proba(
                X_val
            )[:, 1]

            score = average_precision_score(
                y_val, probabilities
            )

            fold_scores.append(score)

        mean_score = float(np.mean(fold_scores))

        trial.set_user_attr(
            "cv_std", float(np.std(fold_scores))
        )

        return mean_score

    return objective


# ==========================================
# 6. OPTIMIZE FOUR CONFIGURATIONS
# ==========================================

configurations = [
    ("LightGBM", False),
    ("LightGBM", True),
    ("XGBoost", False),
    ("XGBoost", True)
]

summary_results = []

storage_url = (
    "sqlite:///" +
    (OUTPUT_DIR / "optuna_studies.db")
    .resolve().as_posix()
)

for index, (name, weighted) in enumerate(configurations):

    strategy = "Weighted" if weighted else "Original"

    study_name = (
        f"{name.lower()}_{strategy.lower()}_v1"
    )

    print(
        f"\nOptimizing: {name} | {strategy}",
        flush=True
    )

    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=SEED + index
        )
    )

    completed = sum(
        t.state == optuna.trial.TrialState.COMPLETE
        for t in study.trials
    )

    remaining = max(0, N_TRIALS - completed)

    if remaining > 0:

        def print_progress(study, trial):
            print(
                f"Trial {trial.number + 1} | "
                f"PR-AUC={trial.value:.5f} | "
                f"Best={study.best_value:.5f}",
                flush=True
            )

        study.optimize(
            make_objective(name, weighted),
            n_trials=remaining,
            n_jobs=1,
            callbacks=[print_progress],
            gc_after_trial=True
        )

    else:
        print("Previously completed trials found.")

    # Save trial history
    study.trials_dataframe().to_csv(
        OUTPUT_DIR / f"{study_name}_trials.csv",
        index=False
    )

    # Best parameters
    best_params = study.best_params

    # Fixed LightGBM parameter not searched
    if name == "LightGBM":
        best_params["subsample_freq"] = 1

    result = {
        "Model": name,
        "Strategy": strategy,
        "Best_PR_AUC": study.best_value,
        "CV_STD": study.best_trial.user_attrs.get(
            "cv_std"
        ),
        "Best_Trial": study.best_trial.number,
        "Completed_Trials": sum(
            t.state == optuna.trial.TrialState.COMPLETE
            for t in study.trials
        ),
        "Best_Params": best_params
    }

    summary_results.append(result)

    with open(
        OUTPUT_DIR / f"{study_name}_best.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(result, file, indent=4)

    # Save summary after each model
    summary_df = pd.DataFrame(summary_results)

    summary_df.drop(
        columns=["Best_Params"]
    ).to_csv(
        OUTPUT_DIR / "tuning_summary.csv",
        index=False
    )

    print(
        f"\nBest PR-AUC: {study.best_value:.5f}",
        flush=True
    )


# ==========================================
# 7. FINAL RESULTS
# ==========================================

summary_df = pd.DataFrame(summary_results)

summary_df = summary_df.sort_values(
    "Best_PR_AUC", ascending=False
)

print("\n========== OPTUNA RESULTS ==========")

print(
    summary_df[
        ["Model", "Strategy", "Best_PR_AUC", "CV_STD"]
    ].round(5).to_string(index=False)
)

print("\nOptimization completed.")
print("Results saved to reports/optuna/")
