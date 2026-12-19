"""Age sensitivity analysis for FairLend V2.

Trains experimental XGBoost and EBM candidates without the Age feature.
Original trained models are never modified. Tuning uses training data only:
tuning cross-validation on the fit split, threshold selection on a validation
split, and one final evaluation on the held-out test split.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dice_engine import load_model as load_dice_model  # noqa: E402
from ebm_model import (  # noqa: E402
    evaluate_predictions,
    optimize_decision_threshold,
    to_jsonable,
)
from ebm_pipeline import (  # noqa: E402
    load_policy as load_ebm_policy,
    resolve_path,
    timestamp,
    train_v2_ebm,
    write_json,
)

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "fairness" / "age_sensitivity"
XGB_MODEL_PATH = ROOT / "models" / "age_excluded_xgboost.joblib"
XGB_META_PATH = ROOT / "models" / "age_excluded_xgboost_metadata.json"
EBM_MODEL_PATH = ROOT / "models" / "age_excluded_ebm.joblib"
EBM_META_PATH = ROOT / "models" / "age_excluded_ebm_metadata.json"
EXCLUDED_FEATURE = "Age"
RANDOM_STATE = 42


def _feature_lists(metadata):
    features = [f for f in metadata["features"] if f != EXCLUDED_FEATURE]
    numeric = [f for f in metadata["numeric_features"] if f != EXCLUDED_FEATURE]
    categorical = [f for f in metadata["categorical_features"] if f != EXCLUDED_FEATURE]
    return features, numeric, categorical


def _xgboost_pipeline(numeric_cols, categorical_cols, params):
    preprocessor = ColumnTransformer(
        [
            ("num", "passthrough", numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ]
    )
    classifier = XGBClassifier(
        **params,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=1.0,
        tree_method="hist",
        n_jobs=4,
        random_state=RANDOM_STATE,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def train_age_excluded_xgboost(
    train_df,
    test_df,
    metadata,
    trials=6,
    cv_folds=3,
    xgb_model_path=XGB_MODEL_PATH,
    xgb_meta_path=XGB_META_PATH,
    report_dir=REPORT_DIR,
):
    features, numeric, categorical = _feature_lists(metadata)
    target = metadata.get("target", "Default")
    X = train_df[features].copy()
    y = train_df[target].astype(int)
    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    X_test = test_df[features].copy()
    y_test = test_df[target].astype(int)

    space = {
        "n_estimators": (150, 450),
        "learning_rate": (0.02, 0.15),
        "max_depth": (2, 5),
        "min_child_weight": (1, 8),
        "subsample": (0.6, 1.0),
        "colsample_bytree": (0.6, 1.0),
        "reg_lambda": (0.1, 5.0),
    }

    def build_params(trial):
        return {
            "n_estimators": trial.suggest_int("n_estimators", *space["n_estimators"], step=25),
            "learning_rate": trial.suggest_float("learning_rate", *space["learning_rate"], log=True),
            "max_depth": trial.suggest_int("max_depth", *space["max_depth"]),
            "min_child_weight": trial.suggest_int("min_child_weight", *space["min_child_weight"]),
            "subsample": trial.suggest_float("subsample", *space["subsample"]),
            "colsample_bytree": trial.suggest_float("colsample_bytree", *space["colsample_bytree"]),
            "reg_lambda": trial.suggest_float("reg_lambda", *space["reg_lambda"], log=True),
        }

    X_fit_values = X_fit.reset_index(drop=True)
    y_fit_values = y_fit.reset_index(drop=True)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    splits = list(cv.split(X_fit_values, y_fit_values))

    def objective(trial):
        params = build_params(trial)
        scores = []
        for train_idx, valid_idx in splits:
            pipeline = _xgboost_pipeline(numeric, categorical, params)
            pipeline.fit(X_fit_values.iloc[train_idx], y_fit_values.iloc[train_idx])
            probs = pipeline.predict_proba(X_fit_values.iloc[valid_idx])[:, 1]
            from sklearn.metrics import roc_auc_score

            scores.append(float(roc_auc_score(y_fit_values.iloc[valid_idx], probs)))
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    study.optimize(objective, n_trials=int(trials), n_jobs=1, show_progress_bar=False)
    best_params = best_params = study.best_params

    started = time.time()
    pipeline = _xgboost_pipeline(numeric, categorical, best_params)
    pipeline.fit(X_fit, y_fit)
    fit_seconds = time.time() - started

    val_probabilities = pipeline.predict_proba(X_val)[:, 1]
    threshold, threshold_score = optimize_decision_threshold(y_val, val_probabilities, "f1")
    val_metrics = evaluate_predictions(y_val, val_probabilities, threshold)

    test_probabilities = pipeline.predict_proba(X_test)[:, 1]
    test_metrics = evaluate_predictions(y_test, test_probabilities, threshold)

    result_metadata = {
        "project": "FairLend V2",
        "model": "XGBoost (Age excluded experimental candidate)",
        "strategy": "Original - Unweighted",
        "experimental": True,
        "excluded_feature": EXCLUDED_FEATURE,
        "excluded_reason": "Experimental candidate for Age sensitivity analysis. Original trained models are preserved.",
        "threshold": float(threshold),
        "threshold_selection": "F1 optimization on a validation split inside V2 train.csv",
        "threshold_validation_samples": int(len(y_val)),
        "threshold_best_score": float(threshold_score),
        "features": features,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "target": target,
        "positive_class": 1,
        "random_state": RANDOM_STATE,
        "fit_rows": int(len(y_fit)),
        "validation_rows": int(len(y_val)),
        "test_rows": int(len(y_test)),
        "hpo": {
            "method": "Optuna TPE",
            "trials": int(len(study.trials)),
            "cv_folds": int(cv_folds),
            "objective": "roc_auc",
            "data": "fit split inside V2 train.csv only",
            "best_value": float(study.best_value),
        },
        "hyperparameters": to_jsonable(best_params),
        "fit_seconds": round(float(fit_seconds), 3),
        "validation_metrics": to_jsonable(val_metrics),
        "test_metrics": to_jsonable(test_metrics),
        "created_at": timestamp(),
    }
    xgb_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, xgb_model_path)
    write_json(xgb_meta_path, result_metadata)
    if report_dir is not None:
        write_json(Path(report_dir) / "age_excluded_xgboost.json", result_metadata)
    return result_metadata


def train_age_excluded_ebm(
    train_df,
    test_df,
    ebm_policy=None,
    hpo_trials=2,
    ebm_model_path=EBM_MODEL_PATH,
    ebm_meta_path=EBM_META_PATH,
    report_dir=REPORT_DIR,
):
    policy = copy.deepcopy(ebm_policy or load_ebm_policy())
    feature_config = policy["feature_config"]
    feature_config["raw_input_features"] = [
        f for f in feature_config["raw_input_features"] if f != EXCLUDED_FEATURE
    ]
    feature_config["numeric_features"] = [
        f for f in feature_config["numeric_features"] if f != EXCLUDED_FEATURE
    ]
    feature_config["drop_features"] = [EXCLUDED_FEATURE]
    policy["model_name"] = "FairLend V2 EBM (Age excluded experimental candidate)"
    policy["model_path"] = ebm_model_path.relative_to(ROOT).as_posix()
    policy["metadata_path"] = ebm_meta_path.relative_to(ROOT).as_posix()
    policy["report_dir"] = (
        (Path(report_dir) / "ebm").relative_to(ROOT).as_posix()
        if report_dir is not None
        else "reports/fairness/age_sensitivity/ebm"
    )
    policy["experimental"] = True
    policy["excluded_feature"] = EXCLUDED_FEATURE
    policy["sensitive_attributes_note"] = (
        "Age is excluded from the experimental EBM inputs for Age sensitivity analysis."
    )
    result = train_v2_ebm(
        train_df,
        test_df,
        policy,
        hpo_trials_override=int(hpo_trials),
        compare_xgboost=False,
        persist_study=False,
    )
    return {
        "model_name": result["model_name"],
        "selected_strategy": result["selected_strategy"],
        "threshold": float(result["threshold"]),
        "validation_metrics": result["validation_metrics"],
        "test_metrics": result["test_metrics"],
        "hyperparameters": result["metadata"].get("hyperparameters"),
        "features": result["metadata"].get("features"),
        "artifact": result.get("artifact"),
        "model_path": policy["model_path"],
        "metadata_path": policy["metadata_path"],
    }


def load_age_excluded_models():
    model_xgb, meta_xgb = load_dice_model("xgboost")
    # The dice loader only knows the original artifacts; load experimental ones directly.
    from dice_engine import XGBoostPipelineModel

    if not XGB_MODEL_PATH.exists() or not XGB_META_PATH.exists():
        raise FileNotFoundError("Age-excluded XGBoost artifact is missing. Run src/age_sensitivity.py first.")
    if not EBM_MODEL_PATH.exists() or not EBM_META_PATH.exists():
        raise FileNotFoundError("Age-excluded EBM artifact is missing. Run src/age_sensitivity.py first.")
    xgb_meta = json.loads(XGB_META_PATH.read_text(encoding="utf-8"))
    xgb_model = XGBoostPipelineModel(joblib.load(XGB_MODEL_PATH), xgb_meta)
    ebm_model = joblib.load(EBM_MODEL_PATH)
    ebm_meta = json.loads(EBM_META_PATH.read_text(encoding="utf-8"))
    return {
        "age_excluded_xgboost": (xgb_model, xgb_meta),
        "age_excluded_ebm": (ebm_model, ebm_meta),
    }


def main():
    parser = argparse.ArgumentParser(description="Train Age-excluded experimental candidates")
    parser.add_argument("--trials", type=int, default=6, help="Optuna trials for Age-excluded XGBoost")
    parser.add_argument("--ebm-trials", type=int, default=2, help="Optuna trials per strategy for Age-excluded EBM")
    parser.add_argument("--xgb-only", action="store_true")
    parser.add_argument("--ebm-only", action="store_true")
    args = parser.parse_args()

    train_df = pd.read_csv(ROOT / "data" / "processed" / "train.csv")
    test_df = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    metadata = json.loads((ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"created_at": timestamp(), "excluded_feature": EXCLUDED_FEATURE}
    if not args.ebm_only:
        summary["age_excluded_xgboost"] = train_age_excluded_xgboost(
            train_df, test_df, metadata, trials=args.trials
        )
    if not args.xgb_only:
        summary["age_excluded_ebm"] = train_age_excluded_ebm(
            train_df, test_df, hpo_trials=args.ebm_trials
        )
    write_json(REPORT_DIR / "training_summary.json", summary)
    print(json.dumps(to_jsonable({k: v for k, v in summary.items() if k != "created_at"}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
