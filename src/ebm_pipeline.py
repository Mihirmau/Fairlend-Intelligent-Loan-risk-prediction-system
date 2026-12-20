"""Leakage-safe EBM training pipeline for FairLend V2.

Protocol:
1. Start from the V2 train/test split (data/processed/train.csv, test.csv).
2. Split the V2 train rows into fit, calibration and threshold-validation parts.
3. Run Optuna cross-validation only on the fit part.
4. Fit the final EBM on the fit part, calibrate on the calibration part,
   and choose the decision threshold on the validation part.
5. Evaluate the held-out V2 test split once, next to the V2 XGBoost model.
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split

from ebm_model import (
    EbmChallengerModel,
    EbmFeaturePreprocessor,
    compute_sample_weight,
    evaluate_predictions,
    fit_probability_calibrator,
    generate_explanations,
    optimize_decision_threshold,
    to_jsonable,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY_PATH = ROOT / "configs" / "ebm_policy.json"


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(data), indent=2), encoding="utf-8")


def resolve_path(path_value, base=None):
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (Path(base) if base is not None else ROOT) / path


def policy_path(path=None) -> Path:
    return resolve_path(path) if path is not None else DEFAULT_POLICY_PATH


def validate_policy(policy: dict) -> dict:
    if not isinstance(policy, dict):
        raise ValueError("EBM policy must be a JSON object")
    required = [
        "target",
        "feature_config",
        "split",
        "imbalance",
        "hpo",
        "calibration",
        "threshold",
    ]
    for key in required:
        if key not in policy:
            raise ValueError(f"EBM policy is missing required key: {key}")

    feature_config = policy["feature_config"]
    for key in ["raw_input_features", "numeric_features", "categorical_features"]:
        if key not in feature_config:
            raise ValueError(f"feature_config is missing required key: {key}")

    raw = list(feature_config["raw_input_features"])
    numeric = list(feature_config["numeric_features"])
    categorical = list(feature_config["categorical_features"])
    if not raw:
        raise ValueError("raw_input_features must not be empty")
    if len(set(raw)) != len(raw):
        raise ValueError("raw_input_features must not contain duplicates")
    overlap = set(numeric) & set(categorical)
    if overlap:
        raise ValueError(f"Features cannot be numeric and categorical: {sorted(overlap)}")
    unknown = [name for name in numeric + categorical if name not in raw]
    if unknown:
        raise ValueError(f"Model features are not in raw_input_features: {unknown}")
    if policy["target"] in raw:
        raise ValueError("Target must not be a predictive input feature")

    strategies = [str(item).lower() for item in policy["imbalance"].get("strategies", [])]
    if not strategies:
        raise ValueError("At least one imbalance strategy is required")
    for strategy in strategies:
        if strategy not in {"unweighted", "weighted"}:
            raise ValueError(f"Unsupported imbalance strategy: {strategy}")

    if str(policy["calibration"].get("method", "isotonic")).lower() not in {
        "isotonic",
        "platt",
        "sigmoid",
        "none",
    }:
        raise ValueError("Unsupported calibration method")
    if str(policy["threshold"].get("metric", "f1")).lower() not in {"f1", "f2"}:
        raise ValueError("Threshold metric must be 'f1' or 'f2'")
    return policy


def load_policy(path=None) -> dict:
    resolved = policy_path(path)
    policy = json.loads(resolved.read_text(encoding="utf-8"))
    return validate_policy(policy)


def build_ebm(trial, policy: dict) -> ExplainableBoostingClassifier:
    space = policy["hpo"]["search_space"]
    fixed = policy["hpo"].get("fixed_params", {})
    params = {
        "learning_rate": trial.suggest_float(
            "learning_rate",
            float(space["learning_rate_min"]),
            float(space["learning_rate_max"]),
            log=True,
        ),
        "max_rounds": trial.suggest_int(
            "max_rounds",
            int(space["max_rounds_min"]),
            int(space["max_rounds_max"]),
            step=int(space.get("max_rounds_step", 100)),
        ),
        "max_bins": trial.suggest_categorical(
            "max_bins", [int(v) for v in space["max_bins"]]
        ),
        "interactions": trial.suggest_categorical(
            "interactions", [int(v) for v in space["interactions"]]
        ),
        "min_samples_leaf": trial.suggest_int(
            "min_samples_leaf",
            int(space["min_samples_leaf_min"]),
            int(space["min_samples_leaf_max"]),
            log=True,
        ),
        "reg_lambda": trial.suggest_float(
            "reg_lambda",
            float(space["reg_lambda_min"]),
            float(space["reg_lambda_max"]),
            log=True,
        ),
        "max_interaction_bins": int(fixed.get("max_interaction_bins", 32)),
        "outer_bags": int(fixed.get("outer_bags", 1)),
        "inner_bags": int(fixed.get("inner_bags", 0)),
        "validation_size": float(fixed.get("validation_size", 0.15)),
        "early_stopping_rounds": int(fixed.get("early_stopping_rounds", 50)),
        "max_leaves": int(fixed.get("max_leaves", 2)),
        "random_state": int(policy["hpo"].get("random_state", 42)),
        "n_jobs": int(fixed.get("n_jobs", 4)),
    }
    return ExplainableBoostingClassifier(**params)


def fixed_params(policy: dict) -> dict:
    fixed = policy["hpo"].get("fixed_params", {})
    return {
        "max_interaction_bins": int(fixed.get("max_interaction_bins", 32)),
        "outer_bags": int(fixed.get("outer_bags", 1)),
        "inner_bags": int(fixed.get("inner_bags", 0)),
        "validation_size": float(fixed.get("validation_size", 0.15)),
        "early_stopping_rounds": int(fixed.get("early_stopping_rounds", 50)),
        "max_leaves": int(fixed.get("max_leaves", 2)),
        "random_state": int(policy["hpo"].get("random_state", 42)),
        "n_jobs": int(fixed.get("n_jobs", 4)),
    }


def cross_validate_ebm(X, y, params, strategy, cv_folds, random_state):
    cv = StratifiedKFold(
        n_splits=int(cv_folds),
        shuffle=True,
        random_state=int(random_state),
    )
    fold_rows = []
    for fold_index, (train_index, valid_index) in enumerate(cv.split(X, y), start=1):
        fold_x = X.iloc[train_index]
        fold_y = y.iloc[train_index]
        valid_x = X.iloc[valid_index]
        valid_y = y.iloc[valid_index]
        weights = compute_sample_weight(fold_y, strategy)
        model = ExplainableBoostingClassifier(**params)
        model.fit(fold_x, fold_y, sample_weight=weights)
        probabilities = model.predict_proba(valid_x)[:, 1]
        fold_metrics = evaluate_predictions(valid_y, probabilities, 0.5)
        fold_rows.append(
            {
                "fold": fold_index,
                "roc_auc": fold_metrics["roc_auc"],
                "pr_auc": fold_metrics["pr_auc"],
                "brier_score": fold_metrics["brier_score"],
                "f1_at_0_5": fold_metrics["f1"],
            }
        )
    frame = pd.DataFrame(fold_rows)
    return {
        "cv_folds": int(cv_folds),
        "roc_auc_mean": float(frame["roc_auc"].mean()),
        "roc_auc_std": float(frame["roc_auc"].std(ddof=0)),
        "pr_auc_mean": float(frame["pr_auc"].mean()),
        "pr_auc_std": float(frame["pr_auc"].std(ddof=0)),
        "brier_score_mean": float(frame["brier_score"].mean()),
        "f1_at_0_5_mean": float(frame["f1_at_0_5"].mean()),
        "fold_metrics": fold_rows,
    }


def run_hpo(
    X_fit,
    y_fit,
    strategy,
    policy,
    report_dir=None,
    n_trials=None,
    persist_study=True,
):
    hpo = policy["hpo"]
    objective_name = str(hpo.get("objective", "roc_auc")).lower()
    if objective_name not in {"roc_auc", "pr_auc", "brier_score"}:
        raise ValueError(f"Unsupported HPO objective: {objective_name}")

    if persist_study:
        storage_file = resolve_path(hpo.get("storage_file", "optuna_ebm_v2.db"))
        storage = "sqlite:///" + storage_file.as_posix()
        study_name = (
            f"{hpo.get('study_prefix', 'fairlend_v2_ebm')}_"
            f"{strategy}_{policy.get('policy_version', '2')}"
        )
    else:
        storage = None
        study_name = f"inmemory_v2_ebm_{strategy}"

    def objective(trial):
        model = build_ebm(trial, policy)
        params = dict(model.get_params())
        summary = cross_validate_ebm(
            X_fit,
            y_fit,
            params,
            strategy,
            cv_folds=int(hpo["cv_folds"]),
            random_state=int(hpo.get("random_state", 42)),
        )
        for key, value in summary.items():
            if key == "fold_metrics":
                continue
            trial.set_user_attr(key, value)
        value = float(summary[objective_name + "_mean"])
        return -value if objective_name == "brier_score" else value

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=int(hpo.get("random_state", 42))),
        load_if_exists=True,
    )
    completed = sum(
        trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials
    )
    target_trials = int(n_trials if n_trials is not None else hpo["n_trials_per_strategy"])
    remaining = max(0, target_trials - completed)
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, n_jobs=1, show_progress_bar=False)

    report_path = Path(report_dir) if report_dir is not None else None
    if report_path is not None:
        report_path.mkdir(parents=True, exist_ok=True)
        study.trials_dataframe().to_csv(
            report_path / f"optuna_ebm_{strategy}_trials.csv",
            index=False,
        )

    best = study.best_trial
    return {
        "strategy": strategy,
        "study_name": study_name,
        "storage": None if storage is None else Path(hpo.get("storage_file")).name,
        "objective": objective_name,
        "best_trial": int(best.number),
        "best_value": float(best.value),
        "best_params": to_jsonable(best.params),
        "best_user_attrs": to_jsonable(best.user_attrs),
        "completed_trials": int(len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])),
        "trials_csv": (
            f"{Path(policy.get('report_dir', 'reports/ebm_v2')).as_posix()}/"
            f"optuna_ebm_{strategy}_trials.csv"
            if report_path is not None
            else None
        ),
        "all_trials": to_jsonable(
            [
                {
                    "number": int(trial.number),
                    "value": float(trial.value) if trial.value is not None else None,
                    "params": trial.params,
                    "state": str(trial.state),
                }
                for trial in study.trials
            ]
        ),
    }


def build_candidate(
    strategy,
    hpo_result,
    policy,
    X_fit,
    y_fit,
    X_cal,
    y_cal,
    X_thr,
    y_thr,
    preprocessor,
):
    params = dict(hpo_result["best_params"])
    params.update(fixed_params(policy))

    started = time.time()
    weights = compute_sample_weight(y_fit, strategy)
    ebm = ExplainableBoostingClassifier(**params)
    ebm.fit(X_fit, y_fit, sample_weight=weights)
    fit_seconds = time.time() - started

    raw_cal = ebm.predict_proba(X_cal)[:, 1]
    raw_thr = ebm.predict_proba(X_thr)[:, 1]

    calibration_method = str(policy["calibration"].get("method", "isotonic"))
    calibrator = fit_probability_calibrator(
        y_cal,
        raw_cal,
        method=calibration_method,
        random_state=int(policy["hpo"].get("random_state", 42)),
    )
    calibrated_thr = (
        np.clip(np.asarray(calibrator.predict(raw_thr), dtype=float), 0.0, 1.0)
        if calibrator is not None
        else np.clip(raw_thr, 0.0, 1.0)
    )
    threshold, best_threshold_score = optimize_decision_threshold(
        y_thr,
        calibrated_thr,
        metric=policy["threshold"].get("metric", "f1"),
    )

    challenger = EbmChallengerModel(
        ebm=ebm,
        preprocessor=preprocessor,
        calibrator=calibrator,
        threshold=threshold,
        model_name=policy.get("model_name", "FairLend V2 EBM"),
        imbalance_strategy=strategy,
        calibration_method=calibration_method,
        random_state=int(policy["hpo"].get("random_state", 42)),
    )

    validation_probabilities = challenger.predict_proba(X_thr)[:, 1]
    validation_metrics = evaluate_predictions(y_thr, validation_probabilities, threshold)
    raw_validation_metrics = evaluate_predictions(y_thr, raw_thr, threshold)

    return {
        "strategy": strategy,
        "params": to_jsonable(params),
        "hpo": {
            "study_name": hpo_result["study_name"],
            "best_trial": hpo_result["best_trial"],
            "best_value": hpo_result["best_value"],
            "completed_trials": hpo_result["completed_trials"],
            "trials_csv": hpo_result["trials_csv"],
        },
        "cv_metrics": to_jsonable(hpo_result["best_user_attrs"]),
        "fit_seconds": float(fit_seconds),
        "threshold": float(threshold),
        "threshold_metric": str(policy["threshold"].get("metric", "f1")),
        "threshold_best_score": float(best_threshold_score),
        "calibration_method": calibration_method,
        "calibration_samples": int(len(y_cal)),
        "threshold_selection_samples": int(len(y_thr)),
        "validation_metrics": to_jsonable(validation_metrics),
        "uncalibrated_validation_metrics": (
            to_jsonable(raw_validation_metrics) if calibrator is not None else None
        ),
        "calibration_brier_raw": float(raw_validation_metrics["brier_score"]),
        "calibration_brier_calibrated": float(validation_metrics["brier_score"]),
        "model": challenger,
    }


def _metric_row(model_name, metrics):
    return {
        "model": model_name,
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "roc_auc": metrics["roc_auc"],
        "pr_auc": metrics["pr_auc"],
        "brier_score": metrics["brier_score"],
        "log_loss": metrics["log_loss"],
        "threshold": metrics["threshold"],
    }


def train_v2_ebm(
    train_df,
    test_df,
    policy,
    report_dir=None,
    model_dir=None,
    hpo_trials_override=None,
    compare_xgboost=True,
    write_artifacts=True,
    persist_study=True,
    sample_applicant=None,
):
    """Train, calibrate, evaluate and explain one V2 EBM model."""

    validate_policy(policy)
    target = policy["target"]
    feature_config = policy["feature_config"]
    raw_features = list(feature_config["raw_input_features"])
    sensitive = list(policy.get("sensitive_attributes", []))

    for label, frame in [("train", train_df), ("test", test_df)]:
        missing = [name for name in raw_features if name not in frame.columns]
        if missing:
            raise ValueError(f"{label} data is missing V2 features: {missing}")
        if target not in frame.columns:
            raise ValueError(f"{label} data is missing target column: {target}")

    preprocessor = EbmFeaturePreprocessor(
        raw_input_features=raw_features,
        numeric_features=feature_config["numeric_features"],
        categorical_features=feature_config["categorical_features"],
        engineering=feature_config.get("engineering", "none"),
        drop_features=feature_config.get("drop_features", []),
    )

    X = train_df[raw_features].copy()
    y = train_df[target].astype(int)
    X_test_raw = test_df[raw_features].copy()
    y_test = test_df[target].astype(int)

    split = policy["split"]
    random_state = int(split.get("random_state", 42))
    X_fit_raw, X_dev_raw, y_fit, y_dev = train_test_split(
        X,
        y,
        test_size=float(split.get("development_fraction", 0.30)),
        stratify=y,
        random_state=random_state,
    )
    X_cal_raw, X_thr_raw, y_cal, y_thr = train_test_split(
        X_dev_raw,
        y_dev,
        test_size=float(split.get("calibration_fraction_of_development", 0.5)),
        stratify=y_dev,
        random_state=random_state,
    )

    X_fit = preprocessor.transform(X_fit_raw)
    X_cal = preprocessor.transform(X_cal_raw)
    X_thr = preprocessor.transform(X_thr_raw)
    X_test = preprocessor.transform(X_test_raw)
    feature_names = list(X_fit.columns)
    for frame in [X_cal, X_thr, X_test]:
        if list(frame.columns) != feature_names:
            raise RuntimeError("Preprocessor produced inconsistent feature columns")

    report_path = Path(report_dir) if report_dir is not None else ROOT / policy.get(
        "report_dir", "reports/ebm_v2"
    )
    model_dir_path = (
        Path(model_dir)
        if model_dir is not None
        else resolve_path(policy.get("model_path", "models/ebm_v2.joblib")).parent
    )
    model_path = model_dir_path / Path(
        policy.get("model_path", "models/ebm_v2.joblib")
    ).name
    meta_path = model_dir_path / Path(
        policy.get("metadata_path", "models/ebm_v2_metadata.json")
    ).name

    strategies = [str(item).lower() for item in policy["imbalance"]["strategies"]]
    hpo_results = {}
    for strategy in strategies:
        hpo_results[strategy] = run_hpo(
            X_fit,
            y_fit,
            strategy,
            policy,
            report_dir=report_path,
            n_trials=hpo_trials_override,
            persist_study=persist_study,
        )

    candidates = {}
    for strategy in strategies:
        candidates[strategy] = build_candidate(
            strategy,
            hpo_results[strategy],
            policy,
            X_fit,
            y_fit,
            X_cal,
            y_cal,
            X_thr,
            y_thr,
            preprocessor,
        )

    selected_strategy = max(
        strategies,
        key=lambda name: (
            candidates[name]["validation_metrics"]["roc_auc"],
            -candidates[name]["validation_metrics"]["brier_score"],
            candidates[name]["validation_metrics"]["f1"],
        ),
    )
    challenger = candidates[selected_strategy]["model"]
    selected_candidate = candidates[selected_strategy]

    # Held-out V2 test split is evaluated once, after all choices are fixed.
    test_probabilities = challenger.predict_proba(X_test_raw)[:, 1]
    test_metrics = evaluate_predictions(
        y_test, test_probabilities, challenger.threshold
    )

    comparison_rows = []
    comparison_payload = {
        "evaluation_dataset": "V2 processed test.csv (held out)",
        "test_rows": int(len(test_df)),
        "same_rows_for_all_models": True,
        "models": {},
    }
    comparison_rows.append(_metric_row("ebm_v2_selected", test_metrics))

    xgb_skipped_reason = None
    if compare_xgboost:
        xgb_model_path = resolve_path(
            policy.get("xgboost_model_path", "models/fairlend_xgboost.joblib")
        )
        xgb_meta_path = resolve_path(
            policy.get("xgboost_metadata_path", "models/model_metadata.json")
        )
        if xgb_model_path.exists() and xgb_meta_path.exists():
            xgb_metadata = json.loads(xgb_meta_path.read_text(encoding="utf-8"))
            xgb_features = list(xgb_metadata["features"])
            missing_xgb = [name for name in xgb_features if name not in test_df.columns]
            if missing_xgb:
                xgb_skipped_reason = f"Test data missing XGBoost features: {missing_xgb}"
            else:
                xgb_pipeline = joblib.load(xgb_model_path)
                xgb_threshold = float(xgb_metadata["threshold"])
                xgb_probabilities = xgb_pipeline.predict_proba(
                    test_df[xgb_features]
                )[:, 1]
                xgb_metrics = evaluate_predictions(
                    y_test, xgb_probabilities, xgb_threshold
                )
                comparison_rows.append(_metric_row("v2_xgboost", xgb_metrics))
                comparison_payload["models"]["v2_xgboost"] = xgb_metrics
        else:
            xgb_skipped_reason = (
                "V2 XGBoost model or metadata is unavailable: "
                f"{xgb_model_path.name}, {xgb_meta_path.name}"
            )

    if xgb_skipped_reason is not None:
        comparison_payload["xgboost_comparison_skipped_reason"] = xgb_skipped_reason
    comparison_payload["models"]["ebm_v2_selected"] = test_metrics
    comparison_payload["selected_strategy"] = selected_strategy
    comparison_payload["metric_differences_ebm_minus_xgboost"] = None
    if "v2_xgboost" in comparison_payload["models"]:
        xgb_metrics = comparison_payload["models"]["v2_xgboost"]
        comparison_payload["metric_differences_ebm_minus_xgboost"] = {
            key: float(test_metrics[key] - xgb_metrics[key])
            for key in [
                "accuracy",
                "balanced_accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "pr_auc",
                "brier_score",
                "log_loss",
            ]
        }

    if sample_applicant is None:
        sample_applicant = test_df[raw_features].iloc[0].to_dict()
    explanations = generate_explanations(
        challenger, X_fit, policy, sample_applicant
    )

    candidate_validation = {
        strategy: {
            key: value
            for key, value in candidate.items()
            if key not in {"model"}
        }
        for strategy, candidate in candidates.items()
    }
    candidate_validation["selected_strategy"] = selected_strategy
    candidate_validation["selection_rule"] = (
        "highest validation ROC-AUC, then lower Brier score, then higher F1"
    )

    metadata = {
        "project": "FairLend V2",
        "model_name": policy.get("model_name", "FairLend V2 EBM"),
        "model_type": "ExplainableBoostingClassifier",
        "policy_version": policy.get("policy_version"),
        "created_at": timestamp(),
        "target": target,
        "identifier": policy.get("identifier", "LoanID"),
        "features": raw_features,
        "numeric_features": list(feature_config["numeric_features"]),
        "categorical_features": list(feature_config["categorical_features"]),
        "sensitive_attributes": sensitive,
        "sensitive_attributes_note": policy.get("sensitive_attributes_note"),
        "decision_threshold": float(challenger.threshold),
        "threshold_selection": {
            "metric": policy["threshold"].get("metric", "f1"),
            "data": "threshold validation split inside V2 train.csv",
            "samples": int(len(y_thr)),
            "best_score": selected_candidate["threshold_best_score"],
        },
        "calibration": {
            "method": challenger.calibration_method,
            "data": "calibration split inside V2 train.csv",
            "samples": int(len(y_cal)),
            "brier_before": selected_candidate["calibration_brier_raw"],
            "brier_after": selected_candidate["calibration_brier_calibrated"],
        },
        "imbalance_strategy": selected_strategy,
        "hyperparameters": selected_candidate["params"],
        "hpo": {
            strategy: {
                key: value
                for key, value in result.items()
                if key not in {"all_trials"}
            }
            for strategy, result in hpo_results.items()
        },
        "dataset": {
            "train_rows": int(len(train_df)),
            "test_rows": int(test_df_len := len(test_df)),
            "fit_rows": int(len(X_fit)),
            "calibration_rows": int(len(X_cal)),
            "threshold_validation_rows": int(len(X_thr)),
            "source_train": policy.get("train_data_path"),
            "source_test": policy.get("test_data_path"),
            "leakage_controls": [
                "preprocessing uses no fitted statistics",
                "HPO uses CV on the fit split only",
                "calibration uses the calibration split only",
                "threshold selection uses the validation split only",
                "test split is scored once after selection",
            ],
        },
        "validation_metrics": selected_candidate["validation_metrics"],
        "test_metrics": test_metrics,
    }

    model_sha256 = None
    if write_artifacts:
        report_path.mkdir(parents=True, exist_ok=True)
        model_dir_path.mkdir(parents=True, exist_ok=True)
        joblib.dump(challenger, model_path)
        model_sha256 = file_sha256(model_path)
        metadata["artifact"] = {
            "model_path": policy.get("model_path", "models/ebm_v2.joblib"),
            "metadata_path": policy.get("metadata_path", "models/ebm_v2_metadata.json"),
            "model_sha256": model_sha256,
        }
        write_json(meta_path, metadata)

        write_json(report_path / "ebm_v2_metrics.json", metadata["test_metrics"])
        write_json(report_path / "validation_metrics.json", selected_candidate["validation_metrics"])
        write_json(report_path / "candidate_validation.json", candidate_validation)
        write_json(report_path / "best_hyperparameters.json", selected_candidate["params"])
        write_json(report_path / "calibration_comparison.json", metadata["calibration"])
        write_json(report_path / "model_comparison.json", comparison_payload)
        pd.DataFrame(comparison_rows).to_csv(
            report_path / "model_comparison.csv", index=False
        )
        write_json(report_path / "global_explanation.json", explanations["global"])
        write_json(report_path / "feature_effect_curves.json", explanations["curves"])
        write_json(report_path / "interactions.json", explanations["interactions"])
        write_json(report_path / "sample_local_explanation.json", explanations["local_example"])
        write_json(
            report_path / "training_summary.json",
            {
                "created_at": metadata["created_at"],
                "dataset": metadata["dataset"],
                "selected_strategy": selected_strategy,
                "threshold": metadata["decision_threshold"],
                "calibration": metadata["calibration"],
                "validation_metrics": metadata["validation_metrics"],
                "test_metrics": metadata["test_metrics"],
                "xgboost_comparison_skipped_reason": xgb_skipped_reason,
                "artifact": metadata.get("artifact"),
            },
        )
        write_json(
            report_path / "status.json",
            {
                "status": "trained_and_evaluated",
                "created_at": metadata["created_at"],
                "model_name": metadata["model_name"],
                "selected_strategy": selected_strategy,
                "model_path": policy.get("model_path", "models/ebm_v2.joblib"),
                "model_sha256": model_sha256,
            },
        )

    result = {
        "model_name": metadata["model_name"],
        "selected_strategy": selected_strategy,
        "threshold": float(challenger.threshold),
        "validation_metrics": selected_candidate["validation_metrics"],
        "test_metrics": test_metrics,
        "model_comparison": comparison_payload,
        "metadata": metadata,
        "explanations": explanations,
        "candidate_validation": candidate_validation,
        "comparison_rows": comparison_rows,
        "xgboost_comparison_skipped_reason": xgb_skipped_reason,
        "artifact": metadata.get("artifact"),
    }
    if write_artifacts:
        result["paths"] = {
            "model_path": str(model_path),
            "metadata_path": str(meta_path),
            "report_dir": str(report_path),
        }
    result["model"] = challenger
    return result
