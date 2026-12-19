"""Bias mitigation and performance optimization candidates for FairLend V2.

Implements group-label reweighing, Fairlearn ExponentiatedGradient with
EqualizedOdds constraints, fairness-constrained hyperparameter optimization,
validation-based calibration and threshold optimization, and Pareto helpers.
All candidate fitting, calibration and threshold selection use V2 training data
only. The existing test split is for exploratory comparison only.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from fairlearn.reductions import EqualizedOdds, ExponentiatedGradient
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from ebm_model import (
    EbmFeaturePreprocessor,
    evaluate_predictions,
    fit_probability_calibrator,
    optimize_decision_threshold,
)
from fairness_engine import assign_groups, compute_fairness_metrics

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = ROOT / "configs" / "mitigation_policy.json"
MODEL_DIR = ROOT / "models" / "mitigated"


def load_mitigation_config(path=None) -> dict:
    resolved = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    return json.loads(resolved.read_text(encoding="utf-8"))


def group_values_for(frame: pd.DataFrame, attribute: str, fairness_policy: dict) -> pd.Series:
    """Return group labels for 'Age', 'Income' or joint Age x Income."""
    parts = []
    if attribute in ("Age", "joint"):
        spec = fairness_policy["sensitive_attributes"]["Age"]
        parts.append(assign_groups(frame[spec.get("source", "Age")], spec["groups"]))
    if attribute in ("Income", "joint"):
        spec = fairness_policy["sensitive_attributes"]["Income"]
        parts.append(assign_groups(frame[spec.get("source", "Income")], spec["groups"]))
    if len(parts) == 1:
        return parts[0].reset_index(drop=True)
    return (parts[0].astype(str) + "|" + parts[1].astype(str)).reset_index(drop=True)


def compute_group_reweighing_weights(y_true, group_values) -> np.ndarray:
    """Kamiran-Calders group-label reweighing weights, normalized to mean 1.0."""
    y = np.asarray(y_true, dtype=int).ravel()
    groups = pd.Series(group_values).astype(str).reset_index(drop=True).to_numpy()
    if len(groups) != len(y):
        raise ValueError("group_values and y_true must have the same length")
    weights = np.ones(len(y), dtype=float)
    for group in np.unique(groups):
        in_group = groups == group
        p_group = float(in_group.mean())
        for label in (0, 1):
            mask = in_group & (y == label)
            if not mask.any():
                continue
            p_label = float((y == label).mean())
            p_joint = float(mask.mean())
            weights[mask] = (p_group * p_label) / p_joint
    mean_weight = float(weights.mean())
    if mean_weight <= 0:
        raise ValueError("Reweighing produced non-positive mean weight")
    return weights / mean_weight


def stratified_subsample(frame: pd.DataFrame, target_column: str, n_rows: int, random_state: int):
    if n_rows is None or n_rows <= 0 or len(frame) <= n_rows:
        return frame.reset_index(drop=True)
    _, sampled = train_test_split(
        frame,
        test_size=int(n_rows),
        stratify=frame[target_column],
        random_state=int(random_state),
    )
    return sampled.reset_index(drop=True)


def split_training_frame(train_df: pd.DataFrame, target_column: str, config: dict):
    split_cfg = config["split"]
    rs = int(config.get("random_state", 42))
    fit_fraction = float(split_cfg["fit_fraction"])
    cal_fraction = float(split_cfg["calibration_fraction"])
    fit_df, rest = train_test_split(
        train_df,
        test_size=1.0 - fit_fraction,
        stratify=train_df[target_column],
        random_state=rs,
    )
    thr_fraction = float(split_cfg.get("threshold_fraction", 0.20))
    cal_share = cal_fraction / (cal_fraction + thr_fraction)
    cal_df, thr_df = train_test_split(
        rest,
        train_size=cal_share,
        stratify=rest[target_column],
        random_state=rs,
    )
    return (
        fit_df.reset_index(drop=True),
        cal_df.reset_index(drop=True),
        thr_df.reset_index(drop=True),
    )


def _as_frame(X, columns) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        frame = X.loc[:, list(columns)].copy()
    else:
        frame = pd.DataFrame(np.asarray(X), columns=list(columns))
    categorical = {
        "Education", "EmploymentType", "MaritalStatus", "HasMortgage",
        "HasDependents", "LoanPurpose", "HasCoSigner",
    }
    for column in columns:
        if column in categorical:
            frame[column] = frame[column].astype(str)
    return frame


class MitigationEstimator(BaseEstimator, ClassifierMixin):
    """Clonable XGBoost or EBM estimator that supports sample weights."""

    def __init__(
        self,
        model_kind="xgboost",
        input_features=None,
        numeric_features=None,
        categorical_features=None,
        params=None,
        random_state=42,
        predict_threshold=0.5,
    ):
        self.model_kind = model_kind
        self.input_features = input_features
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.params = params
        self.random_state = random_state
        self.predict_threshold = predict_threshold

    def _build(self):
        params = dict(self.params or {})
        if self.model_kind == "xgboost":
            preprocessor = ColumnTransformer(
                [
                    ("num", "passthrough", list(self.numeric_features)),
                    (
                        "cat",
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        list(self.categorical_features),
                    ),
                ]
            )
            fixed = {
                "objective": "binary:logistic",
                "eval_metric": "logloss",
                "scale_pos_weight": 1.0,
                "tree_method": "hist",
                "n_jobs": 4,
                "random_state": int(self.random_state),
            }
            fixed.update(params)
            classifier = XGBClassifier(**fixed)
            return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])
        if self.model_kind == "ebm":
            preprocessor = EbmFeaturePreprocessor(
                raw_input_features=list(self.input_features),
                numeric_features=list(self.numeric_features),
                categorical_features=list(self.categorical_features),
            )
            fixed = {"random_state": int(self.random_state), "n_jobs": 4}
            fixed.update(params)
            return (preprocessor, ExplainableBoostingClassifier(**fixed))
        raise ValueError(f"Unsupported model_kind: {self.model_kind}")

    def fit(self, X, y, sample_weight=None):
        frame = _as_frame(X, self.input_features)
        actual = np.asarray(y, dtype=int).ravel()
        self.classes_ = np.array([0, 1])
        if self.model_kind == "xgboost":
            self._pipeline = self._build()
            fit_params = {}
            if sample_weight is not None:
                fit_params["classifier__sample_weight"] = np.asarray(sample_weight, dtype=float)
            self._pipeline.fit(frame, actual, **fit_params)
        else:
            self._preprocessor, self._ebm = self._build()
            prepared = self._preprocessor.transform(frame)
            if len(actual) != len(prepared):
                raise ValueError("EBM fit length mismatch")
            if sample_weight is not None:
                self._ebm.fit(prepared, actual, sample_weight=np.asarray(sample_weight, dtype=float))
            else:
                self._ebm.fit(prepared, actual)
        return self

    def predict_proba(self, X):
        frame = _as_frame(X, self.input_features)
        if self.model_kind == "xgboost":
            return np.asarray(self._pipeline.predict_proba(frame), dtype=float)
        prepared = self._preprocessor.transform(frame)
        return np.asarray(self._ebm.predict_proba(prepared), dtype=float)

    def predict(self, X):
        probabilities = self.predict_proba(X)[:, 1]
        return (probabilities >= float(self.predict_threshold)).astype(int)


class EgProbabilisticModel:
    """Expose expected probabilities from a Fairlearn randomized classifier."""

    def __init__(self, eg_model, input_features):
        self.eg_model = eg_model
        self.input_features = list(input_features)

    def predict_proba(self, X):
        frame = _as_frame(X, self.input_features)
        pmf = np.asarray(self.eg_model._pmf_predict(frame), dtype=float)
        if pmf.ndim != 2 or pmf.shape[1] != 2:
            raise ValueError("ExponentiatedGradient returned an unexpected probability shape")
        return pmf


class MitigatedModel:
    """Serializable model adapter with calibration and decision threshold."""

    def __init__(
        self,
        estimator,
        calibrator,
        calibration_method,
        threshold,
        input_features,
        numeric_features,
        categorical_features,
        metadata,
    ):
        self.estimator = estimator
        self.calibrator = calibrator
        self.calibration_method = calibration_method
        self.threshold = float(threshold)
        self.input_features = list(input_features)
        self.numeric_features = list(numeric_features)
        self.categorical_features = list(categorical_features)
        self.metadata = dict(metadata)
        self.model_name = str(metadata.get("model_name", "FairLend V2 mitigated candidate"))

    def _raw_probabilities(self, X):
        frame = _as_frame(X, self.input_features)
        return np.asarray(self.estimator.predict_proba(frame), dtype=float)[:, 1]

    def _calibrated(self, raw):
        if self.calibrator is None:
            return np.clip(np.asarray(raw, dtype=float), 0.0, 1.0)
        return np.clip(np.asarray(self.calibrator.predict(raw), dtype=float), 0.0, 1.0)

    def predict_proba(self, X):
        calibrated = self._calibrated(self._raw_probabilities(X))
        return np.column_stack([1.0 - calibrated, calibrated])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)


def _apply_calibrator(calibrator, probabilities):
    if calibrator is None:
        return np.clip(np.asarray(probabilities, dtype=float), 0.0, 1.0)
    return np.clip(np.asarray(calibrator.predict(probabilities), dtype=float), 0.0, 1.0)


def select_calibrator(y_cal, raw_cal, y_thr, raw_thr, random_state=42):
    """Fit calibrators on calibration split; choose by threshold-split Brier score."""
    brier_scores = {}
    fitted = {}
    for method in ("isotonic", "platt", "none"):
        calibrator = fit_probability_calibrator(
            y_cal, raw_cal, method=method, random_state=random_state
        )
        calibrated_thr = _apply_calibrator(calibrator, raw_thr)
        brier_scores[method] = float(brier_score_loss(y_thr, calibrated_thr))
        fitted[method] = calibrator
    best_method = min(brier_scores, key=brier_scores.get)
    return fitted[best_method], best_method, brier_scores


def _default_params(model_kind: str, metadata: dict) -> dict:
    if model_kind == "xgboost":
        return dict(metadata.get("hyperparameters") or {})
    return {
        "learning_rate": 0.06,
        "max_rounds": 600,
        "max_bins": 64,
        "interactions": 2,
        "min_samples_leaf": 20,
        "reg_lambda": 0.5,
        "max_interaction_bins": 32,
        "outer_bags": 1,
        "inner_bags": 0,
        "validation_size": 0.15,
        "early_stopping_rounds": 40,
        "max_leaves": 2,
        "n_jobs": 4,
    }


def _xgboost_hpo_params(trial, space):
    return {
        "n_estimators": trial.suggest_int(
            "n_estimators", int(space["n_estimators_min"]), int(space["n_estimators_max"]),
            step=int(space.get("n_estimators_step", 50)),
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate", float(space["learning_rate_min"]), float(space["learning_rate_max"]), log=True
        ),
        "max_depth": trial.suggest_int("max_depth", int(space["max_depth_min"]), int(space["max_depth_max"])),
        "min_child_weight": trial.suggest_int(
            "min_child_weight", int(space["min_child_weight_min"]), int(space["min_child_weight_max"])
        ),
        "subsample": trial.suggest_float("subsample", float(space["subsample_min"]), float(space["subsample_max"])),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", float(space["colsample_bytree_min"]), float(space["colsample_bytree_max"])
        ),
        "reg_lambda": trial.suggest_float(
            "reg_lambda", float(space["reg_lambda_min"]), float(space["reg_lambda_max"]), log=True
        ),
    }


def _ebm_hpo_params(trial, space):
    return {
        "learning_rate": trial.suggest_float(
            "learning_rate", float(space["learning_rate_min"]), float(space["learning_rate_max"]), log=True
        ),
        "max_rounds": trial.suggest_int(
            "max_rounds", int(space["max_rounds_min"]), int(space["max_rounds_max"]),
            step=int(space.get("max_rounds_step", 100)),
        ),
        "max_bins": trial.suggest_categorical("max_bins", [int(v) for v in space["max_bins"]]),
        "interactions": trial.suggest_categorical("interactions", [int(v) for v in space["interactions"]]),
        "min_samples_leaf": trial.suggest_int(
            "min_samples_leaf", int(space["min_samples_leaf_min"]), int(space["min_samples_leaf_max"]), log=True
        ),
        "reg_lambda": trial.suggest_float(
            "reg_lambda", float(space["reg_lambda_min"]), float(space["reg_lambda_max"]), log=True
        ),
        "max_interaction_bins": 32,
        "outer_bags": 1,
        "inner_bags": 0,
        "validation_size": 0.15,
        "early_stopping_rounds": 40,
        "max_leaves": 2,
        "n_jobs": 4,
    }


def run_constrained_hpo(model_kind, fit_df, metadata, config, fairness_policy, attribute="joint"):
    """Fairness-constrained Optuna HPO on training folds only."""
    hpo_cfg = config["constrained_hpo"]
    target = metadata.get("target", "Default")
    features = list(metadata["features"])
    numeric = list(metadata["numeric_features"])
    categorical = list(metadata["categorical_features"])
    rs = int(config.get("random_state", 42))
    sample = stratified_subsample(fit_df, target, int(hpo_cfg.get("subsample_rows", 50000)), rs)
    y = sample[target].astype(int).to_numpy()
    groups = group_values_for(sample, attribute, fairness_policy).to_numpy()
    thresholds = fairness_policy["thresholds"]
    eo_limit = float(thresholds["equalized_odds_difference_max"])
    dp_limit = float(thresholds["demographic_parity_difference_max"])
    eo_weight = float(hpo_cfg.get("equalized_odds_weight", 1.5))
    dp_weight = float(hpo_cfg.get("demographic_parity_weight", 0.5))
    primary = str(hpo_cfg.get("primary_metric", "roc_auc"))
    space = hpo_cfg[f"{model_kind}_space"]
    folds = list(
        StratifiedKFold(
            n_splits=int(hpo_cfg.get("cv_folds", 2)), shuffle=True, random_state=rs
        ).split(sample, y)
    )
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=rs)
    )

    def objective(trial):
        params = (
            _xgboost_hpo_params(trial, space)
            if model_kind == "xgboost"
            else _ebm_hpo_params(trial, space)
        )
        fold_metrics = []
        for train_idx, valid_idx in folds:
            train_part = sample.iloc[train_idx].reset_index(drop=True)
            valid_part = sample.iloc[valid_idx].reset_index(drop=True)
            train_y = train_part[target].astype(int)
            valid_y = valid_part[target].astype(int)
            train_groups = group_values_for(train_part, attribute, fairness_policy)
            weights = compute_group_reweighing_weights(train_y, train_groups)
            estimator = MitigationEstimator(
                model_kind=model_kind,
                input_features=features,
                numeric_features=numeric,
                categorical_features=categorical,
                params=params,
                random_state=rs,
            )
            estimator.fit(train_part[features], train_y, sample_weight=weights)
            probabilities = estimator.predict_proba(valid_part[features])[:, 1]
            threshold, _ = optimize_decision_threshold(valid_y, probabilities, "f1")
            metrics = evaluate_predictions(valid_y, probabilities, threshold)
            valid_groups = pd.Series(groups[valid_idx])
            local_policy = dict(fairness_policy)
            local_policy["min_group_size"] = 30
            fairness = compute_fairness_metrics(
                valid_y.to_numpy(), probabilities, valid_groups, attribute, local_policy
            )["metrics"]
            eo_penalty = eo_weight * max(
                0.0, float(fairness.get("equalized_odds_difference") or 0.0) - eo_limit
            )
            dp_penalty = dp_weight * max(
                0.0, float(fairness.get("demographic_parity_difference") or 0.0) - dp_limit
            )
            fold_metrics.append(
                {
                    "roc_auc": metrics["roc_auc"],
                    "f1": metrics["f1"],
                    "equalized_odds_difference": fairness.get("equalized_odds_difference"),
                    "demographic_parity_difference": fairness.get("demographic_parity_difference"),
                    "objective": float(metrics[primary] - eo_penalty - dp_penalty),
                }
            )
        score = float(np.mean([item["objective"] for item in fold_metrics]))
        trial.set_user_attr("mean_roc_auc", float(np.mean([m["roc_auc"] for m in fold_metrics])))
        trial.set_user_attr(
            "mean_equalized_odds_difference",
            float(np.mean([m["equalized_odds_difference"] or 0.0 for m in fold_metrics])),
        )
        trial.set_user_attr(
            "mean_demographic_parity_difference",
            float(np.mean([m["demographic_parity_difference"] or 0.0 for m in fold_metrics])),
        )
        return score

    study.optimize(
        objective, n_trials=int(hpo_cfg["trials"][model_kind]), n_jobs=1, show_progress_bar=False
    )
    best = study.best_trial
    trials = [
        {
            "number": int(t.number),
            "value": float(t.value) if t.value is not None else None,
            "params": dict(t.params),
            "user_attrs": {k: float(v) for k, v in t.user_attrs.items()},
            "state": str(t.state),
        }
        for t in study.trials
    ]
    return dict(best.params), {
        "method": "Optuna TPE constrained objective",
        "objective": (
            f"{primary} - {eo_weight}*max(0, equalized_odds_difference - {eo_limit}) "
            f"- {dp_weight}*max(0, demographic_parity_difference - {dp_limit})"
        ),
        "constraint_attribute": attribute,
        "trials": trials,
        "best_trial_value": float(best.value),
        "best_trial_user_attrs": {k: float(v) for k, v in best.user_attrs.items()},
        "subsample_rows": int(len(sample)),
        "cv_folds": int(hpo_cfg.get("cv_folds", 2)),
        "data": "fit split inside V2 train.csv only",
    }


def train_mitigated_candidate(
    model_kind: str,
    strategy_type: str,
    attribute: str,
    fit_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    thr_df: pd.DataFrame,
    metadata: dict,
    config: dict,
    fairness_policy: dict,
):
    """Train one mitigated candidate; optimize calibration and threshold on training data."""
    target = metadata.get("target", "Default")
    features = list(metadata["features"])
    numeric = list(metadata["numeric_features"])
    categorical = list(metadata["categorical_features"])
    rs = int(config.get("random_state", 42))
    y_fit = fit_df[target].astype(int)
    y_cal = cal_df[target].astype(int)
    y_thr = thr_df[target].astype(int)
    hpo_meta = None
    training_rows = int(len(fit_df))

    if strategy_type == "reweight":
        groups = group_values_for(fit_df, attribute, fairness_policy)
        weights = compute_group_reweighing_weights(y_fit, groups)
        params = _default_params(model_kind, metadata)
        estimator = MitigationEstimator(
            model_kind=model_kind,
            input_features=features,
            numeric_features=numeric,
            categorical_features=categorical,
            params=params,
            random_state=rs,
        )
        estimator.fit(fit_df[features], y_fit, sample_weight=weights)
        training_note = "group-label reweighing on fit split"
    elif strategy_type == "equalized_odds":
        eg_cfg = config["exponentiated_gradient"]
        sample = stratified_subsample(
            fit_df, target, int(eg_cfg.get("subsample_rows", 50000)), rs
        )
        y_sub = sample[target].astype(int)
        groups_sub = group_values_for(sample, attribute, fairness_policy)
        params = dict(eg_cfg["base_params"][model_kind])
        base_threshold = float(
            metadata.get("threshold")
            or metadata.get("decision_threshold")
            or 0.2
        )
        base = MitigationEstimator(
            model_kind=model_kind,
            input_features=features,
            numeric_features=numeric,
            categorical_features=categorical,
            params=params,
            random_state=rs,
            predict_threshold=base_threshold,
        )
        eg = ExponentiatedGradient(
            estimator=base,
            constraints=EqualizedOdds(),
            eps=float(eg_cfg.get("eps", 0.01)),
            max_iter=int(eg_cfg.get("max_iter", 10)),
        )
        eg.fit(sample[features], y_sub, sensitive_features=groups_sub.to_numpy())
        estimator = EgProbabilisticModel(eg, features)
        training_rows = int(len(sample))
        training_note = (
            f"Fairlearn ExponentiatedGradient with EqualizedOdds constraint on {attribute}; "
            f"{training_rows} stratified training rows; base predict threshold {base_threshold}"
        )
    elif strategy_type == "constrained_hpo":
        params, hpo_meta = run_constrained_hpo(
            model_kind, fit_df, metadata, config, fairness_policy, attribute=attribute
        )
        groups = group_values_for(fit_df, attribute, fairness_policy)
        weights = compute_group_reweighing_weights(y_fit, groups)
        estimator = MitigationEstimator(
            model_kind=model_kind,
            input_features=features,
            numeric_features=numeric,
            categorical_features=categorical,
            params=params,
            random_state=rs,
        )
        estimator.fit(fit_df[features], y_fit, sample_weight=weights)
        training_note = (
            "fairness-constrained HPO with joint reweighing on fit split; "
            "CV on a stratified training subsample"
        )
    else:
        raise ValueError(f"Unsupported strategy_type: {strategy_type}")

    raw_cal = np.asarray(estimator.predict_proba(cal_df[features]), dtype=float)[:, 1]
    raw_thr = np.asarray(estimator.predict_proba(thr_df[features]), dtype=float)[:, 1]
    calibrator, calibration_method, brier_scores = select_calibrator(
        y_cal.to_numpy(), raw_cal, y_thr.to_numpy(), raw_thr, random_state=rs
    )
    calibrated_thr = _apply_calibrator(calibrator, raw_thr)
    threshold, threshold_score = optimize_decision_threshold(
        y_thr.to_numpy(), calibrated_thr, str(config["threshold"].get("metric", "f1"))
    )
    validation_metrics = evaluate_predictions(y_thr.to_numpy(), calibrated_thr, threshold)
    label = "XGBoost" if model_kind == "xgboost" else "EBM"
    model_name = f"FairLend V2 {label} {strategy_type} {attribute}"
    candidate_metadata = {
        "project": "FairLend V2",
        "model_kind": model_kind,
        "strategy_type": strategy_type,
        "strategy_attribute": attribute,
        "model_name": model_name,
        "experimental": True,
        "automatic_promotion": False,
        "target": target,
        "features": features,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "threshold": float(threshold),
        "threshold_selection": "F1 optimization on threshold-validation split inside V2 train.csv",
        "threshold_validation_samples": int(len(y_thr)),
        "threshold_best_score": float(threshold_score),
        "calibration": {
            "method": calibration_method,
            "selection": config["calibration"]["selection"],
            "brier_by_method_on_threshold_split": brier_scores,
            "calibration_samples": int(len(y_cal)),
        },
        "hyperparameters": params,
        "training_note": training_note,
        "training_rows_used": training_rows,
        "fit_rows": int(len(fit_df)),
        "calibration_rows": int(len(cal_df)),
        "threshold_rows": int(len(y_thr)),
        "hpo": hpo_meta,
        "validation_metrics": validation_metrics,
        "data_used": "data/processed/train.csv only",
        "original_model_modified": False,
    }
    model = MitigatedModel(
        estimator=estimator,
        calibrator=calibrator,
        calibration_method=calibration_method,
        threshold=threshold,
        input_features=features,
        numeric_features=numeric,
        categorical_features=categorical,
        metadata=candidate_metadata,
    )
    return model, candidate_metadata


def predict_test_probabilities(model, test_df: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict_proba(test_df[model.input_features])[:, 1], dtype=float)


def evaluate_candidate_fairness(
    model_name: str,
    probabilities,
    test_df: pd.DataFrame,
    y_true,
    threshold: float,
    fairness_policy: dict,
    bootstrap_samples: int = 100,
) -> dict:
    """Point fairness metrics for Age and Income plus joint Age x Income metrics."""
    from fairness_engine import assess_model_fairness, bootstrap_confidence_intervals

    policy = copy.deepcopy(fairness_policy)
    policy["bootstrap_samples"] = int(bootstrap_samples)
    result = assess_model_fairness(model_name, y_true, probabilities, test_df, threshold, policy)
    joint_groups = group_values_for(test_df, "joint", fairness_policy)
    joint_result = compute_fairness_metrics(
        y_true, probabilities, joint_groups, "Age_x_Income", policy
    )
    result["joint_attribute"] = {
        "attribute": "Age_x_Income",
        "metrics": joint_result["metrics"],
        "group_count": len(joint_result["groups"]),
        "flags": joint_result.get("flags", []),
        "warnings": joint_result.get("warnings", []),
        "sample_sizes": {
            k: v["sample_size"] for k, v in joint_result["groups"].items()
        },
    }
    result["confidence_intervals"] = {}
    for attribute, spec in fairness_policy["sensitive_attributes"].items():
        if attribute not in result["attributes"]:
            continue
        groups = assign_groups(test_df[spec.get("source", attribute)], spec["groups"])
        labels = list(result["attributes"][attribute]["groups"].keys())
        result["confidence_intervals"][attribute] = bootstrap_confidence_intervals(
            y_true, probabilities, groups, labels, threshold, policy
        )
    return result


def policy_compliance(fairness_result: dict, fairness_policy: dict) -> dict:
    """Check every policy threshold for Age and Income without relaxing limits."""
    attributes = fairness_result.get("attributes", {})
    checks = {}
    all_satisfied = True
    t = fairness_policy["thresholds"]
    for attribute in ("Age", "Income"):
        if attribute not in attributes:
            continue
        metrics = attributes[attribute]["metrics"]
        dp = metrics.get("demographic_parity_difference")
        di = metrics.get("disparate_impact_ratio")
        eo = metrics.get("equal_opportunity_difference")
        eq = metrics.get("equalized_odds_difference")
        cb = metrics.get("calibration_bias_gap")
        mc = metrics.get("max_group_calibration_error")
        attr_checks = {
            "demographic_parity_difference": bool(
                dp is not None and dp <= t["demographic_parity_difference_max"]
            ),
            "disparate_impact_ratio": bool(
                di is not None
                and t["disparate_impact_ratio_min"] <= di <= t["disparate_impact_ratio_max"]
            ),
            "equal_opportunity_difference": bool(
                eo is not None and eo <= t["equal_opportunity_difference_max"]
            ),
            "equalized_odds_difference": bool(
                eq is not None and eq <= t["equalized_odds_difference_max"]
            ),
            "calibration_bias_gap": bool(
                cb is not None and cb <= t["calibration_bias_gap_max"]
            ),
            "max_group_calibration_error": bool(
                mc is not None and mc <= t["max_group_calibration_error_max"]
            ),
        }
        attr_ok = all(attr_checks.values())
        all_satisfied = all_satisfied and attr_ok
        checks[attribute] = {"satisfied": attr_ok, "checks": attr_checks}
    return {
        "all_policy_thresholds_satisfied": bool(all_satisfied),
        "attributes": checks,
        "thresholds_unchanged": True,
        "breach_count": int(
            sum(
                1
                for attr in checks.values()
                for value in attr["checks"].values()
                if not value
            )
        ),
    }


def pareto_frontier(candidates: list[dict]) -> list[dict]:
    """Non-dominated set: maximize ROC-AUC, minimize worst disparity and calibration error."""
    parsed = []
    for item in candidates:
        disparity = item.get("worst_disparity")
        calibration = item.get("worst_calibration_error")
        roc_auc = item.get("roc_auc")
        if disparity is None or calibration is None or roc_auc is None:
            continue
        parsed.append((item["candidate_id"], float(roc_auc), float(disparity), float(calibration)))
    frontier = []
    for cid, auc, disp, cal in parsed:
        dominated = False
        for other_id, o_auc, o_disp, o_cal in parsed:
            if other_id == cid:
                continue
            if (
                o_auc >= auc
                and o_disp <= disp
                and o_cal <= cal
                and (o_auc > auc or o_disp < disp or o_cal < cal)
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(
                {
                    "candidate_id": cid,
                    "roc_auc": auc,
                    "worst_disparity": disp,
                    "worst_calibration_error": cal,
                }
            )
    return sorted(frontier, key=lambda row: (-row["roc_auc"], row["worst_disparity"]))


def save_candidate(model, metadata: dict, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    meta_path = path.with_name(path.stem + "_metadata.json")
    meta_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    return path, meta_path


def load_candidate(path: Path):
    path = Path(path)
    model = joblib.load(path)
    meta_path = path.with_name(path.stem + "_metadata.json")
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return model, metadata


def expected_confusion_metrics(y_true, p_default) -> dict:
    """Binary metrics from the expected confusion matrix of a randomized classifier."""
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.clip(np.asarray(p_default, dtype=float).ravel(), 0.0, 1.0)
    if len(y) != len(p):
        raise ValueError("y_true and p_default must have the same length")
    positive = y == 1
    tp = float(np.sum(p[positive]))
    fn = float(np.sum(1.0 - p[positive]))
    fp = float(np.sum(p[~positive]))
    tn = float(np.sum(1.0 - p[~positive]))
    n = float(len(y))
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2.0 * tp / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
    clipped = np.clip(p, 1e-15, 1.0 - 1e-15)
    return {
        "accuracy": float((tp + tn) / n) if n else 0.0,
        "balanced_accuracy": float((recall + specificity) / 2.0),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(__import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(y, p)),
        "pr_auc": float(__import__("sklearn.metrics", fromlist=["average_precision_score"]).average_precision_score(y, p)),
        "brier_score": float(np.mean((y - p) ** 2)),
        "log_loss": float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))),
        "confusion_matrix": {
            "tp": round(tp, 4), "fp": round(fp, 4), "fn": round(fn, 4), "tn": round(tn, 4)
        },
        "decision_rule": "randomized_expected_confusion",
    }


def _expected_rate_attribute(p_default, y_true, values, attribute_name, policy) -> dict:
    from fairness_engine import flag_disparities

    y = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(p_default, dtype=float).ravel()
    groups_series = pd.Series(values).astype(str).reset_index(drop=True)
    min_size = int(policy["min_group_size"])
    y_fav = 1 - y
    p_fav = 1.0 - p
    groups_out = {}
    warnings = []
    for label in sorted(groups_series.unique().tolist()):
        mask = (groups_series == label).to_numpy()
        n = int(mask.sum())
        y_g = y[mask]
        p_g = p[mask]
        fav_g = y_fav[mask]
        pfav_g = p_fav[mask]
        pos = fav_g == 1
        neg = fav_g == 0
        tpr = float(pfav_g[pos].mean()) if pos.any() else None
        fpr = float(pfav_g[neg].mean()) if neg.any() else None
        observed_default = float(y_g.mean()) if n else None
        mean_pred_default = float(p_g.mean()) if n else None
        bias = (
            mean_pred_default - observed_default
            if observed_default is not None and mean_pred_default is not None
            else None
        )
        cal_error = abs(bias) if bias is not None else None
        accuracy = float((y_g * p_g + (1 - y_g) * (1 - p_g)).mean()) if n else None
        groups_out[label] = {
            "label": label,
            "sample_size": n,
            "observed_default_rate": observed_default,
            "observed_favourable_rate": float(fav_g.mean()) if n else None,
            "mean_predicted_default_probability": mean_pred_default,
            "predicted_favourable_rate": float(pfav_g.mean()) if n else None,
            "selection_rate_favourable": float(pfav_g.mean()) if n else None,
            "true_positive_rate_favourable": tpr,
            "false_positive_rate_favourable": fpr,
            "accuracy": accuracy,
            "calibration_error": cal_error,
            "calibration_bias_predicted_minus_observed": bias,
            "insufficient_data": n < min_size,
        }
        if n < min_size:
            warnings.append({
                "type": "insufficient_data", "attribute": attribute_name, "group": label,
                "sample_size": n, "min_group_size": min_size,
                "message": f"Group '{label}' has {n} rows, below min_group_size {min_size}. Metrics are not reliable.",
            })
        elif y_g.min() == y_g.max():
            warnings.append({
                "type": "single_class_group", "attribute": attribute_name, "group": label,
                "sample_size": n,
                "message": f"Group '{label}' has only one true class; TPR/FPR are undefined.",
            })
    usable = [label for label in groups_out if not groups_out[label]["insufficient_data"]]
    if len(usable) < 2:
        warnings.append({
            "type": "insufficient_groups", "attribute": attribute_name,
            "message": "Fewer than two groups meet min_group_size; disparity metrics are unavailable.",
        })

    def values_of(field):
        return {label: groups_out[label][field] for label in usable if groups_out[label][field] is not None}

    selection = values_of("selection_rate_favourable")
    tpr = values_of("true_positive_rate_favourable")
    fpr = values_of("false_positive_rate_favourable")
    bias_values = values_of("calibration_bias_predicted_minus_observed")
    cal_errors = values_of("calibration_error")
    dp_difference = float(max(selection.values()) - min(selection.values())) if len(selection) >= 2 else None
    di_ratio = (
        float(min(selection.values()) / max(selection.values()))
        if len(selection) >= 2 and max(selection.values()) > 0
        else None
    )
    eo_difference = float(max(tpr.values()) - min(tpr.values())) if len(tpr) >= 2 else None
    eq_odds_difference = (
        float(max(max(tpr.values()) - min(tpr.values()), max(fpr.values()) - min(fpr.values())))
        if len(tpr) >= 2 and len(fpr) >= 2
        else None
    )
    calibration_bias_gap = (
        float(max(bias_values.values()) - min(bias_values.values()))
        if len(bias_values) >= 2
        else None
    )
    max_group_calibration_error = float(max(cal_errors.values())) if cal_errors else None
    metrics = {
        "demographic_parity_difference": dp_difference,
        "disparate_impact_ratio": di_ratio,
        "equal_opportunity_difference": eo_difference,
        "equalized_odds_difference": eq_odds_difference,
        "calibration_bias_gap": calibration_bias_gap,
        "max_group_calibration_error": max_group_calibration_error,
    }
    return {
        "attribute": attribute_name,
        "favourable_outcome": "non_default (expected randomized prediction)",
        "decision_threshold": None,
        "decision_rule": "randomized_expected_rate",
        "groups": groups_out,
        "warnings": warnings,
        "metrics": metrics,
        "confidence_intervals": {},
        "flags": flag_disparities(metrics, policy, attribute_name),
    }


def evaluate_expected_rate_fairness(model_name, p_default, test_df, y_true, fairness_policy) -> dict:
    """Fairness of a randomized classifier using expected group rates (no hard cutoff)."""
    attributes = {}
    all_flags = []
    all_warnings = []
    for attribute, spec in fairness_policy["sensitive_attributes"].items():
        groups = assign_groups(test_df[spec.get("source", attribute)], spec["groups"])
        result = _expected_rate_attribute(p_default, y_true, groups, attribute, fairness_policy)
        attributes[attribute] = result
        all_flags.extend(result.get("flags", []))
        all_warnings.extend(result.get("warnings", []))
    joint_groups = group_values_for(test_df, "joint", fairness_policy)
    joint = _expected_rate_attribute(p_default, y_true, joint_groups, "Age_x_Income", fairness_policy)
    return {
        "model": model_name,
        "decision_threshold": None,
        "decision_rule": "randomized_expected_rate",
        "favourable_outcome": "non_default",
        "attributes": attributes,
        "joint_attribute": {
            "attribute": "Age_x_Income",
            "metrics": joint["metrics"],
            "group_count": len(joint["groups"]),
            "flags": joint["flags"],
            "warnings": joint["warnings"],
            "sample_sizes": {k: v["sample_size"] for k, v in joint["groups"].items()},
        },
        "confidence_intervals": {},
        "flags": all_flags,
        "warnings": all_warnings,
        "disparity_detected": bool(all_flags),
        "method_note": (
            "Expected rates of the Fairlearn randomized classifier: selection rate is the mean "
            "predicted favourable probability; TPR/FPR are group means of the predicted "
            "favourable probability over favourable labels. This matches the randomized decision rule."
        ),
    }
