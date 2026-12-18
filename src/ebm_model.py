"""Explainable Boosting Machine wrapper for the FairLend V2 schema.

The V2 EBM works directly on the 16 raw predictive features of the V2
pipeline. Preprocessing is stateless and configuration-driven so the same
class supports training, recalibration, local explanations and API scoring.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def to_jsonable(value: Any) -> Any:
    """Convert numpy and pandas values to JSON-safe Python values."""

    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [to_jsonable(item) for item in value.tolist()]
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, str):
        return value
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        missing = False
    if isinstance(missing, (bool, np.bool_)) and missing:
        return None
    if hasattr(value, "item"):
        try:
            return to_jsonable(value.item())
        except (TypeError, ValueError):
            pass
    return str(value)


class EbmFeaturePreprocessor:
    """Stateless, configuration-driven feature preparation for V2 EBM."""

    SUPPORTED_ENGINEERING = {"none"}

    def __init__(
        self,
        raw_input_features,
        numeric_features,
        categorical_features,
        engineering="none",
        drop_features=None,
        feature_order=None,
    ):
        self.raw_input_features = list(raw_input_features)
        self.numeric_features = list(numeric_features)
        self.categorical_features = list(categorical_features)
        self.engineering = engineering or "none"
        self.drop_features = list(drop_features or [])

        if not self.raw_input_features:
            raise ValueError("raw_input_features must not be empty")
        if not self.numeric_features and not self.categorical_features:
            raise ValueError("At least one numeric or categorical feature is required")
        if self.engineering not in self.SUPPORTED_ENGINEERING:
            raise ValueError(
                "engineering must be one of " f"{sorted(self.SUPPORTED_ENGINEERING)}"
            )
        overlap = set(self.numeric_features) & set(self.categorical_features)
        if overlap:
            raise ValueError(
                f"Features cannot be both numeric and categorical: {sorted(overlap)}"
            )
        if len(set(self.numeric_features)) != len(self.numeric_features):
            raise ValueError("numeric_features must not contain duplicates")
        if len(set(self.categorical_features)) != len(self.categorical_features):
            raise ValueError("categorical_features must not contain duplicates")
        if len(set(self.raw_input_features)) != len(self.raw_input_features):
            raise ValueError("raw_input_features must not contain duplicates")

        configured = self.numeric_features + self.categorical_features
        unknown = [name for name in configured if name not in self.raw_input_features]
        if unknown:
            raise ValueError(
                f"Configured model features are missing from raw_input_features: {unknown}"
            )
        self.output_features = (
            list(feature_order) if feature_order is not None else configured
        )
        if len(set(self.output_features)) != len(self.output_features):
            raise ValueError("feature_order must not contain duplicates")
        if set(self.output_features) != set(configured):
            raise ValueError(
                "feature_order must contain exactly the configured numeric and "
                "categorical features"
            )

    def transform(self, X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            frame = X.copy()
        else:
            frame = pd.DataFrame(X)

        missing_raw = [
            feature
            for feature in self.raw_input_features
            if feature not in frame.columns
        ]
        if missing_raw:
            raise ValueError(f"Missing model input features: {missing_raw}")

        frame = frame.loc[:, self.raw_input_features].copy()

        for feature in self.numeric_features:
            if feature in frame.columns:
                frame[feature] = pd.to_numeric(frame[feature], errors="raise")

        if self.drop_features:
            frame = frame.drop(
                columns=[name for name in self.drop_features if name in frame.columns]
            )

        required = self.numeric_features + self.categorical_features
        missing_selected = [name for name in required if name not in frame.columns]
        if missing_selected:
            raise ValueError(
                "Selected EBM features are unavailable after preprocessing: "
                f"{missing_selected}"
            )

        output = pd.DataFrame(index=frame.index)
        for feature in self.output_features:
            if feature in self.numeric_features:
                values = pd.to_numeric(frame[feature], errors="raise")
                output[feature] = values.replace([np.inf, -np.inf], np.nan)
            else:
                output[feature] = frame[feature].astype("string")
        return output

    def get_config(self) -> dict:
        return {
            "raw_input_features": list(self.raw_input_features),
            "numeric_features": list(self.numeric_features),
            "categorical_features": list(self.categorical_features),
            "engineering": self.engineering,
            "drop_features": list(self.drop_features),
            "feature_order": list(self.output_features),
        }


class PlattCalibrator:
    """Small wrapper so sigmoid calibration accepts a 1D probability array."""

    def __init__(self, model):
        self.model = model

    def predict(self, probabilities):
        values = np.asarray(probabilities, dtype=float).reshape(-1, 1)
        return self.model.predict_proba(values)[:, 1]


class EbmChallengerModel:
    """Serializable EBM model with calibration and a stored decision threshold.

    Exposes the same prediction contract as the V2 XGBoost adapter:
    ``input_features``, ``threshold``, ``predict_proba`` and ``predict``.
    This lets the DiCE engine use either V2 model without changing its
    candidate validation or ranking logic.
    """

    def __init__(
        self,
        ebm,
        preprocessor,
        calibrator,
        threshold,
        model_name="FairLend V2 EBM",
        imbalance_strategy="unweighted",
        calibration_method="isotonic",
        random_state=42,
    ):
        self.ebm = ebm
        self.preprocessor = preprocessor
        self.calibrator = calibrator
        self.threshold = float(threshold)
        self.input_features = list(preprocessor.raw_input_features)
        self.feature_names = list(preprocessor.output_features)
        self.model_name = model_name
        self.imbalance_strategy = imbalance_strategy
        self.calibration_method = calibration_method
        self.random_state = int(random_state)

    def prepare(self, X) -> pd.DataFrame:
        return self.preprocessor.transform(X)

    def predict_raw_proba(self, X) -> np.ndarray:
        prepared = self.prepare(X)
        raw = np.asarray(self.ebm.predict_proba(prepared), dtype=float)
        if raw.ndim != 2 or raw.shape[1] < 2:
            raise ValueError("EBM must return two-column probabilities")
        return raw[:, 1]

    def calibrate_probabilities(self, raw_probabilities) -> np.ndarray:
        raw = np.asarray(raw_probabilities, dtype=float)
        if self.calibrator is None:
            calibrated = raw
        else:
            calibrated = np.asarray(self.calibrator.predict(raw), dtype=float)
        return np.clip(calibrated, 0.0, 1.0)

    def predict_proba(self, X) -> np.ndarray:
        raw = self.predict_raw_proba(X)
        calibrated = self.calibrate_probabilities(raw)
        return np.column_stack([1.0 - calibrated, calibrated])

    def predict(self, X) -> np.ndarray:
        probabilities = self.predict_proba(X)[:, 1]
        return (probabilities >= self.threshold).astype(int)


def compute_sample_weight(y, strategy="unweighted"):
    """Return weights for the weighted EBM or None for the unweighted EBM."""

    normalized = str(strategy).lower()
    if normalized in {"unweighted", "none"}:
        return None
    if normalized not in {"weighted", "balanced"}:
        raise ValueError("strategy must be 'unweighted' or 'weighted'")

    values = np.asarray(y, dtype=int)
    positive = int((values == 1).sum())
    negative = int((values == 0).sum())
    if positive == 0 or negative == 0:
        raise ValueError("Weighted EBM requires both classes in the training fold")
    positive_weight = negative / positive
    return np.where(values == 1, positive_weight, 1.0).astype(float)


def fit_probability_calibrator(
    y,
    probabilities,
    method="isotonic",
    random_state=42,
):
    """Fit probability calibration using validation data only."""

    normalized = str(method or "none").lower()
    if normalized in {"none", "uncalibrated"}:
        return None

    actual = np.asarray(pd.Series(y).astype(int), dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    if scores.ndim != 1 or len(scores) != len(actual):
        raise ValueError("Calibration inputs must be one-dimensional and aligned")
    if not np.all(np.isfinite(scores)):
        raise ValueError("Calibration probabilities must be finite")

    if normalized == "isotonic":
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(scores, actual)
        return calibrator
    if normalized in {"platt", "sigmoid"}:
        model = LogisticRegression(
            max_iter=1000,
            random_state=int(random_state),
        )
        model.fit(scores.reshape(-1, 1), actual)
        return PlattCalibrator(model)
    raise ValueError("calibration method must be 'isotonic', 'platt' or 'none'")


def optimize_decision_threshold(y, probabilities, metric="f1"):
    """Choose a decision threshold on validation probabilities only."""

    name = str(metric or "f1").lower()
    if name not in {"f1", "f2"}:
        raise ValueError("threshold metric must be 'f1' or 'f2'")
    beta = 1.0 if name == "f1" else 2.0

    actual = np.asarray(pd.Series(y).astype(int), dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    if scores.ndim != 1 or len(scores) != len(actual):
        raise ValueError("Threshold inputs must be one-dimensional and aligned")
    if not np.all(np.isfinite(scores)):
        raise ValueError("Threshold probabilities must be finite")

    precision, recall, thresholds = precision_recall_curve(actual, scores)
    precision = precision[:-1]
    recall = recall[:-1]
    if len(thresholds) == 0:
        return 0.5, 0.0

    beta_squared = beta ** 2
    fbeta = (
        (1.0 + beta_squared) * precision * recall
        / np.maximum(beta_squared * precision + recall, 1e-12)
    )
    best_index = int(np.argmax(fbeta))
    return float(thresholds[best_index]), float(fbeta[best_index])


def evaluate_predictions(y, probabilities, threshold):
    """Compute binary classification metrics for one threshold."""

    actual = np.asarray(pd.Series(y).astype(int), dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    if scores.ndim != 1 or len(scores) != len(actual):
        raise ValueError("Evaluation inputs must be one-dimensional and aligned")
    if not np.all(np.isfinite(scores)):
        raise ValueError("Evaluation probabilities must be finite")

    predictions = (scores >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(actual, predictions, labels=[0, 1]).ravel()
    clipped = np.clip(scores, 1e-15, 1.0 - 1e-15)

    return {
        "accuracy": float(accuracy_score(actual, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predictions)),
        "precision": float(precision_score(actual, predictions, zero_division=0)),
        "recall": float(recall_score(actual, predictions, zero_division=0)),
        "f1": float(f1_score(actual, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, scores)),
        "pr_auc": float(average_precision_score(actual, scores)),
        "brier_score": float(brier_score_loss(actual, scores)),
        "log_loss": float(log_loss(actual, clipped, labels=[0, 1])),
        "threshold": float(threshold),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def build_local_explanation(model: EbmChallengerModel, raw_input) -> dict:
    """Build a native EBM local explanation on the raw logit scale."""

    if isinstance(raw_input, pd.DataFrame):
        frame = raw_input.copy()
    elif isinstance(raw_input, dict):
        frame = pd.DataFrame([raw_input])
    else:
        frame = pd.DataFrame(raw_input)

    missing = [name for name in model.input_features if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing model input features: {missing}")
    if len(frame) != 1:
        raise ValueError("Local explanation requires exactly one applicant row")
    frame = frame.loc[:, model.input_features].copy()

    prepared = model.prepare(frame)
    ebm = model.ebm
    expected_features = list(getattr(ebm, "feature_names_in_", model.feature_names))
    if list(prepared.columns) != expected_features:
        prepared = prepared.loc[:, expected_features]

    terms_matrix = np.asarray(ebm.eval_terms(prepared), dtype=float)
    if terms_matrix.ndim != 2 or terms_matrix.shape[0] != 1:
        raise ValueError("EBM eval_terms returned an unexpected shape")
    decision = np.asarray(ebm.decision_function(prepared), dtype=float).ravel()
    raw_probability = np.asarray(ebm.predict_proba(prepared), dtype=float)[0, 1]
    calibrated_probability = float(model.calibrate_probabilities([raw_probability])[0])
    intercept = float(np.ravel(ebm.intercept_)[0])

    term_names = list(ebm.term_names_)
    term_features = list(ebm.term_features_)
    feature_types = list(getattr(ebm, "feature_types_in_", []))
    row = prepared.iloc[0]

    contributions = []
    for index, term_name in enumerate(term_names):
        feature_indices = list(term_features[index])
        feature_names = [expected_features[position] for position in feature_indices]
        feature_values = [to_jsonable(row.iloc[position]) for position in feature_indices]
        contribution = float(terms_matrix[0, index])
        if len(feature_indices) > 1:
            term_type = "interaction"
        elif feature_types:
            term_type = str(feature_types[feature_indices[0]])
        else:
            term_type = "feature"
        contributions.append(
            {
                "term": str(term_name),
                "features": feature_names,
                "feature_values": feature_values,
                "contribution_logit": contribution,
                "direction": (
                    "increases_risk"
                    if contribution > 0
                    else "decreases_risk"
                    if contribution < 0
                    else "neutral"
                ),
                "term_type": term_type,
            }
        )

    contributions.sort(key=lambda item: (-abs(item["contribution_logit"]), item["term"]))
    for rank, item in enumerate(contributions, start=1):
        item["rank"] = rank

    reconstructed = intercept + sum(item["contribution_logit"] for item in contributions)
    additivity_error = abs(reconstructed - float(decision[0]))
    if additivity_error > 1e-6:
        raise ValueError("Native EBM additivity check failed")

    prepared_values = {
        str(name): to_jsonable(row.iloc[position])
        for position, name in enumerate(expected_features)
    }

    return {
        "base_logit": intercept,
        "decision_logit": float(decision[0]),
        "raw_default_probability": float(raw_probability),
        "default_probability": calibrated_probability,
        "decision_threshold": float(model.threshold),
        "predicted_class": int(calibrated_probability >= float(model.threshold)),
        "logit_additivity_error": float(additivity_error),
        "term_count": len(contributions),
        "interaction_term_count": sum(
            1 for item in contributions if item["term_type"] == "interaction"
        ),
        "terms": contributions,
        "prepared_features": prepared_values,
        "explanation_method": "native_ebm_terms",
        "calibration_note": (
            "Native EBM term contributions add up on the raw logit scale. "
            "The calibrated probability applies the stored probability "
            "calibrator after the native EBM score."
        ),
    }


def generate_explanations(challenger: EbmChallengerModel, X_fit_prepared, policy, sample_applicant):
    """Generate global importance, effect curves, interactions and a local example."""

    ebm = challenger.ebm
    feature_names = list(ebm.feature_names_in_)
    term_names = list(ebm.term_names_)
    term_features = list(ebm.term_features_)
    feature_types = list(getattr(ebm, "feature_types_in_", []))
    importances = np.asarray(ebm.term_importances(), dtype=float)
    global_explanation = ebm.explain_global()

    term_rows = []
    for index, term_name in enumerate(term_names):
        feature_indices = list(term_features[index])
        names = [feature_names[position] for position in feature_indices]
        importance = float(importances[index])
        term_rows.append(
            {
                "term": str(term_name),
                "features": names,
                "term_type": (
                    "interaction"
                    if len(feature_indices) > 1
                    else (str(feature_types[feature_indices[0]]) if feature_types else "feature")
                ),
                "importance": importance,
            }
        )
    term_rows.sort(key=lambda item: (-item["importance"], item["term"]))
    for rank, item in enumerate(term_rows, start=1):
        item["rank"] = rank

    feature_importance = []
    for feature in feature_names:
        main_importance = 0.0
        total_importance = 0.0
        for item in term_rows:
            if feature in item["features"]:
                total_importance += item["importance"]
                if len(item["features"]) == 1:
                    main_importance += item["importance"]
        feature_importance.append(
            {
                "feature": feature,
                "main_effect_importance": float(main_importance),
                "total_effect_importance": float(total_importance),
            }
        )
    feature_importance.sort(
        key=lambda item: (-item["total_effect_importance"], item["feature"])
    )
    for rank, item in enumerate(feature_importance, start=1):
        item["rank"] = rank

    curves = {}
    interactions = []
    for index, term_name in enumerate(term_names):
        feature_indices = list(term_features[index])
        if len(feature_indices) == 1:
            feature = feature_names[feature_indices[0]]
            data = global_explanation.data(index)
            if not isinstance(data, dict):
                continue
            curves[feature] = {
                "feature": feature,
                "term": str(term_name),
                "feature_type": str(
                    feature_types[feature_indices[0]] if feature_types else "feature"
                ),
                "curve_type": data.get("type"),
                "names": to_jsonable(data.get("names", [])),
                "scores": to_jsonable(data.get("scores", [])),
                "scores_range": to_jsonable(data.get("scores_range")),
                "upper_bounds": to_jsonable(data.get("upper_bounds")),
                "lower_bounds": to_jsonable(data.get("lower_bounds")),
                "density": to_jsonable(data.get("density")),
                "missing_bin_score": float(ebm.term_scores_[index][0]),
            }
        elif len(feature_indices) > 1:
            data = global_explanation.data(index)
            interactions.append(
                {
                    "term": str(term_name),
                    "features": [feature_names[position] for position in feature_indices],
                    "importance": float(importances[index]),
                    "curve": to_jsonable(data) if isinstance(data, dict) else None,
                }
            )
    interactions.sort(key=lambda item: (-item["importance"], item["term"]))

    local_example = build_local_explanation(challenger, sample_applicant)

    notes = policy.get("explanation", {}).get(
        "curve_missing_values_note",
        "EBM keeps a separate score for missing values.",
    )
    global_payload = {
        "model_name": policy.get("model_name", "FairLend V2 EBM"),
        "explanation_method": "native_ebm",
        "background_samples": int(len(X_fit_prepared)),
        "input_feature_count": len(challenger.input_features),
        "model_feature_count": len(feature_names),
        "term_count": len(term_rows),
        "interaction_count": len(interactions),
        "sensitive_attributes_audit_only": list(policy.get("sensitive_attributes", [])),
        "prepared_features": list(feature_names),
        "term_importance": term_rows,
        "feature_importance": feature_importance,
        "missing_values_note": notes,
    }
    return {
        "global": global_payload,
        "curves": {
            "model_name": policy.get("model_name", "FairLend V2 EBM"),
            "explanation_method": "native_ebm_feature_effect_curves",
            "feature_count": len(curves),
            "missing_values_note": notes,
            "curves": curves,
        },
        "interactions": {
            "model_name": policy.get("model_name", "FairLend V2 EBM"),
            "explanation_method": "native_ebm_interactions",
            "interaction_count": len(interactions),
            "interactions": interactions,
        },
        "local_example": local_example,
    }
