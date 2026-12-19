"""DiCE counterfactual engine for FairLend V2 models.

Works with the trained V2 XGBoost pipeline and with the V2 EBM wrapper.
Both models expose the same contract: ``input_features``, ``threshold``,
``predict_proba`` and ``predict``. Each model's stored decision threshold is
used dynamically. Every DiCE candidate is re-validated against the same
model before it is returned.
"""
from __future__ import annotations

import json
import math
import os
import random
import threading
from functools import lru_cache
from importlib.metadata import version as package_version
from pathlib import Path

import dice_ml
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY_PATH = ROOT / "configs" / "counterfactual_policy.json"
GENERATION_LOCK = threading.Lock()
HIGH_RISK_BAND = 0.60

NUMERIC_DIRECTIONS = {"increase", "decrease", "any"}
RESTRICTED_CATEGORIES = {"sensitive", "immutable", "historical"}


class CounterfactualError(Exception):
    status_code = 422


class CounterfactualInputError(CounterfactualError):
    status_code = 422


class CounterfactualNotApplicable(CounterfactualError):
    status_code = 409


class CounterfactualConfigError(CounterfactualError):
    status_code = 500


class CounterfactualGenerationError(CounterfactualError):
    status_code = 500


def _policy_path(path=None):
    if path is not None:
        return Path(path)
    configured = os.getenv("FAIRLEND_COUNTERFACTUAL_CONFIG")
    return Path(configured) if configured else DEFAULT_POLICY_PATH


def _resolve_path(path_value):
    path = Path(path_value)
    return path if path.is_absolute() else ROOT / path


def _validate_policy(policy):
    if not isinstance(policy, dict):
        raise CounterfactualConfigError("Counterfactual policy must be a JSON object")

    for key in [
        "outcome_name",
        "feature_types",
        "actionable_features",
        "restricted_features",
        "sensitive_attributes",
        "ranking_weights",
    ]:
        if key not in policy:
            raise CounterfactualConfigError(
                f"Counterfactual policy is missing required key: {key}"
            )

    feature_types = policy["feature_types"]
    actionable = policy["actionable_features"]
    restricted = policy["restricted_features"]
    weights = policy["ranking_weights"]

    if not isinstance(feature_types, dict) or not feature_types:
        raise CounterfactualConfigError("feature_types must be a non-empty object")
    if not isinstance(actionable, dict) or not actionable:
        raise CounterfactualConfigError("actionable_features must be a non-empty object")
    if not isinstance(restricted, dict) or not restricted:
        raise CounterfactualConfigError("restricted_features must be a non-empty object")

    for feature, config in feature_types.items():
        if not isinstance(config, dict) or config.get("type") not in {"numeric", "categorical"}:
            raise CounterfactualConfigError(
                f"Feature '{feature}' must declare type 'numeric' or 'categorical'"
            )
        if config["type"] == "numeric":
            precision = config.get("precision", 0)
            if not isinstance(precision, int) or precision < 0:
                raise CounterfactualConfigError(
                    f"Feature '{feature}' precision must be a non-negative integer"
                )
        else:
            categories = config.get("categories")
            if categories is not None and (
                not isinstance(categories, list) or not categories
            ):
                raise CounterfactualConfigError(
                    f"Categorical feature '{feature}' categories must be a non-empty list"
                )

    overlap = set(actionable) & set(restricted)
    if overlap:
        raise CounterfactualConfigError(
            f"Features cannot be both actionable and restricted: {sorted(overlap)}"
        )

    sensitive = set(policy.get("sensitive_attributes", []))
    if sensitive & set(actionable):
        raise CounterfactualConfigError(
            f"Sensitive attributes cannot be actionable: {sorted(sensitive & set(actionable))}"
        )

    for feature, config in feature_types.items():
        if feature not in actionable and feature not in restricted:
            raise CounterfactualConfigError(
                f"Feature '{feature}' must be configured as actionable or restricted"
            )

    for feature, config in actionable.items():
        if feature not in feature_types:
            raise CounterfactualConfigError(
                f"Actionable feature '{feature}' is missing from feature_types"
            )
        if not isinstance(config, dict):
            raise CounterfactualConfigError(
                f"Actionable feature '{feature}' config must be an object"
            )
        weight = config.get("cost_weight", 0)
        if not isinstance(weight, (int, float)) or weight < 0:
            raise CounterfactualConfigError(
                f"Actionable feature '{feature}' cost_weight must be non-negative"
            )
        if feature_types[feature]["type"] == "numeric":
            low = config.get("min")
            high = config.get("max")
            if low is None or high is None or low > high:
                raise CounterfactualConfigError(
                    f"Actionable numeric feature '{feature}' requires min <= max"
                )
            if config.get("direction", "any") not in NUMERIC_DIRECTIONS:
                raise CounterfactualConfigError(
                    f"Actionable feature '{feature}' has invalid direction"
                )
        else:
            allowed = config.get("allowed_values")
            if allowed is not None and (not isinstance(allowed, list) or not allowed):
                raise CounterfactualConfigError(
                    f"Actionable categorical feature '{feature}' allowed_values must be a non-empty list"
                )

    for feature, config in restricted.items():
        if not isinstance(config, dict):
            raise CounterfactualConfigError(
                f"Restricted feature '{feature}' config must be an object"
            )
        if config.get("category") not in RESTRICTED_CATEGORIES:
            raise CounterfactualConfigError(
                f"Restricted feature '{feature}' category must be one of "
                f"{sorted(RESTRICTED_CATEGORIES)}"
            )

    for key in ["risk_reduction", "feasibility", "cost"]:
        value = weights.get(key)
        if not isinstance(value, (int, float)) or value < 0:
            raise CounterfactualConfigError(
                f"ranking_weights.{key} must be a non-negative number"
            )
    if sum(float(weights[key]) for key in ["risk_reduction", "feasibility", "cost"]) <= 0:
        raise CounterfactualConfigError("ranking_weights must sum to a positive value")

    dice_config = policy.get("dice", {})
    if not isinstance(dice_config, dict):
        raise CounterfactualConfigError("dice config must be an object")
    if dice_config.get("method", "random") not in {"random", "genetic"}:
        raise CounterfactualConfigError("dice.method must be 'random' or 'genetic'")
    total_candidates = dice_config.get("total_candidates", 5)
    if not isinstance(total_candidates, int) or total_candidates < 1:
        raise CounterfactualConfigError("dice.total_candidates must be a positive integer")


def load_policy(path=None):
    resolved = _policy_path(path)
    try:
        policy = json.loads(resolved.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CounterfactualConfigError(
            f"Counterfactual policy could not be read: {resolved.name}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise CounterfactualConfigError(
            f"Counterfactual policy is not valid JSON: {resolved.name}"
        ) from exc
    _validate_policy(policy)
    return policy


@lru_cache(maxsize=8)
def _load_training_columns(path_str, file_stamp, columns):
    path = Path(path_str)
    frame = pd.read_csv(path, usecols=list(columns))
    return {column: frame[column] for column in columns}


def _training_column(path, file_stamp, column):
    try:
        return _load_training_columns(str(path), file_stamp, (column,))[column]
    except (OSError, ValueError) as exc:
        raise CounterfactualConfigError(
            f"Training data column '{column}' is unavailable for counterfactual setup"
        ) from exc


def _training_path(policy):
    return _resolve_path(policy.get("training_data_path", "data/processed/train.csv"))


def _file_stamp(path):
    try:
        return path.stat().st_mtime_ns
    except OSError as exc:
        raise CounterfactualConfigError(
            f"Training data file is unavailable: {path.name}"
        ) from exc


def _feature_plan(model, policy):
    inputs = list(model.input_features)
    feature_types = policy["feature_types"]
    actionable = policy["actionable_features"]
    restricted = policy["restricted_features"]

    missing_types = [feature for feature in inputs if feature not in feature_types]
    if missing_types:
        raise CounterfactualConfigError(
            f"Model features missing from counterfactual feature_types: {missing_types}"
        )

    unclassified = [
        feature
        for feature in inputs
        if feature not in actionable and feature not in restricted
    ]
    if unclassified:
        raise CounterfactualConfigError(
            "Model features must be configured as actionable or restricted: "
            f"{unclassified}"
        )

    train_path = None
    stamp = None
    categories = {}
    numeric_ranges = {}

    def training_column(feature):
        nonlocal train_path, stamp
        if train_path is None:
            train_path = _training_path(policy)
            stamp = _file_stamp(train_path)
        return _training_column(train_path, stamp, feature)

    for feature in inputs:
        config = feature_types[feature]
        if config["type"] == "numeric":
            if feature in actionable:
                low = actionable[feature]["min"]
                high = actionable[feature]["max"]
            else:
                low = config.get("min")
                high = config.get("max")
                if low is None or high is None:
                    values = pd.to_numeric(training_column(feature), errors="coerce").dropna()
                    if values.empty:
                        raise CounterfactualConfigError(
                            f"Numeric feature '{feature}' has no configured or training range"
                        )
                    low = float(values.min())
                    high = float(values.max())
            numeric_ranges[feature] = (low, high)
        else:
            configured = config.get("categories")
            if configured is not None:
                if not isinstance(configured, list) or not configured:
                    raise CounterfactualConfigError(
                        f"Categories for '{feature}' must be a non-empty list"
                    )
                categories[feature] = [str(value) for value in configured]
            else:
                values = training_column(feature).dropna()
                categories[feature] = sorted({str(value) for value in values.unique().tolist()})
                if not categories[feature]:
                    raise CounterfactualConfigError(
                        f"Categorical feature '{feature}' has no configured or training categories"
                    )

    return {
        "inputs": inputs,
        "feature_types": feature_types,
        "actionable": actionable,
        "restricted": restricted,
        "categories": categories,
        "numeric_ranges": numeric_ranges,
    }


def _is_missing(value):
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(result) if isinstance(result, (bool, np.bool_)) else False


def _normalize_value(value, feature, feature_plan):
    config = feature_plan["feature_types"][feature]
    if _is_missing(value):
        raise ValueError(f"Feature '{feature}' is missing")
    if config["type"] == "numeric":
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"Feature '{feature}' is not finite")
        precision = int(config.get("precision", 0))
        if config.get("dtype", "int") == "int" or precision == 0:
            rounded = int(round(number))
            if abs(number - rounded) > 1e-6:
                raise ValueError(f"Feature '{feature}' must be an integer")
            return rounded
        return round(number, precision)
    return str(value)


def _clean_applicant(applicant):
    if not isinstance(applicant, dict):
        raise CounterfactualInputError("Applicant payload must be an object")
    return dict(applicant)


def _validate_original(applicant, feature_plan):
    missing = [
        feature
        for feature in feature_plan["inputs"]
        if feature not in applicant or _is_missing(applicant.get(feature))
    ]
    if missing:
        raise CounterfactualInputError(
            "Counterfactual generation requires values for all model features. "
            f"Missing or empty fields: {missing}"
        )
    original = {}
    for feature in feature_plan["inputs"]:
        value = _normalize_value(applicant[feature], feature, feature_plan)
        config = feature_plan["feature_types"][feature]
        if config["type"] == "numeric":
            low, high = feature_plan["numeric_ranges"][feature]
            if not float(low) <= float(value) <= float(high):
                raise CounterfactualInputError(
                    f"Feature '{feature}' is outside the configured range [{low}, {high}]"
                )
        else:
            if str(value) not in feature_plan["categories"][feature]:
                raise CounterfactualInputError(
                    f"Feature '{feature}' has invalid category: {value}"
                )
        original[feature] = value
    return original


class XGBoostPipelineModel:
    """Adapter for the saved FairLend V2 scikit-learn XGBoost pipeline."""

    def __init__(self, pipeline, metadata):
        self.pipeline = pipeline
        self.metadata = metadata
        self.input_features = list(metadata["features"])
        self.numeric_features = list(metadata["numeric_features"])
        self.categorical_features = list(metadata["categorical_features"])
        self.threshold = float(metadata["threshold"])
        self.model_name = str(metadata.get("model", "FairLend V2 XGBoost"))
        if metadata.get("model") and metadata.get("project"):
            self.model_name = f"{metadata['project']} {metadata['model']}"

    def _frame(self, data):
        if isinstance(data, pd.DataFrame):
            frame = data.copy()
        else:
            array = np.asarray(data)
            if array.ndim == 1:
                array = array.reshape(1, -1)
            frame = pd.DataFrame(array, columns=self.input_features)
        missing = [column for column in self.input_features if column not in frame.columns]
        if missing:
            raise ValueError(f"Missing model features: {missing}")
        frame = frame[self.input_features].copy()
        for column in self.numeric_features:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        for column in self.categorical_features:
            frame[column] = frame[column].astype(str)
        return frame

    def predict_proba(self, data):
        frame = self._frame(data)
        probabilities = np.asarray(self.pipeline.predict_proba(frame), dtype=float)
        if probabilities.ndim != 2 or probabilities.shape[1] != 2:
            raise ValueError("XGBoost pipeline must return two-column probabilities")
        return probabilities

    def predict(self, data):
        positive = self.predict_proba(data)[:, 1]
        return (positive >= self.threshold).astype(int)


class DiceModelAdapter:
    """Adapter that feeds DiCE candidates through the selected V2 model."""

    def __init__(self, model, numeric_features, threshold):
        self.model = model
        self.feature_names = list(model.input_features)
        self.numeric_features = list(numeric_features)
        self.threshold = float(threshold)
        self.classes_ = np.array([0, 1])

    def _frame(self, data):
        if isinstance(data, pd.DataFrame):
            frame = data.copy()
        else:
            array = np.asarray(data)
            if array.ndim == 1:
                array = array.reshape(1, -1)
            frame = pd.DataFrame(array, columns=self.feature_names)

        missing = [column for column in self.feature_names if column not in frame.columns]
        if missing:
            raise ValueError(f"Missing model features: {missing}")
        frame = frame[self.feature_names].copy()
        for column in self.numeric_features:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        return frame

    def predict_proba(self, data):
        frame = self._frame(data)
        probabilities = np.asarray(self.model.predict_proba(frame), dtype=float)
        if probabilities.ndim != 2 or probabilities.shape[1] != 2:
            raise ValueError("Model must return two-column probabilities")
        return probabilities

    def predict(self, data):
        positive = self.predict_proba(data)[:, 1]
        return (positive >= self.threshold).astype(int)


def _predict_probability(model, applicant, feature_plan):
    frame = pd.DataFrame(
        [{feature: applicant.get(feature) for feature in feature_plan["inputs"]}],
        columns=feature_plan["inputs"],
    )
    for feature in feature_plan["inputs"]:
        if feature_plan["feature_types"][feature]["type"] == "numeric":
            frame[feature] = pd.to_numeric(frame[feature], errors="raise")
        else:
            frame[feature] = frame[feature].astype(str)
    probability = float(model.predict_proba(frame)[0, 1])
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise CounterfactualGenerationError(
            "Model returned an invalid probability during counterfactual validation"
        )
    return probability


def _risk_category(probability, threshold):
    if probability >= HIGH_RISK_BAND:
        return "high"
    if probability >= threshold:
        return "medium"
    return "low"


def _permitted_range_for_query(applicant, feature_plan):
    features_to_vary = []
    permitted_range = {}

    for feature in feature_plan["inputs"]:
        if feature not in feature_plan["actionable"]:
            continue
        spec = feature_plan["actionable"][feature]
        config = feature_plan["feature_types"][feature]
        original = applicant[feature]

        if config["type"] == "numeric":
            low = float(spec["min"])
            high = float(spec["max"])
            current = float(original)
            direction = spec.get("direction", "any")
            if direction == "decrease":
                if current <= low:
                    continue
                permitted_range[feature] = [low, current]
            elif direction == "increase":
                if current >= high:
                    continue
                permitted_range[feature] = [current, high]
            else:
                if low == high:
                    continue
                permitted_range[feature] = [low, high]
            features_to_vary.append(feature)
        else:
            allowed = spec.get("allowed_values")
            if allowed is None:
                allowed = feature_plan["categories"][feature]
            allowed = [
                str(value)
                for value in allowed
                if str(value) in feature_plan["categories"][feature]
            ]
            if len(allowed) <= 1:
                continue
            permitted_range[feature] = allowed
            features_to_vary.append(feature)

    return features_to_vary, permitted_range


def _build_dice_data(feature_plan, policy):
    features = {}
    type_and_precision = {}
    mad = {}

    for feature in feature_plan["inputs"]:
        config = feature_plan["feature_types"][feature]
        if config["type"] == "numeric":
            low, high = feature_plan["numeric_ranges"][feature]
            features[feature] = (low, high)
            precision = int(config.get("precision", 0))
            if config.get("dtype", "int") == "int" or precision == 0:
                type_and_precision[feature] = "int"
            else:
                type_and_precision[feature] = ["float", precision]
            if feature in policy.get("mad", {}):
                mad[feature] = policy["mad"][feature]
        else:
            features[feature] = list(feature_plan["categories"][feature])

    try:
        return dice_ml.Data(
            features=features,
            outcome_name=policy.get("outcome_name", "Default"),
            type_and_precision=type_and_precision,
            mad=mad,
            data_name="fairlend_v2_counterfactuals",
        )
    except Exception as exc:
        raise CounterfactualConfigError(
            "DiCE data interface could not be created from the counterfactual policy"
        ) from exc


def _dice_options(policy, method, threshold):
    dice_config = policy.get("dice", {})
    seed = int(dice_config.get("seed", 42))
    options = {
        "stopping_threshold": threshold,
        "desired_class": 0,
        "posthoc_sparsity_param": None,
        "verbose": False,
    }
    if method == "random":
        random_config = dice_config.get("random", {})
        options["sample_size"] = int(random_config.get("sample_size", 1000))
        options["random_seed"] = int(random_config.get("random_seed", seed))
    elif method == "genetic":
        genetic_config = dice_config.get("genetic", {})
        allowed = [
            "initialization",
            "maxiterations",
            "proximity_weight",
            "sparsity_weight",
            "diversity_weight",
            "categorical_penalty",
        ]
        for key in allowed:
            if key in genetic_config:
                options[key] = genetic_config[key]
    return seed, options


def _generate_candidates(model, applicant, feature_plan, policy, threshold, total_cfs):
    method = policy.get("dice", {}).get("method", "random")
    features_to_vary, permitted_range = _permitted_range_for_query(applicant, feature_plan)
    if not features_to_vary:
        return [], method

    data_interface = _build_dice_data(feature_plan, policy)
    numeric_features = [
        feature
        for feature in feature_plan["inputs"]
        if feature_plan["feature_types"][feature]["type"] == "numeric"
    ]
    adapter = DiceModelAdapter(model, numeric_features, threshold)
    model_interface = dice_ml.Model(model=adapter, backend="sklearn", model_type="classifier")
    seed, options = _dice_options(policy, method, threshold)
    query = pd.DataFrame(
        [{feature: applicant[feature] for feature in feature_plan["inputs"]}],
        columns=feature_plan["inputs"],
    )

    with GENERATION_LOCK:
        random.seed(seed)
        np.random.seed(seed)
        try:
            explainer = dice_ml.Dice(data_interface, model_interface, method=method)
            explanation = explainer.generate_counterfactuals(
                query,
                total_CFs=int(total_cfs),
                features_to_vary=features_to_vary,
                permitted_range=permitted_range,
                **options,
            )
        except Exception as exc:
            message = str(exc)
            if "No counterfactuals found" in message:
                return [], method
            raise CounterfactualGenerationError(
                "DiCE failed to generate counterfactuals"
            ) from exc

    if not explanation.cf_examples_list:
        return [], method
    examples = explanation.cf_examples_list[0]
    frame = examples.final_cfs_df
    if frame is None or len(frame) == 0:
        return [], method

    candidates = []
    for _, row in frame.iterrows():
        record = {}
        for feature in feature_plan["inputs"]:
            value = row[feature]
            record[feature] = value.item() if hasattr(value, "item") else value
        candidates.append(record)
    return candidates, method


def _validate_and_score_candidate(
    raw_candidate,
    original,
    original_probability,
    model,
    feature_plan,
    policy,
    threshold,
):
    inputs = feature_plan["inputs"]
    actionable = feature_plan["actionable"]
    restricted = feature_plan["restricted"]
    feature_types = feature_plan["feature_types"]

    try:
        normalized = {
            feature: _normalize_value(raw_candidate.get(feature), feature, feature_plan)
            for feature in inputs
        }
    except (TypeError, ValueError) as exc:
        return None, f"invalid_value: {exc}"

    modifications = {
        feature: normalized[feature]
        for feature in inputs
        if normalized[feature] != original[feature]
    }
    if not modifications:
        return None, "no_change"

    changed_restricted = [feature for feature in modifications if feature not in actionable]
    if changed_restricted:
        return None, f"restricted_features_changed: {changed_restricted}"

    sensitive_changed = [
        feature
        for feature in modifications
        if feature in policy.get("sensitive_attributes", [])
        or restricted.get(feature, {}).get("category") == "sensitive"
    ]
    if sensitive_changed:
        return None, f"sensitive_features_changed: {sensitive_changed}"

    candidate = dict(original)
    candidate.update(modifications)

    for feature, new_value in modifications.items():
        spec = actionable[feature]
        config = feature_types[feature]
        old_value = original[feature]
        if config["type"] == "numeric":
            low = float(spec["min"])
            high = float(spec["max"])
            if not low <= float(new_value) <= high:
                return None, f"outside_policy_bounds: {feature}"
            direction = spec.get("direction", "any")
            if direction == "decrease" and new_value >= old_value:
                return None, f"direction_invalid: {feature}"
            if direction == "increase" and new_value <= old_value:
                return None, f"direction_invalid: {feature}"
        else:
            allowed = spec.get("allowed_values")
            if allowed is None:
                allowed = feature_plan["categories"][feature]
            allowed = [str(value) for value in allowed]
            if str(new_value) not in allowed:
                return None, f"category_not_allowed: {feature}"

    revised_probability = _predict_probability(model, candidate, feature_plan)
    if revised_probability >= threshold:
        return None, "not_below_decision_threshold"
    if revised_probability >= original_probability:
        return None, "no_risk_reduction"

    margin_score = 0.0
    if threshold > 0:
        margin_score = max(0.0, (threshold - revised_probability) / threshold)
    margin_score = min(1.0, margin_score)
    feasibility_score = round(0.5 + 0.5 * margin_score, 6)

    total_weight = sum(float(spec.get("cost_weight", 0)) for spec in actionable.values()) or 1.0
    weighted_cost = 0.0
    cost_details = []
    changed_features = []
    modified_attributes = {}
    changes = []

    for feature in inputs:
        if feature not in modifications:
            continue
        new_value = modifications[feature]
        old_value = original[feature]
        spec = actionable[feature]
        config = feature_types[feature]
        weight = float(spec.get("cost_weight", 0))
        changed_features.append(feature)
        modified_attributes[feature] = new_value

        if config["type"] == "numeric":
            low = float(spec["min"])
            high = float(spec["max"])
            direction = spec.get("direction", "any")
            if direction == "decrease":
                headroom = max(float(old_value) - low, 1e-9)
            elif direction == "increase":
                headroom = max(high - float(old_value), 1e-9)
            else:
                headroom = max(high - low, 1e-9)
            utilization = min(1.0, abs(float(new_value) - float(old_value)) / headroom)
            delta = float(new_value) - float(old_value)
            percent_change = (
                round(delta / float(old_value) * 100.0, 4)
                if float(old_value) != 0
                else None
            )
            change_entry = {
                "feature": feature,
                "from": old_value,
                "to": new_value,
                "change": round(delta, 4),
                "percent_change": percent_change,
            }
        else:
            utilization = 1.0
            change_entry = {
                "feature": feature,
                "from": old_value,
                "to": new_value,
                "change": None,
                "percent_change": None,
            }

        weighted_cost += weight * utilization
        cost_details.append(
            {
                **change_entry,
                "cost_weight": weight,
                "headroom_utilization": round(utilization, 6),
            }
        )
        changes.append(change_entry)

    normalized_cost = min(1.0, weighted_cost / total_weight)
    cost_score = round(1.0 - normalized_cost, 6)

    if original_probability > 0:
        risk_reduction_score = (original_probability - revised_probability) / original_probability
    else:
        risk_reduction_score = 0.0
    risk_reduction_score = min(1.0, max(0.0, risk_reduction_score))

    weights = policy["ranking_weights"]
    total_ranking_weight = sum(
        float(weights[key]) for key in ["risk_reduction", "feasibility", "cost"]
    )
    rank_score = (
        float(weights["risk_reduction"]) * risk_reduction_score
        + float(weights["feasibility"]) * feasibility_score
        + float(weights["cost"]) * cost_score
    ) / total_ranking_weight

    risk_reduction = original_probability - revised_probability
    scenario = {
        "rank": None,
        "modified_attributes": modified_attributes,
        "changed_features": changed_features,
        "changes": changes,
        "revised_probability": revised_probability,
        "revised_risk": {
            "default_probability": revised_probability,
            "predicted_class": 0,
            "risk_category": _risk_category(revised_probability, threshold),
            "decision_threshold": threshold,
        },
        "risk_reduction": risk_reduction,
        "risk_reduction_percentage_points": round(risk_reduction * 100.0, 4),
        "risk_reduction_score": round(risk_reduction_score, 6),
        "feasibility": {
            "valid": True,
            "feasibility_score": feasibility_score,
            "checks": {
                "only_actionable_changed": True,
                "restricted_features_unchanged": True,
                "sensitive_features_unchanged": True,
                "within_policy_bounds": True,
                "direction_valid": True,
                "below_decision_threshold": True,
            },
        },
        "cost": {
            "normalized_cost": round(normalized_cost, 6),
            "cost_score": cost_score,
            "changed_feature_count": len(changed_features),
            "changed_features": changed_features,
            "details": cost_details,
        },
        "rank_score": round(rank_score, 6),
    }
    return scenario, None


def _model_file_sha256(path):
    try:
        import hashlib

        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def load_xgboost_model(model_path=None, metadata_path=None):
    model_path = _resolve_path(model_path or "models/fairlend_xgboost.joblib")
    metadata_path = _resolve_path(metadata_path or "models/model_metadata.json")
    if not model_path.exists():
        raise FileNotFoundError(f"V2 XGBoost model not found: {model_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"V2 XGBoost metadata not found: {metadata_path}")
    load_path = model_path
    compat_info = None
    compat_meta_path = ROOT / "models" / "compat" / "xgboost_compat_metadata.json"
    if model_path.name == "fairlend_xgboost.joblib" and compat_meta_path.exists():
        try:
            candidate_info = json.loads(compat_meta_path.read_text(encoding="utf-8"))
            candidate_path = _resolve_path(candidate_info["compat_artifact"])
            if candidate_path.exists() and candidate_info.get("predictions_identical_within_1e-9"):
                load_path = candidate_path
                compat_info = candidate_info
        except Exception:
            load_path = model_path
            compat_info = None
    pipeline = joblib.load(load_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if compat_info is not None:
        metadata = dict(metadata)
        metadata["sklearn_compatibility"] = {
            "loaded_from": load_path.relative_to(ROOT).as_posix(),
            "original_artifact": compat_info.get("source_artifact"),
            "original_artifact_modified": False,
            "predictions_identical_within_1e-9": True,
            "max_abs_probability_difference": compat_info.get("max_abs_probability_difference"),
        }
    model = XGBoostPipelineModel(pipeline, metadata)
    return model, metadata


def load_ebm_model(model_path=None, metadata_path=None):
    model_path = _resolve_path(model_path or "models/ebm_v2.joblib")
    metadata_path = _resolve_path(metadata_path or "models/ebm_v2_metadata.json")
    if not model_path.exists():
        raise FileNotFoundError(
            f"V2 EBM model not found: {model_path}. Run src/train_ebm.py after restoring the V2 dataset."
        )
    if not metadata_path.exists():
        raise FileNotFoundError(f"V2 EBM metadata not found: {metadata_path}")
    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    required = ["input_features", "threshold", "predict_proba"]
    for attribute in required:
        if not hasattr(model, attribute):
            raise CounterfactualConfigError(
                f"Loaded EBM artifact does not expose required attribute: {attribute}"
            )
    return model, metadata


def load_model(model_name="xgboost"):
    key = str(model_name).lower()
    if key in {"xgboost", "xgb", "v2_xgboost"}:
        return load_xgboost_model()
    if key in {"ebm", "ebm_v2", "ebm_v2_selected"}:
        return load_ebm_model()
    raise CounterfactualConfigError(
        f"Unknown V2 model '{model_name}'. Use 'xgboost' or 'ebm'."
    )


def generate_counterfactuals(
    applicant,
    num_counterfactuals=3,
    model=None,
    metadata=None,
    policy=None,
    model_name="xgboost",
):
    if isinstance(num_counterfactuals, bool) or not isinstance(num_counterfactuals, int):
        raise CounterfactualInputError("num_counterfactuals must be an integer")
    if not 3 <= num_counterfactuals <= 5:
        raise CounterfactualInputError("num_counterfactuals must be between 3 and 5")

    if model is None or metadata is None:
        loaded_model, loaded_metadata = load_model(model_name)
        model = model or loaded_model
        metadata = metadata if metadata is not None else loaded_metadata

    if policy is None:
        policy = load_policy()

    cleaned = _clean_applicant(applicant)
    feature_plan = _feature_plan(model, policy)
    original = _validate_original(cleaned, feature_plan)

    threshold = float(model.threshold)
    original_probability = _predict_probability(model, original, feature_plan)
    original_risk = {
        "default_probability": original_probability,
        "predicted_class": int(original_probability >= threshold),
        "risk_category": _risk_category(original_probability, threshold),
        "decision_threshold": threshold,
    }

    model_sha256 = metadata.get("model_sha256")
    if model_sha256 is None and metadata.get("artifact", {}).get("model_sha256"):
        model_sha256 = metadata["artifact"]["model_sha256"]
    if model_sha256 is None:
        candidate_path = (
            ROOT / "models/fairlend_xgboost.joblib"
            if isinstance(model, XGBoostPipelineModel)
            else ROOT / "models/ebm_v2.joblib"
        )
        model_sha256 = _model_file_sha256(candidate_path)
    model_version = str(
        metadata.get("model_version")
        or (f"v2-{metadata.get('model', 'xgboost').lower()}" if isinstance(model, XGBoostPipelineModel) else metadata.get("created_at", "v2-ebm"))
    )
    resolved_model_name = str(
        getattr(model, "model_name", None)
        or metadata.get("model_name")
        or metadata.get("model")
        or "FairLend V2 model"
    )
    try:
        dice_version = package_version("dice-ml")
    except Exception:
        dice_version = "unknown"

    if original_probability < threshold:
        raise CounterfactualNotApplicable(
            "Applicant is not high-risk under the stored decision threshold; "
            "counterfactual scenarios are not required."
        )

    pool_size = max(
        num_counterfactuals,
        int(policy.get("dice", {}).get("total_candidates", 5)),
    )
    candidates, method = _generate_candidates(
        model,
        original,
        feature_plan,
        policy,
        threshold,
        pool_size,
    )

    validated = []
    rejection_reasons = []
    for raw_candidate in candidates:
        scenario, reason = _validate_and_score_candidate(
            raw_candidate,
            original,
            original_probability,
            model,
            feature_plan,
            policy,
            threshold,
        )
        if scenario is not None:
            validated.append(scenario)
        elif reason:
            rejection_reasons.append(reason)

    unique = {}
    for scenario in validated:
        key = json.dumps(scenario["modified_attributes"], sort_keys=True, default=str)
        if key not in unique or scenario["rank_score"] > unique[key]["rank_score"]:
            unique[key] = scenario

    ranked = sorted(
        unique.values(),
        key=lambda item: (
            -item["rank_score"],
            item["cost"]["normalized_cost"],
            item["revised_probability"],
            json.dumps(item["modified_attributes"], sort_keys=True, default=str),
        ),
    )[:num_counterfactuals]

    for index, scenario in enumerate(ranked, start=1):
        scenario["rank"] = index

    response = {
        "status": "counterfactuals_generated" if ranked else "no_feasible_counterfactual",
        "model_name": resolved_model_name,
        "model_version": model_version,
        "model_sha256": model_sha256,
        "decision_threshold": threshold,
        "original_risk": original_risk,
        "scenario_count": len(ranked),
        "requested_scenarios": num_counterfactuals,
        "scenarios": ranked,
        "method": f"dice_{method}",
        "dice_version": dice_version,
        "policy_version": policy.get("policy_version"),
        "candidate_validation": {
            "generated_by_dice": len(candidates),
            "valid_scenarios": len(unique),
            "returned_scenarios": len(ranked),
            "rejected_scenarios": len(candidates) - len(validated),
        },
        "counterfactual_disclaimer": (
            "Counterfactual scenarios are model-based hypothetical changes. "
            "They are not loan approvals, causal claims or guaranteed outcomes."
        ),
    }
    if not ranked:
        response["message"] = (
            "No feasible counterfactual was found within the configured "
            "actionable feature bounds."
        )
        response["rejection_reasons"] = rejection_reasons[:10]
    return response
