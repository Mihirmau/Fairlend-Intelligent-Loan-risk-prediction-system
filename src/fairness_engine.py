"""Advanced fairness assessment for FairLend V2 models.

Uses Fairlearn MetricFrame for group metrics. The favourable outcome is
predicted non-default (lending decision favourable to the applicant).
All thresholds come from configs/fairness_policy.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from fairlearn.metrics import MetricFrame, selection_rate
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY_PATH = ROOT / "configs" / "fairness_policy.json"

REQUIRED_POLICY_KEYS = [
    "sensitive_attributes",
    "min_group_size",
    "confidence_level",
    "bootstrap_samples",
    "random_state",
    "thresholds",
]
REQUIRED_THRESHOLDS = [
    "demographic_parity_difference_max",
    "disparate_impact_ratio_min",
    "disparate_impact_ratio_max",
    "equal_opportunity_difference_max",
    "equalized_odds_difference_max",
    "calibration_bias_gap_max",
    "max_group_calibration_error_max",
]


class FairnessConfigError(ValueError):
    """Raised when the fairness policy is missing or invalid."""


def load_fairness_policy(path=None) -> dict:
    resolved = Path(path) if path is not None else DEFAULT_POLICY_PATH
    try:
        policy = json.loads(resolved.read_text(encoding="utf-8"))
    except OSError as exc:
        raise FairnessConfigError(f"Fairness policy could not be read: {resolved}") from exc
    except json.JSONDecodeError as exc:
        raise FairnessConfigError(f"Fairness policy is not valid JSON: {resolved}") from exc
    return validate_fairness_policy(policy)


def validate_fairness_policy(policy: dict) -> dict:
    if not isinstance(policy, dict):
        raise FairnessConfigError("Fairness policy must be a JSON object")
    for key in REQUIRED_POLICY_KEYS:
        if key not in policy:
            raise FairnessConfigError(f"Fairness policy is missing required key: {key}")
    if not isinstance(policy["sensitive_attributes"], dict) or not policy["sensitive_attributes"]:
        raise FairnessConfigError("sensitive_attributes must be a non-empty object")
    for name, spec in policy["sensitive_attributes"].items():
        groups = spec.get("groups") if isinstance(spec, dict) else None
        if not isinstance(groups, list) or not groups:
            raise FairnessConfigError(f"Sensitive attribute '{name}' needs groups")
        labels = set()
        for group in groups:
            label = group.get("label")
            low, high = group.get("min"), group.get("max")
            if not label or label in labels:
                raise FairnessConfigError(f"Attribute '{name}' has missing or duplicate group labels")
            labels.add(label)
            if low is None or (high is not None and low > high):
                raise FairnessConfigError(f"Group '{label}' on '{name}' has an invalid range")
    if int(policy["min_group_size"]) < 1:
        raise FairnessConfigError("min_group_size must be at least 1")
    if not 0.0 < float(policy["confidence_level"]) < 1.0:
        raise FairnessConfigError("confidence_level must be between 0 and 1")
    if int(policy["bootstrap_samples"]) < 1:
        raise FairnessConfigError("bootstrap_samples must be at least 1")
    thresholds = policy["thresholds"]
    if not isinstance(thresholds, dict):
        raise FairnessConfigError("thresholds must be an object")
    for key in REQUIRED_THRESHOLDS:
        value = thresholds.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise FairnessConfigError(f"thresholds.{key} must be a finite number")
    if policy["favourable_outcome"] != "non_default":
        raise FairnessConfigError("favourable_outcome must be 'non_default'")
    return policy


def assign_groups(values, groups_spec) -> pd.Series:
    """Map raw values to configured labels. Unmatched values become 'unclassified'."""
    series = pd.to_numeric(pd.Series(values), errors="coerce")
    labels = pd.Series(["unclassified"] * len(series), dtype=object)
    for group in groups_spec:
        low = group["min"]
        high = group["max"]
        if high is None:
            mask = series >= low
        else:
            mask = (series >= low) & (series <= high)
        labels[mask] = group["label"]
    return labels


def _safe_ratio(numerator, denominator):
    if denominator is None or denominator == 0:
        return None
    value = numerator / denominator
    return float(value)


def _insufficient(group_metrics, min_size):
    if group_metrics is None:
        return True
    size = group_metrics.get("sample_size")
    return size is None or size < min_size


def compute_fairness_metrics(
    y_true,
    probabilities,
    groups,
    attribute_name,
    policy,
) -> dict:
    """Compute fairness metrics for one model and one sensitive attribute.

    Favourable outcome: predicted non-default (pred=0) and true non-default (y=0).
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    threshold_default = None
    group_series = pd.Series(groups).astype(str).reset_index(drop=True)
    if len(group_series) != len(y) or len(p) != len(y):
        raise ValueError("Groups, probabilities and labels must have the same length")
    if not np.all(np.isfinite(p)):
        raise ValueError("Probabilities must be finite")

    if "decision_threshold" in policy:
        threshold_default = float(policy["decision_threshold"])
    else:
        threshold_default = 0.5
    predicted_default = (p >= threshold_default).astype(int)

    # Favourable labels: 1 when the model predicts non-default / true non-default.
    y_fav = 1 - y
    pred_fav = 1 - predicted_default

    metric_frame = MetricFrame(
        metrics={
            "selection_rate": selection_rate,
            "true_positive_rate": lambda yt, yp: _safe_tpr(yt, yp),
            "false_positive_rate": lambda yt, yp: _safe_fpr(yt, yp),
            "accuracy": accuracy_score,
        },
        y_true=y_fav,
        y_pred=pred_fav,
        sensitive_features=group_series,
    )

    group_labels = sorted(group_series.unique().tolist())
    min_size = int(policy["min_group_size"])
    groups_out = {}
    warnings = []
    for label in group_labels:
        mask = (group_series == label).to_numpy()
        n = int(mask.sum())
        y_g = y[mask]
        p_g = p[mask]
        pred_g = predicted_default[mask]
        observed_default = float(y_g.mean()) if n else None
        mean_predicted_default = float(p_g.mean()) if n else None
        calibration_error = (
            abs(mean_predicted_default - observed_default)
            if n and observed_default is not None and mean_predicted_default is not None
            else None
        )
        bias = (
            mean_predicted_default - observed_default
            if n and observed_default is not None and mean_predicted_default is not None
            else None
        )
        metrics_row = {}
        try:
            metrics_row = metric_frame.by_group.loc[label].to_dict()
        except KeyError:
            metrics_row = {}
        tpr_value = _safe_tpr(y_fav[mask], pred_fav[mask]) if n else None
        fpr_value = _safe_fpr(y_fav[mask], pred_fav[mask]) if n else None
        entry = {
            "label": label,
            "sample_size": n,
            "observed_default_rate": observed_default,
            "observed_favourable_rate": float(y_fav[mask].mean()) if n else None,
            "mean_predicted_default_probability": mean_predicted_default,
            "predicted_favourable_rate": float(pred_fav[mask].mean()) if n else None,
            "selection_rate_favourable": float(pred_fav[mask].mean()) if n else None,
            "true_positive_rate_favourable": _none_if_nan(tpr_value),
            "false_positive_rate_favourable": _none_if_nan(fpr_value),
            "accuracy": float(metrics_row.get("accuracy")) if metrics_row.get("accuracy") is not None else None,
            "calibration_error": calibration_error,
            "calibration_bias_predicted_minus_observed": bias,
            "insufficient_data": n < min_size,
        }
        groups_out[label] = entry
        if n < min_size:
            warnings.append(
                {
                    "type": "insufficient_data",
                    "attribute": attribute_name,
                    "group": label,
                    "sample_size": n,
                    "min_group_size": min_size,
                    "message": f"Group '{label}' has {n} rows, below min_group_size {min_size}. Metrics are not reliable.",
                }
            )
        elif y_g.min() == y_g.max():
            warnings.append(
                {
                    "type": "single_class_group",
                    "attribute": attribute_name,
                    "group": label,
                    "sample_size": n,
                    "message": f"Group '{label}' has only one true class; TPR/FPR are undefined.",
                }
            )

    # Only groups with enough data take part in disparity metrics.
    usable = [label for label in group_labels if not groups_out[label]["insufficient_data"]]
    if len(usable) < 2:
        warnings.append(
            {
                "type": "insufficient_groups",
                "attribute": attribute_name,
                "message": "Fewer than two groups meet min_group_size; disparity metrics are unavailable.",
            }
        )

    def _values(metric):
        return {label: groups_out[label][metric] for label in usable if groups_out[label][metric] is not None}

    selection = _values("selection_rate_favourable")
    tpr = _values("true_positive_rate_favourable")
    fpr = _values("false_positive_rate_favourable")
    bias_values = _values("calibration_bias_predicted_minus_observed")
    cal_errors = _values("calibration_error")

    dp_difference = (
        float(max(selection.values()) - min(selection.values())) if len(selection) >= 2 else None
    )
    if len(selection) >= 2 and max(selection.values()) > 0:
        di_ratio = float(min(selection.values()) / max(selection.values()))
    else:
        di_ratio = None
    eo_difference = float(max(tpr.values()) - min(tpr.values())) if len(tpr) >= 2 else None
    eq_odds_difference = (
        float(
            max(
                max(tpr.values()) - min(tpr.values()),
                max(fpr.values()) - min(fpr.values()),
            )
        )
        if len(tpr) >= 2 and len(fpr) >= 2
        else None
    )
    calibration_bias_gap = (
        float(max(bias_values.values()) - min(bias_values.values()))
        if len(bias_values) >= 2
        else None
    )
    max_group_calibration_error = (
        float(max(cal_errors.values())) if cal_errors else None
    )

    result = {
        "attribute": attribute_name,
        "favourable_outcome": "non_default (predicted class 0, true class 0)",
        "decision_threshold": threshold_default,
        "groups": groups_out,
        "warnings": warnings,
        "metrics": {
            "demographic_parity_difference": dp_difference,
            "disparate_impact_ratio": di_ratio,
            "equal_opportunity_difference": eo_difference,
            "equalized_odds_difference": eq_odds_difference,
            "calibration_bias_gap": calibration_bias_gap,
            "max_group_calibration_error": max_group_calibration_error,
        },
        "confidence_intervals": {},
    }

    ci = bootstrap_confidence_intervals(
        y_true=y,
        probabilities=p,
        groups=group_series.to_numpy(),
        labels=usable,
        threshold=threshold_default,
        policy=policy,
    )
    result["confidence_intervals"] = ci
    result["flags"] = flag_disparities(result["metrics"], policy, attribute_name)
    return result


def _none_if_nan(value):
    if value is None:
        return None
    try:
        if math.isnan(float(value)):
            return None
    except (TypeError, ValueError):
        return value
    return value


def _safe_tpr(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    positives = (y_true == 1)
    if positives.sum() == 0:
        return np.nan
    return float((y_pred[positives] == 1).mean())


def _safe_fpr(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    negatives = (y_true == 0)
    if negatives.sum() == 0:
        return np.nan
    return float((y_pred[negatives] == 1).mean())


def _metrics_from_confusion(y, pred_default, p, mask, threshold):
    y_g = y[mask]
    pred_g = pred_default[mask]
    p_g = p[mask]
    n = len(y_g)
    if n == 0:
        return None
    # Favourable labels: 1 - default
    y_fav = 1 - y_g
    pred_fav = 1 - pred_g
    selection = float(pred_fav.mean())
    pos = y_fav == 1
    neg = y_fav == 0
    tpr = float(pred_fav[pos].mean()) if pos.any() else np.nan
    fpr = float(pred_fav[neg].mean()) if neg.any() else np.nan
    observed_default = float(y_g.mean())
    mean_pred_default = float(p_g.mean())
    bias = mean_pred_default - observed_default
    cal_error = abs(bias)
    return {
        "selection": selection,
        "tpr": tpr,
        "fpr": fpr,
        "bias": bias,
        "cal_error": cal_error,
    }


def bootstrap_confidence_intervals(
    y_true,
    probabilities,
    groups,
    labels,
    threshold,
    policy,
):
    """Stratified percentile bootstrap per group and for disparity metrics."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    pred = (p >= threshold).astype(int)
    groups = np.asarray(groups).astype(str)
    n_boot = int(policy["bootstrap_samples"])
    alpha = 1.0 - float(policy["confidence_level"])
    rng = np.random.default_rng(int(policy["random_state"]))
    low_q, high_q = 100 * alpha / 2.0, 100 * (1.0 - alpha / 2.0)

    masks = {label: (groups == label) for label in labels}
    per_group = {label: {"selection": [], "tpr": [], "fpr": [], "bias": [], "cal_error": []} for label in labels}
    aggregate = {
        "demographic_parity_difference": [],
        "disparate_impact_ratio": [],
        "equal_opportunity_difference": [],
        "equalized_odds_difference": [],
        "calibration_bias_gap": [],
        "max_group_calibration_error": [],
    }

    def _pct(values):
        clean = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
        if not clean:
            return None
        return [float(np.nanpercentile(clean, low_q)), float(np.nanpercentile(clean, high_q))]

    for _ in range(n_boot):
        sampled = {}
        for label in labels:
            idx = np.flatnonzero(masks[label])
            if len(idx) == 0:
                continue
            draw = rng.choice(idx, size=len(idx), replace=True)
            values = _metrics_from_confusion(y, pred, p, draw, threshold)
            if values is None:
                continue
            sampled[label] = values
            for key in per_group[label]:
                per_group[label][key].append(values[key])
        if len(sampled) < 2:
            continue
        selection_values = [sampled[k]["selection"] for k in sampled]
        tpr_values = [sampled[k]["tpr"] for k in sampled if not math.isnan(sampled[k]["tpr"])]
        fpr_values = [sampled[k]["fpr"] for k in sampled if not math.isnan(sampled[k]["fpr"])]
        bias_values = [sampled[k]["bias"] for k in sampled]
        cal_values = [sampled[k]["cal_error"] for k in sampled]
        if selection_values:
            dp = max(selection_values) - min(selection_values)
            aggregate["demographic_parity_difference"].append(dp)
            if max(selection_values) > 0:
                aggregate["disparate_impact_ratio"].append(min(selection_values) / max(selection_values))
        if len(tpr_values) >= 2:
            aggregate["equal_opportunity_difference"].append(max(tpr_values) - min(tpr_values))
        if len(tpr_values) >= 2 and len(fpr_values) >= 2:
            aggregate["equalized_odds_difference"].append(
                max(max(tpr_values) - min(tpr_values), max(fpr_values) - min(fpr_values))
            )
        aggregate["calibration_bias_gap"].append(max(bias_values) - min(bias_values))
        aggregate["max_group_calibration_error"].append(max(cal_values))

    group_ci = {}
    for label in labels:
        group_ci[label] = {
            "selection_rate_favourable": _pct(per_group[label]["selection"]),
            "true_positive_rate_favourable": _pct(per_group[label]["tpr"]),
            "false_positive_rate_favourable": _pct(per_group[label]["fpr"]),
            "calibration_bias_predicted_minus_observed": _pct(per_group[label]["bias"]),
            "calibration_error": _pct(per_group[label]["cal_error"]),
        }
    aggregate_ci = {key: _pct(values) for key, values in aggregate.items()}
    return {
        "method": "stratified percentile bootstrap",
        "bootstrap_samples": n_boot,
        "confidence_level": float(policy["confidence_level"]),
        "random_state": int(policy["random_state"]),
        "aggregate": aggregate_ci,
        "groups": group_ci,
    }


def flag_disparities(metrics: dict, policy: dict, attribute: str) -> list:
    thresholds = policy["thresholds"]
    flags = []

    def add(metric, value, threshold_key, threshold_value, kind):
        flags.append(
            {
                "attribute": attribute,
                "metric": metric,
                "value": value,
                "threshold": threshold_value,
                "direction": kind,
                "threshold_key": threshold_key,
                "severity": "review",
                "message": f"{attribute}: {metric} = {value:.4f} breaches policy threshold {threshold_value}.",
            }
        )

    dp = metrics.get("demographic_parity_difference")
    limit = thresholds["demographic_parity_difference_max"]
    if dp is not None and dp > limit:
        add("demographic_parity_difference", dp, "demographic_parity_difference_max", limit, "above_max")

    di = metrics.get("disparate_impact_ratio")
    low_limit = thresholds["disparate_impact_ratio_min"]
    high_limit = thresholds["disparate_impact_ratio_max"]
    if di is not None and (di < low_limit or di > high_limit):
        add("disparate_impact_ratio", di, "disparate_impact_ratio_min", low_limit, "outside_range")

    eo = metrics.get("equal_opportunity_difference")
    limit = thresholds["equal_opportunity_difference_max"]
    if eo is not None and eo > limit:
        add("equal_opportunity_difference", eo, "equal_opportunity_difference_max", limit, "above_max")

    eq = metrics.get("equalized_odds_difference")
    limit = thresholds["equalized_odds_difference_max"]
    if eq is not None and eq > limit:
        add("equalized_odds_difference", eq, "equalized_odds_difference_max", limit, "above_max")

    bias_gap = metrics.get("calibration_bias_gap")
    limit = thresholds["calibration_bias_gap_max"]
    if bias_gap is not None and bias_gap > limit:
        add("calibration_bias_gap", bias_gap, "calibration_bias_gap_max", limit, "above_max")

    cal_err = metrics.get("max_group_calibration_error")
    limit = thresholds["max_group_calibration_error_max"]
    if cal_err is not None and cal_err > limit:
        add("max_group_calibration_error", cal_err, "max_group_calibration_error_max", limit, "above_max")
    return flags


def assess_model_fairness(
    model_name: str,
    y_true,
    probabilities: float,
    test_frame: pd.DataFrame,
    threshold: float,
    policy: dict,
) -> dict:
    """Evaluate one model on every configured sensitive attribute."""
    attributes = {}
    all_flags = []
    all_warnings = []
    for attribute, spec in policy["sensitive_attributes"].items():
        source = spec.get("source", attribute)
        if source not in test_frame.columns:
            all_warnings.append(
                {
                    "type": "attribute_unavailable",
                    "attribute": attribute,
                    "message": f"Attribute '{source}' is not in the dataset. No values were fabricated.",
                }
            )
            continue
        groups = assign_groups(test_frame[source], spec["groups"])
        local_policy = dict(policy)
        local_policy["decision_threshold"] = float(threshold)
        result = compute_fairness_metrics(
            y_true, probabilities, groups, attribute, local_policy
        )
        attributes[attribute] = result
        all_flags.extend(result.get("flags", []))
        all_warnings.extend(result.get("warnings", []))
    return {
        "model": model_name,
        "decision_threshold": float(threshold),
        "favourable_outcome": "non_default",
        "attributes": attributes,
        "flags": all_flags,
        "warnings": all_warnings,
        "disparity_detected": bool(all_flags),
    }
