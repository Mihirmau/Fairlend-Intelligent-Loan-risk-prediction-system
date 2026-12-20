"""Algorithmic recourse fairness assessment using the existing DiCE engine.

Measures recourse availability, availability gap, average recourse cost, cost
gap, counterfactual validity, sparsity and robustness on reproducible
stratified samples of high-risk applicants.

Transparent recourse cost and realistic financial/time constraints are defined
in configs/fairness_policy.json. Original counterfactual policy bounds are not
changed. Scenarios that exceed realistic constraints are rejected here.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from dice_engine import (
    CounterfactualError,
    generate_counterfactuals,
    load_policy as load_counterfactual_policy,
)
from fairness_engine import assign_groups, load_fairness_policy

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY_PATH = ROOT / "configs" / "fairness_policy.json"
ACTIONABLE_ORDER = [
    "Income",
    "LoanAmount",
    "CreditScore",
    "MonthsEmployed",
    "DTIRatio",
    "LoanTerm",
]


class RecourseConfigError(ValueError):
    """Raised when the recourse policy block is missing or invalid."""


def get_recourse_policy(policy: dict) -> dict:
    block = policy.get("recourse")
    if not isinstance(block, dict):
        raise RecourseConfigError("Fairness policy is missing the recourse block")
    for key in [
        "sample_per_group",
        "stratify_by",
        "random_state",
        "num_counterfactuals",
        "constraints",
        "time_constraint_months",
        "thresholds",
    ]:
        if key not in block:
            raise RecourseConfigError(f"recourse policy is missing required key: {key}")
    return block


def _feature_precision(counterfactual_policy, feature):
    config = counterfactual_policy.get("feature_types", {}).get(feature, {})
    return int(config.get("precision", 0)), config.get("dtype", "int")


def _round_feature(value, precision, dtype):
    if dtype == "int" or precision == 0:
        return int(round(float(value)))
    return round(float(value), precision)


def _clamp_feature(value, feature, counterfactual_policy):
    config = counterfactual_policy.get("feature_types", {}).get(feature, {})
    low = config.get("min")
    high = config.get("max")
    if low is not None:
        value = max(low, value)
    if high is not None:
        value = min(high, value)
    return value


def feasible_change_summary(applicant, modified_attributes, recourse_policy, counterfactual_policy=None):
    """Check a scenario against realistic financial and time constraints.

    Returns (feasible, details) where details include per-feature utilization,
    normalized recourse cost and estimated months to achieve the changes.
    """
    constraints = recourse_policy["constraints"]
    max_months = float(recourse_policy["time_constraint_months"])
    time_weight = float(recourse_policy.get("time_cost_weight", 0.25))
    total_weight = sum(float(spec.get("cost_weight", 0)) for spec in constraints.values())
    weighted_sum = 0.0
    time_months = 0.0
    details = []
    violations = []

    for feature, new_value in modified_attributes.items():
        spec = constraints.get(feature)
        if spec is None:
            violations.append(f"no_realistic_constraint_for_{feature}")
            continue
        old_value = applicant[feature]
        try:
            old_num = float(old_value)
            new_num = float(new_value)
        except (TypeError, ValueError):
            violations.append(f"non_numeric_change_{feature}")
            continue
        delta = new_num - old_num
        kind = spec["type"]
        utilization = 0.0
        if kind == "increase_ratio_cap":
            if delta < 0:
                violations.append(f"direction_invalid_{feature}")
                continue
            ratio = delta / old_num if old_num > 0 else math.inf
            abs_cap = spec.get("max_increase_abs")
            util_ratio = ratio / float(spec["max_increase_ratio"])
            util_abs = (abs(delta) / float(abs_cap)) if abs_cap else 0.0
            utilization = max(util_ratio, util_abs)
            if ratio > float(spec["max_increase_ratio"]) + 1e-9:
                violations.append(f"ratio_cap_exceeded_{feature}")
            if abs_cap is not None and abs(delta) > float(abs_cap) + 1e-9:
                violations.append(f"abs_cap_exceeded_{feature}")
        elif kind == "increase_abs_cap":
            if delta < 0:
                violations.append(f"direction_invalid_{feature}")
                continue
            utilization = abs(delta) / float(spec["max_increase"])
            if abs(delta) > float(spec["max_increase"]) + 1e-9:
                violations.append(f"abs_cap_exceeded_{feature}")
        elif kind == "decrease_ratio_cap":
            if delta > 0:
                violations.append(f"direction_invalid_{feature}")
                continue
            ratio = -delta / old_num if old_num > 0 else math.inf
            utilization = ratio / float(spec["max_decrease_ratio"])
            if ratio > float(spec["max_decrease_ratio"]) + 1e-9:
                violations.append(f"ratio_cap_exceeded_{feature}")
        elif kind == "decrease_abs_cap":
            if delta > 0:
                violations.append(f"direction_invalid_{feature}")
                continue
            utilization = -delta / float(spec["max_decrease"])
            if -delta > float(spec["max_decrease"]) + 1e-9:
                violations.append(f"abs_cap_exceeded_{feature}")
        else:
            violations.append(f"unknown_constraint_type_{kind}")
            continue
        utilization = max(0.0, min(1.0, float(utilization)))
        months = utilization * float(spec.get("time_months_at_limit", 0))
        time_months = max(time_months, months)
        weighted_sum += float(spec.get("cost_weight", 0)) * utilization
        details.append(
            {
                "feature": feature,
                "from": old_value,
                "to": new_value,
                "utilization_of_realistic_limit": round(utilization, 6),
                "estimated_months": round(months, 4),
            }
        )

    if time_months > max_months + 1e-9:
        violations.append("time_constraint_exceeded")
    denominator = total_weight + time_weight
    normalized_cost = (
        (weighted_sum + time_weight * (time_months / max_months)) / denominator
        if denominator > 0
        else None
    )
    if normalized_cost is not None:
        normalized_cost = max(0.0, min(1.0, normalized_cost))
    feasible = not violations and normalized_cost is not None
    return feasible, {
        "feasible": feasible,
        "violations": violations,
        "normalized_cost": round(normalized_cost, 6) if normalized_cost is not None else None,
        "estimated_months": round(time_months, 4),
        "changed_feature_count": len(modified_attributes),
        "details": details,
    }


def _predict_probability(model, applicant):
    frame = pd.DataFrame([{feature: applicant[feature] for feature in model.input_features}])
    for feature in getattr(model, "numeric_features", []):
        frame[feature] = pd.to_numeric(frame[feature])
    return float(model.predict_proba(frame)[0, 1])


def _predict_probabilities_batch(model, rows):
    """Batch-predict probabilities for candidate applicant dicts."""
    if not rows:
        return []
    frame = pd.DataFrame(
        [{feature: row.get(feature) for feature in model.input_features} for row in rows]
    )
    for feature in getattr(model, "numeric_features", []):
        if feature in frame.columns:
            frame[feature] = pd.to_numeric(frame[feature], errors="coerce")
    try:
        probabilities = np.asarray(model.predict_proba(frame), dtype=float)[:, 1]
    except Exception:
        return [None] * len(rows)
    return [float(p) if math.isfinite(float(p)) else None for p in probabilities]


def _max_change_for_feature(applicant, feature, recourse_policy, counterfactual_policy):
    spec = recourse_policy["constraints"].get(feature)
    if spec is None or feature not in applicant:
        return None
    old = float(applicant[feature])
    kind = spec["type"]
    if kind == "increase_ratio_cap":
        delta = old * float(spec["max_increase_ratio"])
        if spec.get("max_increase_abs") is not None:
            delta = min(delta, float(spec["max_increase_abs"]))
        new = old + delta
    elif kind == "increase_abs_cap":
        new = old + float(spec["max_increase"])
    elif kind == "decrease_ratio_cap":
        new = old - old * float(spec["max_decrease_ratio"])
    elif kind == "decrease_abs_cap":
        new = old - float(spec["max_decrease"])
    else:
        return None
    new = _clamp_feature(new, feature, counterfactual_policy)
    precision, dtype = _feature_precision(counterfactual_policy, feature)
    return _round_feature(new, precision, dtype)


def build_max_favourable_candidate(applicant, recourse_policy, counterfactual_policy):
    """Most favourable change allowed by realistic constraints for each actionable feature."""
    candidate = dict(applicant)
    for feature in ACTIONABLE_ORDER:
        new = _max_change_for_feature(applicant, feature, recourse_policy, counterfactual_policy)
        if new is not None:
            candidate[feature] = new
    return candidate


LOCAL_SEARCH_FRACTIONS = (0.25, 0.5, 0.75, 1.0)


def generate_local_constrained_candidates(applicant, recourse_policy, counterfactual_policy):
    """Deterministic within-constraint candidate changes for efficient feasible search.

    The search uses realistic constraint caps only. It never changes sensitive or
    restricted features. It supplements DiCE when the random search returns no
    realistic scenario.
    """
    maxima = {}
    features = []
    for feature in ACTIONABLE_ORDER:
        if feature not in applicant:
            continue
        new = _max_change_for_feature(applicant, feature, recourse_policy, counterfactual_policy)
        if new is None:
            continue
        old = float(applicant[feature])
        if float(new) == old:
            continue
        features.append(feature)
        maxima[feature] = (old, float(new))

    def make(changes):
        modified = {}
        for feature, fraction in changes.items():
            old, new = maxima[feature]
            precision, dtype = _feature_precision(counterfactual_policy, feature)
            value = _round_feature(old + (new - old) * fraction, precision, dtype)
            if value != old:
                modified[feature] = value
        return modified

    candidates = []
    for feature in features:
        for fraction in LOCAL_SEARCH_FRACTIONS:
            candidates.append(make({feature: fraction}))
    for index in range(len(features)):
        for other in range(index + 1, len(features)):
            for fraction in (0.5, 1.0):
                candidates.append(
                    make({features[index]: fraction, features[other]: fraction})
                )
    if len(features) > 2:
        candidates.append(make({feature: 1.0 for feature in features}))

    unique = []
    seen = set()
    for modified in candidates:
        if not modified:
            continue
        key = tuple(sorted((key, float(value)) for key, value in modified.items()))
        if key in seen:
            continue
        seen.add(key)
        unique.append(modified)
    return unique


def _changes_allowed(modified, counterfactual_policy):
    if not isinstance(modified, dict) or not modified:
        return False
    actionable = set(counterfactual_policy.get("actionable_features", {}))
    sensitive = set(counterfactual_policy.get("sensitive_attributes", []))
    changed = set(modified)
    return changed.issubset(actionable) and not (changed & sensitive)


def assess_scenario_robustness(
    model,
    applicant,
    modified_attributes,
    threshold,
    recourse_policy,
    counterfactual_policy,
):
    """Fraction of small deterministic perturbations that stay below threshold."""
    robustness = recourse_policy.get("robustness", {})
    changed_step = float(robustness.get("changed_feature_relative_step", 0.01))
    context_step = float(robustness.get("context_relative_step", 0.02))
    context_features = list(robustness.get("context_features", ["InterestRate"]))
    variants = []

    for feature, new_value in modified_attributes.items():
        config = counterfactual_policy.get("feature_types", {}).get(feature, {})
        if config.get("type") != "numeric":
            continue
        precision, dtype = _feature_precision(counterfactual_policy, feature)
        value = float(new_value)
        for sign in (1.0, -1.0):
            perturbed = _round_feature(value * (1.0 + sign * changed_step), precision, dtype)
            if dtype == "int" and perturbed == int(round(value)):
                perturbed = int(round(value)) + (1 if sign > 0 else -1)
            perturbed = _clamp_feature(perturbed, feature, counterfactual_policy)
            feasible, _ = feasible_change_summary(
                applicant,
                {**modified_attributes, feature: perturbed},
                recourse_policy,
                counterfactual_policy,
            )
            if feasible:
                candidate = dict(applicant)
                candidate.update(modified_attributes)
                candidate[feature] = perturbed
                variants.append(candidate)

    for feature in context_features:
        if feature not in applicant:
            continue
        try:
            base = float(applicant[feature])
        except (TypeError, ValueError):
            continue
        precision, dtype = _feature_precision(counterfactual_policy, feature)
        for sign in (1.0, -1.0):
            perturbed = _round_feature(base * (1.0 + sign * context_step), precision, dtype)
            if perturbed == base:
                continue
            if feature in counterfactual_policy.get("sensitive_attributes", []):
                continue
            candidate = dict(applicant)
            candidate.update(modified_attributes)
            candidate[feature] = perturbed
            variants.append(candidate)

    if not variants:
        return None, 0
    probabilities = _predict_probabilities_batch(model, variants)
    robust_count = sum(
        1 for probability in probabilities
        if probability is not None and probability < threshold
    )
    return round(robust_count / len(variants), 6), len(variants)

def evaluate_applicant_recourse(
    model,
    applicant,
    metadata,
    counterfactual_policy,
    recourse_policy,
    fairness_policy,
    num_counterfactuals=3,
):
    """Evaluate one high-risk applicant. Returns aggregate-safe record (no raw applicant data)."""
    threshold = float(model.threshold)
    result = {
        "status": "search_error",
        "available": False,
        "returned_scenarios": 0,
        "valid_scenarios": 0,
        "realistic_scenarios": 0,
        "selected_cost": None,
        "selected_changed_features": None,
        "selected_sparsity_score": None,
        "selected_estimated_months": None,
        "selected_robustness": None,
        "robustness_variants": 0,
        "selected_revised_probability": None,
        "selected_source": None,
        "local_search_candidates": 0,
        "engine_error": False,
    }
    dice_error = False
    try:
        response = generate_counterfactuals(
            applicant,
            num_counterfactuals=num_counterfactuals,
            model=model,
            metadata=metadata,
            policy=counterfactual_policy,
        )
    except Exception:
        response = None
        dice_error = True

    probe_candidate = build_max_favourable_candidate(
        applicant, recourse_policy, counterfactual_policy
    )
    probe_probability = _predict_probabilities_batch(model, [probe_candidate])[0]
    probe_feasible = probe_probability is not None and probe_probability < threshold

    dice_scenarios = []
    if isinstance(response, dict):
        dice_scenarios = response.get("scenarios", []) or []
    local_scenarios = generate_local_constrained_candidates(
        applicant, recourse_policy, counterfactual_policy
    )
    result["returned_scenarios"] = len(dice_scenarios)
    result["local_search_candidates"] = len(local_scenarios)
    result["engine_error"] = bool(dice_error)

    candidate_rows = []
    for scenario in dice_scenarios:
        modified = scenario.get("modified_attributes", {}) or {}
        if _changes_allowed(modified, counterfactual_policy):
            holder = dict(applicant)
            holder.update(modified)
            candidate_rows.append(("dice", modified, holder))
    for modified in local_scenarios:
        if _changes_allowed(modified, counterfactual_policy):
            holder = dict(applicant)
            holder.update(modified)
            candidate_rows.append(("local_constrained_search", modified, holder))

    probabilities = _predict_probabilities_batch(model, [row[2] for row in candidate_rows])
    feasible_candidates = []
    for (source, modified, _), probability in zip(candidate_rows, probabilities):
        model_valid = probability is not None and probability < threshold
        if source == "dice" and model_valid:
            result["valid_scenarios"] += 1
        realistic, summary = feasible_change_summary(
            applicant, modified, recourse_policy, counterfactual_policy
        )
        if source == "dice" and realistic:
            result["realistic_scenarios"] += 1
        if model_valid and realistic:
            feasible_candidates.append(
                {
                    "source": source,
                    "modified": modified,
                    "revised_probability": probability,
                    "cost": summary["normalized_cost"],
                    "changed_feature_count": summary["changed_feature_count"],
                    "estimated_months": summary["estimated_months"],
                }
            )

    if feasible_candidates:
        selected = min(
            feasible_candidates,
            key=lambda item: (
                item["cost"],
                item["changed_feature_count"],
                item["revised_probability"],
            ),
        )
        robustness, variant_count = assess_scenario_robustness(
            model,
            applicant,
            selected["modified"],
            threshold,
            recourse_policy,
            counterfactual_policy,
        )
        actionable_count = max(1, len(counterfactual_policy.get("actionable_features", {})))
        result.update(
            {
                "status": "available",
                "available": True,
                "selected_cost": selected["cost"],
                "selected_revised_probability": round(selected["revised_probability"], 6),
                "selected_changed_features": sorted(selected["modified"].keys()),
                "selected_changed_feature_count": selected["changed_feature_count"],
                "selected_sparsity_score": round(
                    1.0 - selected["changed_feature_count"] / actionable_count, 6
                ),
                "selected_estimated_months": selected["estimated_months"],
                "selected_robustness": robustness,
                "robustness_variants": variant_count,
                "selected_source": selected["source"],
            }
        )
        return result

    # A maximum-change bounds probe cannot prove absence for non-monotonic models.
    # Report inconclusive searches separately from unsuccessful searches.
    if probe_feasible:
        result["status"] = "search_unsuccessful"
    else:
        result["status"] = "inconclusive_search"
    return result


def select_high_risk_sample(
    test_frame,
    probabilities,
    threshold,
    model_name,
    policy,
):
    """Reproducible stratified sample of predicted-default applicants. Returns rows + labels."""
    recourse_policy = get_recourse_policy(policy)
    attribute = recourse_policy["stratify_by"]
    spec = policy["sensitive_attributes"][attribute]
    source = spec.get("source", attribute)
    groups = assign_groups(test_frame[source], spec["groups"])
    probabilities = np.asarray(probabilities, dtype=float)
    rng = np.random.default_rng(int(recourse_policy["random_state"]))
    per_group = int(recourse_policy["sample_per_group"])
    selected_indices = []
    selected_groups = []
    available_by_group = {}
    high_risk = probabilities >= float(threshold)
    for label in [group["label"] for group in spec["groups"]]:
        candidates = np.flatnonzero((groups == label).to_numpy() & high_risk)
        available_by_group[label] = int(len(candidates))
        n = min(per_group, len(candidates))
        if n <= 0:
            continue
        chosen = rng.choice(candidates, size=n, replace=False)
        selected_indices.extend(sorted(int(i) for i in chosen))
        selected_groups.extend([label] * n)
    return selected_indices, selected_groups, available_by_group


def evaluate_model_recourse_fairness(
    model_name,
    model,
    metadata,
    test_frame,
    probabilities,
    policy,
    counterfactual_policy=None,
    sample_indices=None,
    sample_groups=None,
) -> dict:
    """Run recourse fairness assessment for one model on a stratified high-risk sample."""
    recourse_policy = get_recourse_policy(policy)
    cf_policy = counterfactual_policy or load_counterfactual_policy()
    threshold = float(model.threshold)
    num_counterfactuals = int(recourse_policy["num_counterfactuals"])

    if sample_indices is None or sample_groups is None:
        sample_indices, sample_groups, available_by_group = select_high_risk_sample(
            test_frame,
            probabilities,
            threshold,
            model_name,
            policy,
        )
    else:
        available_by_group = {}

    records = []
    for index, group_label in zip(sample_indices, sample_groups):
        row = test_frame.iloc[int(index)]
        applicant = {}
        for feature in model.input_features:
            value = row[feature]
            if hasattr(value, "item"):
                value = value.item()
            applicant[feature] = value
        outcome = evaluate_applicant_recourse(
            model,
            applicant,
            metadata,
            cf_policy,
            recourse_policy,
            policy,
            num_counterfactuals=num_counterfactuals,
        )
        outcome["group"] = group_label
        records.append(outcome)

    thresholds_cfg = recourse_policy["thresholds"]
    min_group = int(recourse_policy.get("min_group_sample_size", 3))
    group_labels = sorted({record["group"] for record in records})
    groups_out = {}
    warnings = []
    for label in group_labels:
        rows = [record for record in records if record["group"] == label]
        n = len(rows)
        available = [row for row in rows if row["available"]]
        costs = [row["selected_cost"] for row in available if row["selected_cost"] is not None]
        robustness_values = [
            row["selected_robustness"]
            for row in available
            if row["selected_robustness"] is not None
        ]
        returned = sum(row["returned_scenarios"] for row in rows)
        valid = sum(row["valid_scenarios"] for row in rows)
        statuses = {}
        for row in rows:
            statuses[row["status"]] = statuses.get(row["status"], 0) + 1
        groups_out[label] = {
            "sample_size": n,
            "available_count": len(available),
            "availability_rate": round(len(available) / n, 6) if n else None,
            "average_recourse_cost": round(float(np.mean(costs)), 6) if costs else None,
            "counterfactual_validity": round(valid / returned, 6) if returned else None,
            "mean_changed_features": (
                round(float(np.mean([row["selected_changed_feature_count"] for row in available])), 4)
                if available
                else None
            ),
            "mean_sparsity_score": (
                round(float(np.mean([row["selected_sparsity_score"] for row in available])), 6)
                if available
                else None
            ),
            "mean_robustness": (
                round(float(np.mean(robustness_values)), 6) if robustness_values else None
            ),
            "status_counts": statuses,
            "insufficient_data": n < min_group,
        }
        if n == 0:
            warnings.append(
                {
                    "type": "empty_group",
                    "group": label,
                    "message": f"No high-risk applicants were sampled for group '{label}'.",
                }
            )
        elif n < min_group:
            warnings.append(
                {
                    "type": "insufficient_data",
                    "group": label,
                    "sample_size": n,
                    "min_group_sample_size": min_group,
                    "message": f"Group '{label}' has {n} sampled applicants, below min_group_sample_size {min_group}.",
                }
            )

    usable_groups = [label for label in group_labels if not groups_out[label]["insufficient_data"]]
    availability_rates = {
        label: groups_out[label]["availability_rate"]
        for label in usable_groups
        if groups_out[label]["availability_rate"] is not None
    }
    cost_rates = {
        label: groups_out[label]["average_recourse_cost"]
        for label in usable_groups
        if groups_out[label]["average_recourse_cost"] is not None
    }
    availability_gap = (
        float(max(availability_rates.values()) - min(availability_rates.values()))
        if len(availability_rates) >= 2
        else None
    )
    cost_gap = (
        float(max(cost_rates.values()) - min(cost_rates.values()))
        if len(cost_rates) >= 2
        else None
    )

    overall_available = [record for record in records if record["available"]]
    overall_costs = [r["selected_cost"] for r in overall_available if r["selected_cost"] is not None]
    overall_robust = [
        r["selected_robustness"] for r in overall_available if r["selected_robustness"] is not None
    ]
    total_returned = sum(record["returned_scenarios"] for record in records)
    total_valid = sum(record["valid_scenarios"] for record in records)
    status_counts = {}
    for record in records:
        status_counts[record["status"]] = status_counts.get(record["status"], 0) + 1

    overall = {
        "sampled_applicants": len(records),
        "available_count": len(overall_available),
        "availability_rate": round(len(overall_available) / len(records), 6) if records else None,
        "average_recourse_cost": round(float(np.mean(overall_costs)), 6) if overall_costs else None,
        "counterfactual_validity": round(total_valid / total_returned, 6) if total_returned else None,
        "returned_scenarios": total_returned,
        "valid_scenarios": total_valid,
        "mean_changed_features": (
            round(
                float(
                    np.mean(
                        [r["selected_changed_feature_count"] for r in overall_available]
                    )
                ),
                4,
            )
            if overall_available
            else None
        ),
        "mean_sparsity_score": (
            round(
                float(np.mean([r["selected_sparsity_score"] for r in overall_available])),
                6,
            )
            if overall_available
            else None
        ),
        "mean_robustness": (
            round(float(np.mean(overall_robust)), 6) if overall_robust else None
        ),
        "mean_estimated_months": (
            round(
                float(np.mean([r["selected_estimated_months"] for r in overall_available])),
                4,
            )
            if overall_available
            else None
        ),
        "status_counts": status_counts,
        "selected_source_counts": {
            source: sum(1 for r in overall_available if r.get("selected_source") == source)
            for source in sorted({r.get("selected_source") for r in overall_available if r.get("selected_source")})
        },
    }

    flags = []
    if availability_gap is not None and availability_gap > thresholds_cfg["availability_gap_max"]:
        flags.append(
            {
                "metric": "availability_gap",
                "value": availability_gap,
                "threshold": thresholds_cfg["availability_gap_max"],
                "severity": "review",
                "message": (
                    f"{model_name}: recourse availability gap = {availability_gap:.4f} "
                    f"breaches policy threshold {thresholds_cfg['availability_gap_max']}."
                ),
            }
        )
    if cost_gap is not None and cost_gap > thresholds_cfg["average_cost_gap_max"]:
        flags.append(
            {
                "metric": "average_cost_gap",
                "value": cost_gap,
                "threshold": thresholds_cfg["average_cost_gap_max"],
                "severity": "review",
                "message": (
                    f"{model_name}: average recourse cost gap = {cost_gap:.4f} "
                    f"breaches policy threshold {thresholds_cfg['average_cost_gap_max']}."
                ),
            }
        )
    robustness_min = thresholds_cfg.get("robustness_min")
    if (
        robustness_min is not None
        and overall["mean_robustness"] is not None
        and overall["mean_robustness"] < robustness_min
    ):
        flags.append(
            {
                "metric": "mean_robustness",
                "value": overall["mean_robustness"],
                "threshold": robustness_min,
                "severity": "review",
                "message": (
                    f"{model_name}: mean counterfactual robustness = {overall['mean_robustness']:.4f} "
                    f"is below policy threshold {robustness_min}."
                ),
            }
        )

    return {
        "model": model_name,
        "decision_threshold": threshold,
        "strategy": {
            "sample": "reproducible stratified sample of predicted-default applicants",
            "stratify_by": recourse_policy["stratify_by"],
            "sample_per_group": int(recourse_policy["sample_per_group"]),
            "random_state": int(recourse_policy["random_state"]),
            "num_counterfactuals": num_counterfactuals,
            "search_method": "DiCE random search plus batched local constrained search",
            "high_risk_available_by_group": available_by_group,
            "cost_function": (
                "Normalized recourse cost = sum(cost_weight_i * utilization_i) + "
                "time_cost_weight * (estimated_months / time_constraint_months), divided by "
                "sum(cost_weight) + time_cost_weight. utilization_i is the change divided by the "
                "realistic change limit for that feature. estimated_months is the maximum "
                "estimated time across changed features."
            ),
            "constraints": recourse_policy["constraints"],
            "time_constraint_months": recourse_policy["time_constraint_months"],
            "robustness_definition": recourse_policy.get("robustness", {}).get("description"),
        },
        "overall": overall,
        "groups": groups_out,
        "availability_gap": availability_gap,
        "average_cost_gap": cost_gap,
        "warnings": warnings,
        "flags": flags,
        "recourse_disparity_detected": bool(flags),
        "search_method": (
            "DiCE random search plus a deterministic batched local search within the "
            "realistic financial and time constraints. The lowest-cost valid realistic "
            "scenario is selected. Sensitive and restricted features never change."
        ),
        "search_status_definitions": {
            "available": "At least one scenario (DiCE or local constrained search) is model-valid and meets all realistic constraints.",
            "search_unsuccessful": "No feasible scenario was found, but the maximum favourable realistic candidate lowers risk below the threshold. The search did not find it; absence is not proven.",
            "inconclusive_search": "No feasible scenario was found and the maximum favourable realistic candidate did not lower risk. Because models can be non-monotonic, this probe cannot prove that no feasible combination exists. Reported separately; no proven_absence status is assigned.",
            "search_error": "The counterfactual engine raised an error and no feasible scenario was found. Absence is not proven.",
        },
        "proven_absence_policy": "No applicant is labelled proven_absence from a maximum-change bounds probe. Non-monotonic models require an exhaustive search to prove absence.",
        "limitations": [
            "A maximum-change bounds probe cannot establish impossibility for non-monotonic models. Unsuccessful searches are reported as search_unsuccessful or inconclusive_search, not proven absence.",
            "Recourse cost is a transparent normalized proxy, not a monetary estimate.",
            "Sampled high-risk applicants are stratified by Age; rates are descriptive for the sampled applicants.",
            "The local constrained search explores single-feature, pair and all-maximum changes. More complex feasible combinations can exist.",
        ],
    }
