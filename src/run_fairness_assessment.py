"""Run the full FairLend V2 Responsible AI and fairness assessment.

Outputs:
  reports/fairness/fairness_assessment.json   (full backend/frontend/Gemini structured output)
  reports/fairness/fairness_summary.json      (compact dashboard summary)
  reports/fairness/recourse_fairness.json
  reports/fairness/age_sensitivity.json
  reports/fairness/charts/*.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from age_sensitivity import load_age_excluded_models  # noqa: E402
from dice_engine import load_model  # noqa: E402
from ebm_model import evaluate_predictions  # noqa: E402
from ebm_pipeline import timestamp, write_json  # noqa: E402
from fairness_engine import (  # noqa: E402
    assess_model_fairness,
    load_fairness_policy,
)
from recourse_fairness import evaluate_model_recourse_fairness  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "fairness"
CHART_DIR = REPORT_DIR / "charts"

MODEL_LABELS = {
    "xgboost": "V2 XGBoost",
    "ebm": "V2 EBM",
    "age_excluded_xgboost": "Age-excluded XGBoost",
    "age_excluded_ebm": "Age-excluded EBM",
}


def _predict(model, test_frame):
    return np.asarray(model.predict_proba(test_frame[model.input_features])[:, 1], dtype=float)


def _load_all_models():
    models = {}
    xgb_model, xgb_meta = load_model("xgboost")
    ebm_model, ebm_meta = load_model("ebm")
    models["xgboost"] = (xgb_model, xgb_meta)
    models["ebm"] = (ebm_model, ebm_meta)
    experimental = load_age_excluded_models()
    models["age_excluded_xgboost"] = experimental["age_excluded_xgboost"]
    models["age_excluded_ebm"] = experimental["age_excluded_ebm"]
    return models


def _chart_fairness_by_group(fairness_by_model, attribute, filename):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for axis, (model_key, result) in zip(axes, fairness_by_model.items()):
        attr = result["attributes"].get(attribute)
        if not attr:
            axis.set_visible(False)
            continue
        labels = list(attr["groups"].keys())
        values = [attr["groups"][label].get("selection_rate_favourable") for label in labels]
        values = [0.0 if v is None else v for v in values]
        colors = ["#2E86AB" if not attr["groups"][label]["insufficient_data"] else "#B0B0B0" for label in labels]
        axis.bar(labels, values, color=colors)
        axis.set_title(f"{MODEL_LABELS.get(model_key, model_key)}: {attribute}")
        axis.set_ylabel("Predicted non-default rate (favourable)")
        axis.set_xticks(range(len(labels)))
        axis.set_xticklabels(labels, rotation=25, ha="right")
        axis.set_ylim(0, 1)
        dp = attr["metrics"].get("demographic_parity_difference")
        di = attr["metrics"].get("disparate_impact_ratio")
        axis.text(
            0.02,
            0.96,
            f"DP diff={dp:.3f}\nDI ratio={di:.3f}" if dp is not None and di is not None else "insufficient data",
            transform=axis.transAxes,
            va="top",
            fontsize=9,
        )
    fig.suptitle(f"Fairness by {attribute} group (favourable outcome = predicted non-default)")
    fig.tight_layout()
    fig.savefig(CHART_DIR / filename, dpi=120)
    plt.close(fig)


def _chart_disparity_summary(fairness_by_model, thresholds, filename):
    metrics = [
        ("demographic_parity_difference", "DP difference", thresholds["demographic_parity_difference_max"]),
        ("equal_opportunity_difference", "EO opportunity difference", thresholds["equal_opportunity_difference_max"]),
        ("equalized_odds_difference", "Equalized odds difference", thresholds["equalized_odds_difference_max"]),
    ]
    attributes = ["Age", "Income"]
    fig, axes = plt.subplots(len(attributes), 1, figsize=(10, 7), sharex=True)
    if len(attributes) == 1:
        axes = [axes]
    x = np.arange(len(metrics))
    width = 0.8 / max(1, len(fairness_by_model))
    for axis, attribute in zip(axes, attributes):
        for idx, (model_key, result) in enumerate(fairness_by_model.items()):
            attr = result["attributes"].get(attribute)
            if not attr:
                continue
            values = [attr["metrics"].get(metric) or 0.0 for metric, _, _ in metrics]
            axis.bar(x + idx * width - 0.4 + width / 2, values, width, label=MODEL_LABELS.get(model_key, model_key))
        for pos, (_, _, limit) in enumerate(metrics):
            axis.hlines(limit, pos - 0.45, pos + 0.45, colors="#C0392B", linestyles="--", linewidth=1.2)
        axis.set_xticks(x)
        axis.set_xticklabels([label for _, label, _ in metrics])
        axis.set_ylabel("Difference")
        axis.set_title(f"{attribute} disparity metrics (red dashed = policy threshold)")
        axis.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(CHART_DIR / filename, dpi=120)
    plt.close(fig)


def _chart_recourse(recourse_by_model, filename):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for model_key, result in recourse_by_model.items():
        labels = list(result["groups"].keys())
        availability = [result["groups"][label]["availability_rate"] or 0.0 for label in labels]
        costs = [result["groups"][label]["average_recourse_cost"] for label in labels]
        x = np.arange(len(labels))
        offset = -0.18 if model_key == "xgboost" else 0.18
        axes[0].bar(x + offset, availability, width=0.35, label=MODEL_LABELS.get(model_key, model_key))
        cost_values = [np.nan if value is None else value for value in costs]
        axes[1].bar(x + offset, cost_values, width=0.35, label=MODEL_LABELS.get(model_key, model_key))
    for axis, title, ylabel in [
        (axes[0], "Recourse availability by Age group", "Availability rate"),
        (axes[1], "Average recourse cost by Age group", "Normalized cost"),
    ]:
        labels = list(next(iter(recourse_by_model.values()))["groups"].keys())
        axis.set_xticks(range(len(labels)))
        axis.set_xticklabels(labels, rotation=20, ha="right")
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CHART_DIR / filename, dpi=120)
    plt.close(fig)


def _chart_age_sensitivity(age_payload, filename):
    metric_keys = ["roc_auc", "pr_auc", "f1", "balanced_accuracy"]
    model_keys = ["xgboost", "age_excluded_xgboost", "ebm", "age_excluded_ebm"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(metric_keys))
    width = 0.8 / len(model_keys)
    for idx, key in enumerate(model_keys):
        metrics = age_payload["models"][key]["metrics"]
        axes[0].bar(x + idx * width - 0.4 + width / 2, [metrics[m] for m in metric_keys], width, label=MODEL_LABELS[key])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metric_keys)
    axes[0].set_title("Predictive performance (same held-out test set)")
    axes[0].legend(fontsize=8, ncol=2)

    fairness_keys = ["demographic_parity_difference", "equal_opportunity_difference", "equalized_odds_difference"]
    x2 = np.arange(len(fairness_keys))
    for idx, key in enumerate(model_keys):
        metrics = age_payload["models"][key]["age_fairness"]["metrics"]
        values = [metrics[m] if metrics.get(m) is not None else 0.0 for m in fairness_keys]
        axes[1].bar(x2 + idx * width - 0.4 + width / 2, values, width, label=MODEL_LABELS[key])
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(["DP diff", "EO diff", "EqOdds diff"])
    axes[1].set_title("Age fairness comparison")
    axes[1].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(CHART_DIR / filename, dpi=120)
    plt.close(fig)


def _recommendations(fairness_flags, recourse_flags, thresholds):
    recommendations = []
    if fairness_flags:
        recommendations.extend(
            [
                {
                    "id": "mitigation_threshold_review",
                    "title": "Run a group-aware threshold review experiment",
                    "reason": "Fairness policy thresholds were breached on at least one attribute.",
                    "type": "experiment_only",
                    "automatic_promotion": False,
                },
                {
                    "id": "mitigation_reweighting",
                    "title": "Test sample reweighting or group-aware training on the training split only",
                    "reason": "Disparities in selection or error rates were detected.",
                    "type": "experiment_only",
                    "automatic_promotion": False,
                },
                {
                    "id": "mitigation_postprocessing",
                    "title": "Evaluate equalized-odds post-processing with held-out validation",
                    "reason": "Equal opportunity or equalized odds disparity was detected.",
                    "type": "experiment_only",
                    "automatic_promotion": False,
                },
                {
                    "id": "mitigation_age_feature",
                    "title": "Review the Age-excluded candidate results before any feature removal decision",
                    "reason": "Age fairness disparities were assessed against the Age-excluded candidates.",
                    "type": "experiment_only",
                    "automatic_promotion": False,
                },
            ]
        )
    if recourse_flags:
        recommendations.append(
            {
                "id": "mitigation_recourse",
                "title": "Review actionable-feature policy and recourse support by group",
                "reason": "Recourse availability, cost, or robustness thresholds were breached.",
                "type": "experiment_only",
                "automatic_promotion": False,
            }
        )
    if not recommendations:
        recommendations.append(
            {
                "id": "monitor",
                "title": "No mitigation experiment is required by the current thresholds; continue monitoring",
                "reason": "No fairness policy threshold was breached in this assessment.",
                "type": "monitoring_only",
                "automatic_promotion": False,
            }
        )
    return recommendations


def run_assessment(skip_recourse=False):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    policy = load_fairness_policy()
    thresholds = policy["thresholds"]

    test_df = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    y_true = test_df["Default"].astype(int).to_numpy()
    models = _load_all_models()

    predictions = {}
    metrics = {}
    fairness = {}
    all_flags = []
    all_warnings = []
    model_entries = {}

    for key, (model, metadata) in models.items():
        probabilities = _predict(model, test_df)
        predictions[key] = probabilities
        threshold = float(model.threshold)
        metrics[key] = evaluate_predictions(y_true, probabilities, threshold)
        fairness_result = assess_model_fairness(key, y_true, probabilities, test_df, threshold, policy)
        fairness[key] = fairness_result
        all_flags.extend({"model": key, **flag} for flag in fairness_result["flags"])
        all_warnings.extend({"model": key, **warning} for warning in fairness_result["warnings"])
        model_entries[key] = {
            "display_name": MODEL_LABELS[key],
            "experimental": key.startswith("age_excluded"),
            "decision_threshold": threshold,
            "input_features": list(model.input_features),
            "predictive_metrics": metrics[key],
            "fairness": fairness_result["attributes"],
            "fairness_flags": fairness_result["flags"],
            "fairness_warnings": fairness_result["warnings"],
            "disparity_detected": fairness_result["disparity_detected"],
        }

    # Charts: selection rate by group for the two production models.
    production_fairness = {k: fairness[k] for k in ["xgboost", "ebm"]}
    _chart_fairness_by_group(production_fairness, "Age", "fairness_selection_rate_age.png")
    _chart_fairness_by_group(production_fairness, "Income", "fairness_selection_rate_income.png")
    _chart_disparity_summary(fairness, thresholds, "fairness_disparity_summary.png")

    # Age sensitivity comparison (same test rows for all four models).
    def _age_fairness_entry(key):
        attr = fairness[key]["attributes"]["Age"]
        return {
            "metrics": attr["metrics"],
            "groups": {
                label: {
                    "sample_size": entry["sample_size"],
                    "selection_rate_favourable": entry["selection_rate_favourable"],
                    "true_positive_rate_favourable": entry["true_positive_rate_favourable"],
                    "false_positive_rate_favourable": entry["false_positive_rate_favourable"],
                    "calibration_error": entry["calibration_error"],
                }
                for label, entry in attr["groups"].items()
            },
            "flags": attr["flags"],
        }

    age_models = {}
    for key in ["xgboost", "age_excluded_xgboost", "ebm", "age_excluded_ebm"]:
        age_models[key] = {
            "display_name": MODEL_LABELS[key],
            "age_in_input_features": "Age" in models[key][0].input_features,
            "decision_threshold": float(models[key][0].threshold),
            "metrics": metrics[key],
            "age_fairness": _age_fairness_entry(key),
            "income_fairness": {
                "metrics": fairness[key]["attributes"]["Income"]["metrics"]
            },
        }

    def _metric_delta(new_key, base_key):
        out = {}
        for metric in [
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
            "brier_score",
            "log_loss",
        ]:
            out[metric] = float(metrics[new_key][metric] - metrics[base_key][metric])
        base_fair = fairness[base_key]["attributes"]["Age"]["metrics"]
        new_fair = fairness[new_key]["attributes"]["Age"]["metrics"]
        for metric in [
            "demographic_parity_difference",
            "disparate_impact_ratio",
            "equal_opportunity_difference",
            "equalized_odds_difference",
            "calibration_bias_gap",
            "max_group_calibration_error",
        ]:
            if base_fair.get(metric) is not None and new_fair.get(metric) is not None:
                out[f"age_{metric}"] = float(new_fair[metric] - base_fair[metric])
        return out

    age_payload = {
        "created_at": timestamp(),
        "evaluation_dataset": "V2 processed test.csv (held out), identical rows for all models",
        "test_rows": int(len(test_df)),
        "excluded_feature": "Age",
        "protocol": {
            "tuning_data": "training data only (fit split inside V2 train.csv)",
            "threshold_data": "validation split inside V2 train.csv",
            "test_evaluation": "scored once after choices were fixed",
            "original_models_modified": False,
        },
        "models": age_models,
        "age_excluded_minus_original": {
            "xgboost": _metric_delta("age_excluded_xgboost", "xgboost"),
            "ebm": _metric_delta("age_excluded_ebm", "ebm"),
        },
        "interpretation": (
            "Positive performance deltas mean the Age-excluded candidate scored higher. "
            "Negative age-fairness deltas mean lower disparity than the original model."
        ),
    }
    write_json(REPORT_DIR / "age_sensitivity.json", age_payload)
    _chart_age_sensitivity(age_payload, "age_sensitivity_comparison.png")

    # Recourse fairness for both production models (reuse existing DiCE engine).
    recourse_by_model = {}
    recourse_flags = []
    if not skip_recourse:
        for key in ["xgboost", "ebm"]:
            model, metadata = models[key]
            result = evaluate_model_recourse_fairness(
                key,
                model,
                metadata,
                test_df,
                predictions[key],
                policy,
            )
            recourse_by_model[key] = result
            recourse_flags.extend({"model": key, **flag} for flag in result["flags"])
        write_json(REPORT_DIR / "recourse_fairness.json", {
            "created_at": timestamp(),
            "models": recourse_by_model,
        })
        _chart_recourse(recourse_by_model, "recourse_by_age_group.png")
    else:
        write_json(REPORT_DIR / "recourse_fairness.json", {
            "created_at": timestamp(),
            "status": "skipped_by_flag",
            "models": {},
        })

    recommendations = _recommendations(all_flags, recourse_flags, thresholds)
    charts = sorted(
        f"reports/fairness/charts/{path.name}" for path in CHART_DIR.glob("*.png")
    )

    assessment = {
        "schema_version": "1.0",
        "created_at": timestamp(),
        "title": "FairLend V2 Responsible AI and Fairness Assessment",
        "dataset": {
            "name": "FairLend V2 Loan Default (held-out test split)",
            "test_rows": int(len(test_df)),
            "positive_class": "Default = 1",
            "favourable_outcome": "predicted non-default (lending decision favourable to applicant)",
            "raw_test_rows_exported": False,
        },
        "policy": {
            "source": "configs/fairness_policy.json",
            "version": policy.get("policy_version"),
            "thresholds": thresholds,
            "sensitive_attributes": policy["sensitive_attributes"],
            "min_group_size": policy["min_group_size"],
            "confidence_level": policy["confidence_level"],
            "bootstrap_samples": policy["bootstrap_samples"],
        },
        "models": model_entries,
        "flags": all_flags,
        "warnings": all_warnings,
        "disparity_detected": bool(all_flags),
        "recourse_fairness": recourse_by_model,
        "recourse_flags": recourse_flags,
        "age_sensitivity": age_payload,
        "recommendations": recommendations,
        "limitations": policy.get("limitations", []),
        "charts": charts,
        "integration": {
            "backend": {
                "endpoint_suggestion": "GET /api/v1/fairness/assessment",
                "source_file": "reports/fairness/fairness_assessment.json",
                "fields": ["models", "flags", "warnings", "recourse_fairness", "age_sensitivity"],
                "model_promotion_automatic": False,
            },
            "frontend": {
                "summary_file": "reports/fairness/fairness_summary.json",
                "charts": charts,
                "primary_keys": ["models.<model>.fairness.<attribute>.metrics", "models.<model>.fairness.<attribute>.groups"],
            },
            "gemini": {
                "system_context_fields": [
                    "policy.thresholds",
                    "flags",
                    "warnings",
                    "recommendations",
                    "limitations",
                ],
                "instruction": (
                    "Explain fairness results from this JSON only. State that metrics show disparities, "
                    "not causes. Do not claim a model is fair or approved."
                ),
                "no_individual_applicant_records": True,
            },
        },
    }
    write_json(REPORT_DIR / "fairness_assessment.json", assessment)

    summary = {
        "schema_version": "1.0",
        "created_at": assessment["created_at"],
        "disparity_detected": assessment["disparity_detected"],
        "flag_count": len(all_flags),
        "warning_count": len(all_warnings),
        "recourse_flag_count": len(recourse_flags),
        "thresholds": thresholds,
        "models": {
            key: {
                "display_name": entry["display_name"],
                "fairness": {
                    attribute: {
                        "metrics": attr["metrics"],
                        "flags": attr["flags"],
                        "warnings": attr["warnings"],
                        "sample_sizes": {label: g["sample_size"] for label, g in attr["groups"].items()},
                    }
                    for attribute, attr in entry["fairness"].items()
                },
            }
            for key, entry in model_entries.items()
        },
        "recourse": {
            key: {
                "overall": result["overall"],
                "availability_gap": result["availability_gap"],
                "average_cost_gap": result["average_cost_gap"],
                "flags": result["flags"],
            }
            for key, result in recourse_by_model.items()
        },
        "age_sensitivity": {
            "excluded_feature": "Age",
            "performance": {
                key: {
                    "roc_auc": entry["metrics"]["roc_auc"],
                    "pr_auc": entry["metrics"]["pr_auc"],
                    "f1": entry["metrics"]["f1"],
                    "balanced_accuracy": entry["metrics"]["balanced_accuracy"],
                }
                for key, entry in age_models.items()
            },
            "age_disparity": {
                key: entry["age_fairness"]["metrics"]
                for key, entry in age_models.items()
            },
        },
        "recommendations": recommendations,
        "charts": charts,
    }
    write_json(REPORT_DIR / "fairness_summary.json", summary)
    return assessment


def main():
    parser = argparse.ArgumentParser(description="Run FairLend V2 fairness assessment")
    parser.add_argument("--skip-recourse", action="store_true", help="Skip DiCE recourse sampling")
    args = parser.parse_args()
    assessment = run_assessment(skip_recourse=args.skip_recourse)
    print(json.dumps({
        "created_at": assessment["created_at"],
        "disparity_detected": assessment["disparity_detected"],
        "flags": len(assessment["flags"]),
        "recourse_flags": len(assessment["recourse_flags"]),
        "charts": assessment["charts"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
