"""Run bias mitigation, performance optimization and recourse improvement."""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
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
from bias_mitigation import (  # noqa: E402
    MODEL_DIR,
    evaluate_candidate_fairness,
    evaluate_expected_rate_fairness,
    expected_confusion_metrics,
    load_candidate,
    load_mitigation_config,
    pareto_frontier,
    policy_compliance,
    predict_test_probabilities,
    save_candidate,
    split_training_frame,
    train_mitigated_candidate,
)
from dice_engine import load_model, load_policy as load_counterfactual_policy  # noqa: E402
from ebm_model import evaluate_predictions  # noqa: E402
from ebm_pipeline import timestamp  # noqa: E402
from fairness_engine import load_fairness_policy  # noqa: E402
from recourse_fairness import evaluate_model_recourse_fairness  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "mitigation"
CHART_DIR = REPORT_DIR / "charts"

BASELINES = [
    ("xgboost", "V2 XGBoost (original)", "xgboost", "original", "none"),
    ("ebm", "V2 EBM (original)", "ebm", "original", "none"),
    ("age_excluded_xgboost", "Age-excluded XGBoost", "xgboost", "age_excluded", "Age"),
    ("age_excluded_ebm", "Age-excluded EBM", "ebm", "age_excluded", "Age"),
]

MODEL_KINDS = ("xgboost", "ebm")


def candidate_specs():
    specs = []
    for kind in MODEL_KINDS:
        for attribute in ("Age", "Income", "joint"):
            specs.append(
                {
                    "candidate_id": f"{kind}_reweight_{attribute.lower()}",
                    "display_name": f"{kind.upper()} reweight {attribute}",
                    "model_kind": kind,
                    "strategy_type": "reweight",
                    "attribute": attribute,
                    "category": "reweight",
                }
            )
        for attribute in ("Age", "Income", "joint"):
            specs.append(
                {
                    "candidate_id": f"{kind}_equalized_odds_{attribute.lower()}",
                    "display_name": f"{kind.upper()} EqualizedOdds {attribute}",
                    "model_kind": kind,
                    "strategy_type": "equalized_odds",
                    "attribute": attribute,
                    "category": "equalized_odds",
                }
            )
        specs.append(
            {
                "candidate_id": f"{kind}_constrained_hpo_joint",
                "display_name": f"{kind.upper()} constrained HPO + joint reweigh",
                "model_kind": kind,
                "strategy_type": "constrained_hpo",
                "attribute": "joint",
                "category": "constrained_hpo",
            }
        )
    return specs


def _write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")


def _training_metadata(model_kind: str) -> dict:
    if model_kind == "xgboost":
        return json.loads((ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))
    return json.loads((ROOT / "models" / "ebm_v2_metadata.json").read_text(encoding="utf-8"))


def _load_baseline(key: str):
    if key in ("xgboost", "ebm"):
        return load_model(key)
    experimental = load_age_excluded_models()
    return experimental[key]


def train_all(force: bool = False):
    config = load_mitigation_config()
    fairness_policy = load_fairness_policy()
    train_df = pd.read_csv(ROOT / "data" / "processed" / "train.csv")
    target = "Default"
    fit_df, cal_df, thr_df = split_training_frame(train_df, target, config)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    progress = {
        "started_at": timestamp(),
        "split_rows": {"fit": len(fit_df), "calibration": len(cal_df), "threshold": len(thr_df)},
        "completed": [],
    }
    for spec in candidate_specs():
        model_path = MODEL_DIR / f"{spec['candidate_id']}.joblib"
        if model_path.exists() and not force:
            print(f"[skip] {spec['candidate_id']} exists", flush=True)
            progress["completed"].append({"candidate_id": spec["candidate_id"], "skipped": True})
            continue
        started = time.time()
        print(f"[train] {spec['candidate_id']}", flush=True)
        metadata = _training_metadata(spec["model_kind"])
        model, meta = train_mitigated_candidate(
            spec["model_kind"],
            spec["strategy_type"],
            spec["attribute"],
            fit_df,
            cal_df,
            thr_df,
            metadata,
            config,
            fairness_policy,
        )
        meta["candidate_id"] = spec["candidate_id"]
        meta["display_name"] = spec["display_name"]
        meta["category"] = spec["category"]
        meta["train_seconds"] = round(time.time() - started, 3)
        save_candidate(model, meta, model_path)
        progress["completed"].append(
            {
                "candidate_id": spec["candidate_id"],
                "seconds": meta["train_seconds"],
                "validation_roc_auc": meta["validation_metrics"]["roc_auc"],
                "validation_f1": meta["validation_metrics"]["f1"],
                "calibration_method": meta["calibration"]["method"],
                "threshold": meta["threshold"],
            }
        )
        progress["updated_at"] = timestamp()
        _write_json(REPORT_DIR / "training_progress.json", progress)
        print(
            f"[done] {spec['candidate_id']} in {meta['train_seconds']}s "
            f"val_auc={meta['validation_metrics']['roc_auc']:.4f}",
            flush=True,
        )
    progress["finished_at"] = timestamp()
    _write_json(REPORT_DIR / "training_progress.json", progress)
    return progress


def _compact_fairness(evaluation: dict) -> dict:
    out = {"attributes": {}, "joint_attribute": {}, "confidence_intervals": {}, "flags": evaluation.get("flags", []), "warnings": evaluation.get("warnings", [])}
    for attribute, result in evaluation.get("attributes", {}).items():
        out["attributes"][attribute] = {
            "metrics": result.get("metrics", {}),
            "flags": result.get("flags", []),
            "warnings": result.get("warnings", []),
            "sample_sizes": {
                label: group.get("sample_size") for label, group in result.get("groups", {}).items()
            },
            "selection_rates": {
                label: group.get("selection_rate_favourable")
                for label, group in result.get("groups", {}).items()
            },
        }
        ci = evaluation.get("confidence_intervals", {}).get(attribute, {})
        out["confidence_intervals"][attribute] = ci.get("aggregate") if isinstance(ci, dict) else None
    joint = evaluation.get("joint_attribute", {})
    out["joint_attribute"] = {
        "metrics": joint.get("metrics", {}),
        "group_count": joint.get("group_count"),
        "flags": joint.get("flags", []),
        "sample_sizes": joint.get("sample_sizes", {}),
    }
    return out


def _record_candidate(candidate_id, display_name, family, category, attribute, model, probabilities, test_df, y_true, fairness_policy, bootstrap_samples):
    threshold = float(model.threshold)
    decision_rule = "threshold"
    if category == "equalized_odds":
        # Fairlearn ExponentiatedGradient is a randomized classifier. Evaluate its
        # expected decision rates instead of a hard cutoff on expected probabilities.
        probabilities = np.clip(
            np.asarray(
                model.estimator.predict_proba(test_df[model.input_features])[:, 1], dtype=float
            ),
            0.0,
            1.0,
        )
        metrics = evaluate_predictions(y_true, probabilities, threshold)
        metrics.update(expected_confusion_metrics(y_true, probabilities))
        fairness_eval = evaluate_expected_rate_fairness(
            candidate_id, probabilities, test_df, y_true, fairness_policy
        )
        decision_rule = "randomized_expected_rate"
    else:
        metrics = evaluate_predictions(y_true, probabilities, threshold)
        fairness_eval = evaluate_candidate_fairness(
            candidate_id, probabilities, test_df, y_true, threshold, fairness_policy, bootstrap_samples
        )
    fairness_compact = _compact_fairness(fairness_eval)
    compliance = policy_compliance(fairness_eval, fairness_policy)
    disparity_values = []
    calibration_values = []
    for attribute_name in ("Age", "Income"):
        attr_metrics = fairness_eval.get("attributes", {}).get(attribute_name, {}).get("metrics", {})
        for key in ("demographic_parity_difference", "equal_opportunity_difference", "equalized_odds_difference"):
            value = attr_metrics.get(key)
            if value is not None:
                disparity_values.append(float(value))
        cal = attr_metrics.get("max_group_calibration_error")
        if cal is not None:
            calibration_values.append(float(cal))
    worst_disparity = max(disparity_values) if disparity_values else None
    worst_calibration = max(calibration_values) if calibration_values else None
    return {
        "candidate_id": candidate_id,
        "display_name": display_name,
        "family": family,
        "category": category,
        "attribute": attribute,
        "threshold": threshold,
        "decision_rule": decision_rule,
        "experimental": category != "original",
        "automatic_promotion": False,
        "metrics": metrics,
        "roc_auc": metrics["roc_auc"],
        "pr_auc": metrics["pr_auc"],
        "f1": metrics["f1"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "brier_score": metrics["brier_score"],
        "log_loss": metrics["log_loss"],
        "worst_disparity": worst_disparity,
        "worst_calibration_error": worst_calibration,
        "fairness": fairness_compact,
        "policy_compliance": compliance,
    }


def evaluate_all(skip_mlflow: bool = False):
    config = load_mitigation_config()
    fairness_policy = load_fairness_policy()
    bootstrap_samples = int(config.get("fairness_metrics_bootstrap_samples", 100))
    test_df = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    y_true = test_df["Default"].astype(int).to_numpy()
    records = []

    for key, display, family, category, attribute in BASELINES:
        model, meta = _load_baseline(key)
        probabilities = predict_test_probabilities(model, test_df)
        print(f"[evaluate] {key}", flush=True)
        records.append(
            _record_candidate(
                key, display, family, category, attribute, model, probabilities,
                test_df, y_true, fairness_policy, bootstrap_samples,
            )
        )

    for spec in candidate_specs():
        model_path = MODEL_DIR / f"{spec['candidate_id']}.joblib"
        if not model_path.exists():
            print(f"[missing] {spec['candidate_id']}", flush=True)
            continue
        model, meta = load_candidate(model_path)
        probabilities = predict_test_probabilities(model, test_df)
        print(f"[evaluate] {spec['candidate_id']}", flush=True)
        record = _record_candidate(
            spec["candidate_id"], spec["display_name"], spec["model_kind"],
            spec["category"], spec["attribute"], model, probabilities,
            test_df, y_true, fairness_policy, bootstrap_samples,
        )
        record["calibration"] = meta.get("calibration")
        record["validation_metrics"] = meta.get("validation_metrics")
        record["training_note"] = meta.get("training_note")
        record["hpo_summary"] = (
            {
                "method": meta["hpo"].get("method"),
                "objective": meta["hpo"].get("objective"),
                "best_trial_value": meta["hpo"].get("best_trial_value"),
                "best_trial_user_attrs": meta["hpo"].get("best_trial_user_attrs"),
                "trials": meta["hpo"].get("trials"),
            }
            if meta.get("hpo")
            else None
        )
        records.append(record)

    _write_json(REPORT_DIR / "model_comparison.json", {"created_at": timestamp(), "evaluation_label": config["evaluation"]["label"], "candidates": records})
    rows = []
    for record in records:
        row = {
            "candidate_id": record["candidate_id"],
            "display_name": record["display_name"],
            "family": record["family"],
            "category": record["category"],
            "attribute": record["attribute"],
            "threshold": record["threshold"],
            "roc_auc": record["roc_auc"],
            "pr_auc": record["pr_auc"],
            "f1": record["f1"],
            "balanced_accuracy": record["balanced_accuracy"],
            "precision": record["precision"],
            "recall": record["recall"],
            "brier_score": record["brier_score"],
            "log_loss": record["log_loss"],
            "worst_disparity": record["worst_disparity"],
            "worst_calibration_error": record["worst_calibration_error"],
        }
        for attribute in ("Age", "Income"):
            metrics = record["fairness"]["attributes"].get(attribute, {}).get("metrics", {})
            for key in (
                "demographic_parity_difference",
                "disparate_impact_ratio",
                "equal_opportunity_difference",
                "equalized_odds_difference",
                "calibration_bias_gap",
                "max_group_calibration_error",
            ):
                row[f"{attribute.lower()}_{key}"] = metrics.get(key)
        row["joint_equalized_odds_difference"] = record["fairness"]["joint_attribute"]["metrics"].get("equalized_odds_difference")
        row["joint_demographic_parity_difference"] = record["fairness"]["joint_attribute"]["metrics"].get("demographic_parity_difference")
        row["policy_all_satisfied"] = record["policy_compliance"]["all_policy_thresholds_satisfied"]
        row["policy_breach_count"] = record["policy_compliance"]["breach_count"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    frontier = pareto_frontier(records)
    _write_json(REPORT_DIR / "pareto_frontier.json", {"created_at": timestamp(), "objectives": {"maximize": ["roc_auc"], "minimize": ["worst_disparity", "worst_calibration_error"]}, "frontier": frontier})
    return records, frontier


def make_charts(records, frontier):
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    frontier_ids = {item["candidate_id"] for item in frontier}
    colors = {"original": "#1f77b4", "age_excluded": "#ff7f0e", "reweight": "#2ca02c", "equalized_odds": "#d62728", "constrained_hpo": "#9467bd"}
    markers = {"xgboost": "o", "ebm": "s"}
    charts = []

    fig, axis = plt.subplots(figsize=(12, 7))
    for family, marker in markers.items():
        subset = [r for r in records if r["family"] == family and r["worst_disparity"] is not None]
        axis.scatter(
            [r["worst_disparity"] for r in subset],
            [r["roc_auc"] for r in subset],
            c=[colors.get(r["category"], "#7f7f7f") for r in subset],
            marker=marker, s=90, edgecolors="black", linewidths=0.6,
        )
        for r in subset:
            axis.annotate(r["candidate_id"], (r["worst_disparity"], r["roc_auc"]), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
    frontier_points = sorted(
        [(r["worst_disparity"], r["roc_auc"]) for r in records if r["candidate_id"] in frontier_ids]
    )
    if len(frontier_points) >= 2:
        axis.plot([p[0] for p in frontier_points], [p[1] for p in frontier_points], "k--", linewidth=1, label="Pareto frontier")
    for label, color in colors.items():
        axis.scatter([], [], c=color, label=label)
    axis.scatter([], [], marker="o", c="white", edgecolors="black", label="XGBoost")
    axis.scatter([], [], marker="s", c="white", edgecolors="black", label="EBM")
    axis.set_xlabel("Worst fairness disparity (max DP / EO / equalized-odds difference across Age and Income)")
    axis.set_ylabel("ROC-AUC")
    axis.set_title("Performance vs fairness trade-off (exploratory V2 test comparison)")
    axis.legend(fontsize=7, ncol=3, loc="lower right")
    axis.grid(alpha=0.25)
    fig.tight_layout()
    path = CHART_DIR / "performance_fairness_tradeoff.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    charts.append(path.relative_to(ROOT).as_posix())

    selected_ids = [
        "xgboost", "ebm", "age_excluded_xgboost", "age_excluded_ebm",
        "xgboost_reweight_joint", "ebm_reweight_joint",
        "xgboost_equalized_odds_joint", "ebm_equalized_odds_joint",
        "xgboost_constrained_hpo_joint", "ebm_constrained_hpo_joint",
    ]
    selected = [r for r in records if r["candidate_id"] in selected_ids]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    metric_groups = [
        ("roc_auc", "ROC-AUC"),
        ("f1", "F1"),
        ("brier_score", "Brier score (lower is better)"),
    ]
    labels = [r["candidate_id"].replace("age_excluded_", "noAge_").replace("constrained_hpo", "hpo") for r in selected]
    x = np.arange(len(selected))
    for axis, (key, title) in zip(axes, metric_groups):
        axis.bar(x, [r[key] for r in selected], color=[colors.get(r["category"], "#7f7f7f") for r in selected])
        axis.set_xticks(x)
        axis.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("Original vs mitigated candidates (exploratory test comparison)")
    fig.tight_layout()
    path = CHART_DIR / "candidate_performance_comparison.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    charts.append(path.relative_to(ROOT).as_posix())

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    all_labels = [r["candidate_id"].replace("age_excluded_", "noAge_").replace("constrained_hpo", "hpo") for r in records]
    x = np.arange(len(records))
    for axis, attribute in zip(axes, ("Age", "Income")):
        dp = [r["fairness"]["attributes"].get(attribute, {}).get("metrics", {}).get("demographic_parity_difference") or 0.0 for r in records]
        eo = [r["fairness"]["attributes"].get(attribute, {}).get("metrics", {}).get("equalized_odds_difference") or 0.0 for r in records]
        axis.bar(x - 0.2, dp, width=0.4, label="DP difference")
        axis.bar(x + 0.2, eo, width=0.4, label="Equalized odds difference")
        limit = load_fairness_policy()["thresholds"]["equalized_odds_difference_max"]
        axis.axhline(limit, color="red", linestyle="--", linewidth=1, label="Policy limit")
        axis.set_ylabel("Disparity")
        axis.set_title(f"{attribute} disparity by candidate")
        axis.legend(fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(all_labels, rotation=60, ha="right", fontsize=7)
    fig.tight_layout()
    path = CHART_DIR / "age_income_disparity_comparison.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    charts.append(path.relative_to(ROOT).as_posix())
    return charts


def log_mlflow(records, frontier, report_paths, config):
    result = {"attempted": False, "logged": False, "reason": None, "tracking_uri": None, "experiment": None}
    if not config.get("mlflow", {}).get("enabled", True):
        result["reason"] = "disabled in config"
        return result
    try:
        import mlflow
    except Exception as exc:
        result["reason"] = f"mlflow unavailable: {exc}"
        return result
    result["attempted"] = True
    try:
        configured_uri = config["mlflow"].get("tracking_uri", "mlruns")
        if configured_uri == "sqlite":
            db_path = ROOT / config["mlflow"].get("tracking_db", "reports/mitigation/mlflow.db")
            db_path.parent.mkdir(parents=True, exist_ok=True)
            tracking_uri = "sqlite:///" + db_path.as_posix()
        elif "://" in configured_uri:
            tracking_uri = configured_uri
        else:
            tracking_uri = (ROOT / configured_uri).as_uri()
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(config["mlflow"].get("experiment_name", "fairlend_v2_bias_mitigation"))
        result["tracking_uri"] = tracking_uri
        result["experiment"] = config["mlflow"].get("experiment_name")
        for record in records:
            with mlflow.start_run(run_name=record["candidate_id"]):
                mlflow.log_params(
                    {
                        "family": record["family"],
                        "category": record["category"],
                        "attribute": record["attribute"],
                        "threshold": round(float(record["threshold"]), 6),
                        "decision_rule": record.get("decision_rule", "threshold"),
                        "experimental": record["experimental"],
                    }
                )
                mlflow.log_metrics(
                    {
                        "roc_auc": record["roc_auc"],
                        "pr_auc": record["pr_auc"],
                        "f1": record["f1"],
                        "balanced_accuracy": record["balanced_accuracy"],
                        "brier_score": record["brier_score"],
                        "log_loss": record["log_loss"],
                        "worst_disparity": record["worst_disparity"],
                        "worst_calibration_error": record["worst_calibration_error"],
                        "policy_breach_count": record["policy_compliance"]["breach_count"],
                    }
                )
                mlflow.set_tags({"evaluation_label": "exploratory", "automatic_promotion": "false"})
        with mlflow.start_run(run_name="bias_mitigation_summary"):
            mlflow.log_metric("pareto_candidates", len(frontier))
            for path in report_paths:
                if Path(path).exists() and Path(path).suffix in {".json", ".csv", ".png"}:
                    mlflow.log_artifact(str(path))
        result["logged"] = True
    except Exception as exc:
        result["reason"] = f"mlflow logging failed: {exc}"
    return result


def _select_recourse_targets(records):
    targets = [
        ("xgboost", "baseline", "xgboost"),
        ("ebm", "baseline", "ebm"),
    ]
    for family in MODEL_KINDS:
        candidates = [
            r for r in records
            if r["family"] == family
            and r["category"] in ("reweight", "equalized_odds", "constrained_hpo")
            and r["worst_disparity"] is not None
            and (MODEL_DIR / f"{r['candidate_id']}.joblib").exists()
        ]
        if not candidates:
            continue
        best = min(candidates, key=lambda r: (r["worst_disparity"], -r["roc_auc"]))
        targets.append((best["candidate_id"], "mitigated", best["candidate_id"]))
    return targets


def _resource_load_target(key, kind):
    if kind == "baseline":
        return _load_baseline(key)
    model, meta = load_candidate(MODEL_DIR / f"{key}.joblib")
    return model, meta


def run_recourse(update_fairness_report: bool = True):
    config = load_mitigation_config()
    fairness_policy = load_fairness_policy()
    cf_policy = load_counterfactual_policy()
    test_df = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    fairness_recourse_path = ROOT / "reports" / "fairness" / "recourse_fairness.json"
    before_payload = None
    if fairness_recourse_path.exists():
        before_payload = json.loads(fairness_recourse_path.read_text(encoding="utf-8"))
        before_copy = REPORT_DIR / "recourse_before.json"
        if not before_copy.exists():
            _write_json(before_copy, before_payload)

    comparison_path = REPORT_DIR / "model_comparison.json"
    records = []
    if comparison_path.exists():
        records = json.loads(comparison_path.read_text(encoding="utf-8")).get("candidates", [])
    targets = _select_recourse_targets(records)

    results = {}
    for key, kind, source_key in targets:
        model, meta = _resource_load_target(source_key, kind)
        probabilities = model.predict_proba(test_df[model.input_features])[:, 1]
        print(f"[recourse] {key} ({kind})", flush=True)
        started = time.time()
        result = evaluate_model_recourse_fairness(
            key, model, meta, test_df, probabilities, fairness_policy, cf_policy
        )
        result["target_kind"] = kind
        result["seconds"] = round(time.time() - started, 3)
        results[key] = result
        _write_json(REPORT_DIR / "recourse_results.json", {"created_at": timestamp(), "models": results})

    def _summary_entry(result):
        overall = result["overall"]
        return {
            "sampled_applicants": overall["sampled_applicants"],
            "availability_rate": overall["availability_rate"],
            "average_recourse_cost": overall["average_recourse_cost"],
            "mean_robustness": overall["mean_robustness"],
            "mean_sparsity_score": overall["mean_sparsity_score"],
            "mean_changed_features": overall["mean_changed_features"],
            "counterfactual_validity": overall["counterfactual_validity"],
            "mean_estimated_months": overall["mean_estimated_months"],
            "availability_gap": result.get("availability_gap"),
            "average_cost_gap": result.get("average_cost_gap"),
            "status_counts": overall.get("status_counts"),
            "selected_source_counts": overall.get("selected_source_counts"),
            "flags": result.get("flags", []),
            "groups": {
                label: {
                    "sample_size": group["sample_size"],
                    "availability_rate": group["availability_rate"],
                    "average_recourse_cost": group["average_recourse_cost"],
                    "mean_robustness": group["mean_robustness"],
                    "mean_sparsity_score": group["mean_sparsity_score"],
                    "status_counts": group["status_counts"],
                }
                for label, group in result["groups"].items()
            },
        }

    before_summary = {}
    if before_payload:
        for model_key, result in before_payload.get("models", {}).items():
            before_summary[model_key] = _summary_entry(result)
    after_summary = {key: _summary_entry(result) for key, result in results.items()}
    improvement = {
        "created_at": timestamp(),
        "sample_per_group_before": before_payload.get("models", {}).get("xgboost", {}).get("strategy", {}).get("sample_per_group") if before_payload else None,
        "sample_per_group_after": int(fairness_policy["recourse"]["sample_per_group"]),
        "search_improvements": [
            "DiCE search is supplemented by a deterministic batched local constrained search within the realistic financial and time limits.",
            "Candidate validation and robustness variants use batched model prediction calls.",
            "Maximum-change probes are no longer labelled proven absence; searches that cannot prove absence are reported as inconclusive_search.",
        ],
        "before": before_summary,
        "after": after_summary,
        "methodology": {
            "before_sample": "reports/fairness/recourse_fairness.json at sample_per_group=8 (40 applicants per model)",
            "after_sample": f"sample_per_group={fairness_policy['recourse']['sample_per_group']} (up to 100 predicted-default applicants per Age group)",
            "evaluation_label": "exploratory V2 test split",
        },
    }
    _write_json(REPORT_DIR / "recourse_improvement.json", improvement)

    # Chart before vs after for original models.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    model_keys = [key for key in ("xgboost", "ebm") if key in before_summary or key in after_summary]
    x = np.arange(len(model_keys))
    metrics = [
        ("availability_rate", "Availability rate"),
        ("average_recourse_cost", "Average normalized cost"),
        ("mean_robustness", "Mean robustness"),
    ]
    for axis, (key, title) in zip(axes, metrics):
        before_vals = [
            (before_summary.get(model, {}).get(key) or 0.0) for model in model_keys
        ]
        after_vals = [
            (after_summary.get(model, {}).get(key) or 0.0) for model in model_keys
        ]
        axis.bar(x - 0.18, before_vals, width=0.36, label="Before (8/group)")
        axis.bar(x + 0.18, after_vals, width=0.36, label="After (100/group, local search)")
        axis.set_xticks(x)
        axis.set_xticklabels(model_keys)
        axis.set_title(title)
        axis.legend(fontsize=7)
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("Recourse fairness improvement (exploratory V2 test split)")
    fig.tight_layout()
    chart_path = CHART_DIR / "recourse_improvement.png"
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=140)
    plt.close(fig)

    if update_fairness_report and before_payload:
        merged = dict(before_payload)
        merged_models = dict(before_payload.get("models", {}))
        for model_key in ("xgboost", "ebm"):
            if model_key in results:
                merged_models[model_key] = results[model_key]
        merged["models"] = merged_models
        merged["updated_at"] = timestamp()
        merged["update_note"] = (
            "Updated by the bias mitigation recourse phase: sample_per_group=100 and local constrained search. "
            "Previous results are archived in reports/mitigation/recourse_before.json."
        )
        _write_json(fairness_recourse_path, merged)
        summary_path = ROOT / "reports" / "fairness" / "fairness_summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            recourse_flag_count = 0
            recourse_summary = {}
            for model_key, result in merged_models.items():
                recourse_flag_count += len(result.get("flags", []))
                recourse_summary[model_key] = {
                    "overall": result["overall"],
                    "availability_gap": result.get("availability_gap"),
                    "average_cost_gap": result.get("average_cost_gap"),
                    "flags": result.get("flags", []),
                }
            summary["recourse_flag_count"] = recourse_flag_count
            summary["recourse"] = recourse_summary
            summary["recourse_update_note"] = merged["update_note"]
            _write_json(summary_path, summary)
    return improvement


def build_aggregate_report(records, frontier, charts, mlflow_result):
    config = load_mitigation_config()
    fairness_policy = load_fairness_policy()
    compliant = [
        r["candidate_id"] for r in records if r["policy_compliance"]["all_policy_thresholds_satisfied"]
    ]
    compat_path = ROOT / "models" / "compat" / "xgboost_compat_metadata.json"
    compat = json.loads(compat_path.read_text(encoding="utf-8")) if compat_path.exists() else None
    recommendations = [
        {
            "id": "experimental_mitigation_review",
            "title": "Review mitigated candidates as experiments only",
            "reason": "Mitigation candidates are not promoted automatically and thresholds are unchanged.",
            "automatic_promotion": False,
        },
        {
            "id": "joint_tradeoff_review",
            "title": "Choose candidates by the documented ROC-AUC, fairness and calibration trade-off",
            "reason": "Pareto-optimal candidates show the trade-off; no single candidate dominates all objectives.",
            "automatic_promotion": False,
        },
        {
            "id": "recourse_review",
            "title": "Review recourse availability, cost and robustness gaps by Age group",
            "reason": "Improved recourse search and larger samples give a clearer estimate of remaining gaps.",
            "automatic_promotion": False,
        },
    ]
    aggregate = {
        "schema_version": "1.0",
        "created_at": timestamp(),
        "project": "FairLend V2",
        "phase": "bias_mitigation_and_performance_optimization",
        "evaluation_protocol": {
            "model_selection_data": "data/processed/train.csv only (fit 65%, calibration 15%, threshold validation 20%)",
            "cv_data": "training-only stratified CV on fit split (subsampled for EG and constrained HPO)",
            "threshold_selection": "F1 optimization on threshold-validation split inside train.csv",
            "calibration_selection": "lowest Brier score on threshold-validation split, calibrator fit on calibration split",
            "comparison_data": "data/processed/test.csv",
            "comparison_label": config["evaluation"]["label"],
            "fresh_independent_data_available": False,
            "fresh_data_note": config["evaluation"]["note"],
            "original_artifacts_modified": False,
            "automatic_promotion": False,
        },
        "thresholds": fairness_policy["thresholds"],
        "thresholds_unchanged": True,
        "candidate_count": len(records),
        "candidates": [
            {
                "candidate_id": r["candidate_id"],
                "display_name": r["display_name"],
                "family": r["family"],
                "category": r["category"],
                "attribute": r["attribute"],
                "threshold": r["threshold"],
                "decision_rule": r.get("decision_rule", "threshold"),
                "experimental": r["experimental"],
                "automatic_promotion": False,
                "metrics": r["metrics"],
                "worst_disparity": r["worst_disparity"],
                "worst_calibration_error": r["worst_calibration_error"],
                "policy_compliance": r["policy_compliance"],
                "fairness": {
                    attribute: {
                        "metrics": data["metrics"],
                        "sample_sizes": data["sample_sizes"],
                        "selection_rates": data["selection_rates"],
                    }
                    for attribute, data in r["fairness"]["attributes"].items()
                },
                "joint_fairness": r["fairness"]["joint_attribute"],
                "confidence_intervals": r["fairness"]["confidence_intervals"],
                "calibration": r.get("calibration"),
                "validation_metrics": r.get("validation_metrics"),
                "training_note": r.get("training_note"),
                "hpo_summary": r.get("hpo_summary"),
            }
            for r in records
        ],
        "policy_satisfying_candidates": compliant,
        "pareto_frontier": frontier,
        "pareto_objectives": {
            "maximize": ["roc_auc"],
            "minimize": ["worst_disparity", "worst_calibration_error"],
            "worst_disparity_definition": "max of demographic_parity_difference, equal_opportunity_difference and equalized_odds_difference across Age and Income",
            "worst_calibration_error_definition": "max of max_group_calibration_error across Age and Income",
        },
        "visualization_outputs": {
            "model_comparison_json": "reports/mitigation/model_comparison.json",
            "model_comparison_csv": "reports/mitigation/model_comparison.csv",
            "pareto_frontier_json": "reports/mitigation/pareto_frontier.json",
            "charts": charts,
            "recourse_improvement_json": "reports/mitigation/recourse_improvement.json",
        },
        "backend_frontend_gemini": {
            "mode": "visualization_ready_aggregate_outputs",
            "no_individual_applicant_records": True,
            "automatic_promotion": False,
            "system_context_fields": [
                "thresholds",
                "candidates",
                "pareto_frontier",
                "policy_satisfying_candidates",
                "recommendations",
            ],
            "instruction": (
                "Use these exploration results to compare trade-offs. Do not claim a model is fair, "
                "approved or promoted. Test-set comparisons are exploratory."
            ),
        },
        "mlflow": mlflow_result,
        "sklearn_compatibility": compat,
        "recommendations": recommendations,
        "limitations": list(config.get("limitations", []))
        + [
            "Pareto optimality is defined only on the three listed objectives for the exploratory test comparison.",
            "ExponentiatedGradient returns expected probabilities from a randomized classifier; calibration and threshold optimization are applied after fit.",
        ],
    }
    _write_json(REPORT_DIR / "mitigation_report.json", aggregate)
    return aggregate


def main():
    parser = argparse.ArgumentParser(description="Run FairLend V2 bias mitigation phase")
    parser.add_argument(
        "--stage",
        choices=["all", "train", "evaluate", "recourse"],
        default="all",
    )
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--skip-mlflow", action="store_true")
    parser.add_argument("--skip-recourse", action="store_true")
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=FutureWarning)
    if args.stage in ("all", "train"):
        train_all(force=args.force_retrain)
    if args.stage in ("all", "evaluate"):
        records, frontier = evaluate_all()
        charts = make_charts(records, frontier)
        report_paths = [
            REPORT_DIR / "mitigation_report.json",
            REPORT_DIR / "model_comparison.json",
            REPORT_DIR / "model_comparison.csv",
            REPORT_DIR / "pareto_frontier.json",
        ] + [ROOT / c for c in charts]
        mlflow_result = (
            {"attempted": False, "logged": False, "reason": "skipped by flag"}
            if args.skip_mlflow
            else log_mlflow(records, frontier, report_paths, load_mitigation_config())
        )
        aggregate = build_aggregate_report(records, frontier, charts, mlflow_result)
        print(
            f"[evaluate] candidates={len(records)} pareto={len(frontier)} "
            f"policy_satisfying={aggregate['policy_satisfying_candidates']}",
            flush=True,
        )
    if args.stage in ("all", "recourse") and not args.skip_recourse:
        run_recourse(update_fairness_report=True)
    print("[complete]", flush=True)


if __name__ == "__main__":
    main()
