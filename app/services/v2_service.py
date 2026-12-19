"""FairLend V2 runtime service: model scoring, DiCE, EBM, reports and assistant."""
from __future__ import annotations

from contextvars import ContextVar
import re
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

from pathlib import Path
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd

owner = ContextVar("owner")
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import dice_engine as dice_engine  # noqa: E402
from ebm_model import build_local_explanation  # noqa: E402
from app.services.storage_service import connection  # noqa: E402

V2_MODELS = ROOT / "models"
V2_CONFIGS = ROOT / "configs"
V2_REPORTS = ROOT / "reports"
SCHEMA_PATH = ROOT / "docs" / "input_schema.json"


class V2Error(Exception):
    status_code = 500


class V2NotFound(V2Error):
    status_code = 404


class V2InputError(V2Error):
    status_code = 422


class V2Unavailable(V2Error):
    status_code = 503


def read_json(path: Path) -> Any:
    if not path.exists():
        raise V2Unavailable(f"V2 artifact is unavailable: {path.name}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise V2Unavailable(f"V2 artifact could not be read: {path.name}") from exc


def read_schema() -> dict:
    return read_json(SCHEMA_PATH)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalise_candidate(app: dict) -> dict:
    schema = read_schema()["features"]
    missing = [name for name, spec in schema.items() if spec.get("required") and name not in app]
    if missing:
        raise V2InputError(f"Missing V2 applicant fields: {missing}")
    clean = {}
    for name, spec in schema.items():
        value = app.get(name)
        if spec["type"] == "numeric":
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise V2InputError(f"{name} must be numeric") from exc
            if not np.isfinite(number):
                raise V2InputError(f"{name} must be finite")
            low, high = spec.get("training_min"), spec.get("training_max")
            if (low is not None and number < low) or (high is not None and number > high):
                raise V2InputError(f"{name} must be between {low} and {high}")
            if name in {"Age", "CreditScore", "MonthsEmployed", "NumCreditLines", "LoanTerm"}:
                if number != int(number):
                    raise V2InputError(f"{name} must be a whole number")
                number = int(number)
            clean[name] = number
        else:
            text = str(value)
            categories = spec.get("training_categories", [])
            if text not in categories:
                raise V2InputError(f"{name} must be one of {categories}")
            clean[name] = text
    return clean


def list_models() -> list[dict]:
    models = []
    definitions = [
        ("xgboost", "V2 XGBoost", "xgboost", "original", V2_MODELS / "fairlend_xgboost.joblib", V2_MODELS / "model_metadata.json", True),
        ("ebm", "V2 EBM", "ebm", "challenger", V2_MODELS / "ebm_v2.joblib", V2_MODELS / "ebm_v2_metadata.json", True),
        ("age_excluded_xgboost", "Age-excluded XGBoost", "xgboost", "age_excluded", V2_MODELS / "age_excluded_xgboost.joblib", V2_MODELS / "age_excluded_xgboost_metadata.json", True),
        ("age_excluded_ebm", "Age-excluded EBM", "ebm", "age_excluded", V2_MODELS / "age_excluded_ebm.joblib", V2_MODELS / "age_excluded_ebm_metadata.json", True),
    ]
    mitigated_dir = V2_MODELS / "mitigated"
    if mitigated_dir.exists():
        for meta_path in sorted(mitigated_dir.glob("*_metadata.json")):
            meta = read_json(meta_path)
            candidate_id = meta.get("candidate_id") or meta_path.name.replace("_metadata.json", "")
            kind = meta.get("model_kind", "xgboost")
            joblib_path = mitigated_dir / f"{candidate_id}.joblib"
            definitions.append((candidate_id, meta.get("display_name", candidate_id), kind, meta.get("category", "mitigated"), joblib_path, meta_path, joblib_path.exists()))
    for model_id, label, kind, category, model_path, meta_path, live in definitions:
        if not meta_path.exists():
            continue
        meta = read_json(meta_path)
        models.append({
            "model_id": model_id,
            "label": label,
            "model_kind": kind,
            "category": category,
            "live": live and model_id in ("xgboost","ebm") and model_path.exists(),
            "artifact": model_path.relative_to(ROOT).as_posix() if model_path.exists() else None,
            "threshold": meta.get("threshold", meta.get("decision_threshold")),
            "experimental": bool(meta.get("experimental", category not in ("original",))),
            "production_approved": False,
            "automatic_promotion": False,
        })
    return models


_MODEL_CACHE: dict[str, tuple[Any, dict]] = {}


def get_model(model_id: str) -> tuple[Any, dict]:
    catalogue = {entry["model_id"]: entry for entry in list_models()}
    if model_id not in catalogue:
        raise V2NotFound(f"Unknown V2 model '{model_id}'. Available: {sorted(catalogue)}")
    entry = catalogue[model_id]
    if not entry["live"]:
        raise V2Unavailable(
            f"Model '{model_id}' has published comparison metrics but no serving binary in this deployment. "
            "Choose a live model from /v2/models."
        )
    if model_id in _MODEL_CACHE:
        return _MODEL_CACHE[model_id]
    meta_path = V2_MODELS / "model_metadata.json" if model_id == "xgboost" else (
        V2_MODELS / "ebm_v2_metadata.json" if model_id == "ebm" else
        V2_MODELS / "age_excluded_xgboost_metadata.json" if model_id == "age_excluded_xgboost" else
        V2_MODELS / "age_excluded_ebm_metadata.json" if model_id == "age_excluded_ebm" else
        V2_MODELS / "mitigated" / f"{model_id}_metadata.json"
    )
    model_path = ROOT / entry["artifact"]
    if model_id == "xgboost":
        compat = V2_MODELS / "compat" / "fairlend_xgboost_sklearn190.joblib"
        if compat.exists():
            model_path = compat
    meta = read_json(meta_path)
    artifact_sha = _sha256(model_path)
    try:
        loaded = joblib.load(model_path)
    except Exception as exc:
        raise V2Unavailable(f"Could not load V2 model '{model_id}': {exc}") from exc
    kind = entry["model_kind"]
    if kind == "xgboost":
        normalised = dict(meta)
        normalised.setdefault("features", meta.get("features", []))
        normalised["threshold"] = float(meta.get("threshold", meta.get("decision_threshold", 0.5)))
        normalised.setdefault("model", meta.get("model", meta.get("display_name", f"FairLend V2 {model_id}")))
        normalised.setdefault("project", meta.get("project", "FairLend V2"))
        normalised.setdefault("numeric_features", meta.get("numeric_features", [f for f in normalised["features"] if f in {"Age", "Income", "LoanAmount", "CreditScore", "MonthsEmployed", "NumCreditLines", "InterestRate", "LoanTerm", "DTIRatio"}]))
        normalised.setdefault("categorical_features", meta.get("categorical_features", [f for f in normalised["features"] if f not in normalised["numeric_features"]]))
        model = dice_engine.XGBoostPipelineModel(loaded, normalised)
    else:
        model = loaded
        if not hasattr(model, "threshold") and meta.get("threshold") is not None:
            model.threshold = float(meta["threshold"])
        if not hasattr(model, "threshold"):
            raise V2Unavailable(f"Model '{model_id}' has no decision threshold")
    meta = dict(meta)
    meta["model_sha256"] = artifact_sha
    meta["_model_id"] = model_id
    meta["_label"] = entry["label"]
    meta["_kind"] = kind
    meta["_category"] = entry["category"]
    _MODEL_CACHE[model_id] = (model, meta)
    return model, meta


def _frame(model: Any, applicant: dict) -> pd.DataFrame:
    features = list(model.input_features)
    missing = [name for name in features if name not in applicant]
    if missing:
        raise V2InputError(f"Applicant is missing features required by this model: {missing}")
    return pd.DataFrame([applicant], columns=features)


def score_model(applicant: dict, model_id: str) -> dict:
    clean = _normalise_candidate(applicant)
    model, meta = get_model(model_id)
    frame = _frame(model, clean)
    started = time.perf_counter()
    try:
        proba = model.predict_proba(frame)
        probability = float(np.asarray(proba)[0, 1])
    except Exception as exc:
        raise V2InputError(f"Applicant input cannot be scored by '{model_id}': {exc}") from exc
    latency = (time.perf_counter() - started) * 1000
    if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise V2Error(f"Model '{model_id}' returned an invalid probability")
    threshold = float(model.threshold)
    predicted_class = int(probability >= threshold)
    risk_category = "high" if probability >= threshold else "low"
    raw_probability = None
    if hasattr(model, "predict_raw_proba"):
        try:
            raw_probability = float(model.predict_raw_proba(frame)[0])
        except Exception:
            raw_probability = None
    sha = meta.get("model_sha256")
    return {
        "model_id": model_id,
        "model_name": meta.get("model_name") or meta.get("display_name") or meta.get("model") or f"FairLend V2 {model_id}",
        "model_kind": meta.get("_kind"),
        "category": meta.get("_category"),
        "model_version": meta.get("model_version", f"v2-{meta.get('_kind')}"),
        "model_sha256": sha,
        "default_probability": probability,
        "raw_default_probability": raw_probability,
        "predicted_class": predicted_class,
        "risk_category": risk_category,
        "recommendation": "manual_review",
        "decision_threshold": threshold,
        "inference_time_ms": round(latency, 3),
        "deployment_mode": "academic_demo",
        "production_approved": False,
        "automatic_promotion": False,
        "disclaimer": "Academic credit-risk estimate only. Not a lending decision.",
    }


def score_pair(applicant: dict, primary_model: str = "xgboost") -> dict:
    clean = _normalise_candidate(applicant)
    available = {m["model_id"] for m in list_models()}
    if primary_model not in available:
        raise V2NotFound(f"Unknown V2 model '{primary_model}'")
    xgb = score_model(clean, "xgboost")
    ebm = score_model(clean, "ebm")
    selected = score_model(clean, primary_model) if primary_model not in {"xgboost", "ebm"} else (xgb if primary_model == "xgboost" else ebm)
    return {
        "applicant": clean,
        "primary_model": primary_model,
        "models": {"xgboost": xgb, "ebm": ebm},
        "selected": selected,
    }


def initialize_v2_db() -> None:
    with connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS v2_predictions (
                prediction_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                owner TEXT NOT NULL,
                result_json TEXT NOT NULL
            )
        """)


def record_prediction(result: dict) -> dict:
    initialize_v2_db()
    prediction_id = "FLV2-" + uuid4().hex
    timestamp = datetime.now(timezone.utc).isoformat()
    stored = {"prediction_id": prediction_id, "timestamp": timestamp, **result}
    with connection() as conn:
        conn.execute(
            "INSERT INTO v2_predictions (prediction_id, timestamp, owner, result_json) VALUES (?, ?, ?, ?)",
            (prediction_id, timestamp, owner.get(), json.dumps(stored)),
        )
    return stored


def list_v2_predictions(limit: int = 50) -> list[dict]:
    initialize_v2_db()
    with connection() as conn:
        rows = conn.execute(
            "SELECT prediction_id, timestamp, result_json FROM v2_predictions WHERE owner = ? ORDER BY timestamp DESC LIMIT ?",
            (owner.get(), limit),
        ).fetchall()
    items = []
    for row in rows:
        result = json.loads(row["result_json"])
        selected = result.get("selected", {})
        items.append({
            "prediction_id": row["prediction_id"],
            "timestamp": row["timestamp"],
            "primary_model": result.get("primary_model"),
            "selected": selected,
            "models": {k: v.get("default_probability") for k, v in result.get("models", {}).items()},
        })
    return items


def get_v2_prediction(prediction_id: str) -> dict | None:
    initialize_v2_db()
    with connection() as conn:
        row = conn.execute(
            "SELECT result_json FROM v2_predictions WHERE prediction_id = ? AND owner = ?",
            (prediction_id,owner.get()),
        ).fetchone()
    return json.loads(row["result_json"]) if row else None


def counterfactuals(applicant: dict, model_id: str, num_counterfactuals: int) -> dict:
    clean = _normalise_candidate(applicant)
    model, meta = get_model(model_id)
    model_meta = dict(meta)
    model_meta["model_name"] = meta.get("model_name") or meta.get("display_name") or meta.get("model")
    try:
        result = dice_engine.generate_counterfactuals(
            clean,
            num_counterfactuals=num_counterfactuals,
            model=model,
            metadata=model_meta,
            model_name=model_id,
        )
    except dice_engine.CounterfactualNotApplicable as exc:
        raise V2InputError(str(exc)) from exc
    except dice_engine.CounterfactualError as exc:
        exc.status_code = getattr(exc, "status_code", 422)
        raise
    result["model_id"] = model_id
    return result


def local_ebm_explanation(applicant: dict, model_id: str = "ebm") -> dict:
    clean = _normalise_candidate(applicant)
    model, meta = get_model(model_id)
    if meta.get("_kind") != "ebm" or not all(hasattr(model, attr) for attr in ("ebm", "preprocessor", "calibrator")):
        raise V2InputError(
            "Native local EBM explanation is available for the V2 EBM and age-excluded EBM models only."
        )
    frame = _frame(model, clean)
    core = build_local_explanation(model, frame)
    threshold = float(model.threshold)
    probability = float(core["default_probability"])
    return {
        **core,
        "model_id": model_id,
        "model_name": meta.get("model_name") or meta.get("display_name") or "FairLend V2 EBM",
        "model_sha256": meta.get("model_sha256"),
        "decision_threshold": threshold,
        "predicted_class": int(probability >= threshold),
        "risk_category": "high" if probability >= threshold else "low",
        "explanation_method": "native_ebm_local",
        "disclaimer": "Native EBM term contributions explain the model score; they are not causal claims or lending decisions.",
    }


def report_fairness() -> dict:
    return read_json(V2_REPORTS / "fairness" / "fairness_assessment.json")


def report_fairness_summary() -> dict:
    return read_json(V2_REPORTS / "fairness" / "fairness_summary.json")


def report_age_sensitivity() -> dict:
    return read_json(V2_REPORTS / "fairness" / "age_sensitivity.json")


def report_recourse() -> dict:
    return {
        "improvement": read_json(V2_REPORTS / "mitigation" / "recourse_improvement.json"),
        "fairness": read_json(V2_REPORTS / "fairness" / "recourse_fairness.json"),
        "policy": read_json(V2_CONFIGS / "fairness_policy.json").get("recourse", {}),
    }


def report_mitigation() -> dict:
    return read_json(V2_REPORTS / "mitigation" / "mitigation_report.json")


def report_pareto() -> dict:
    return read_json(V2_REPORTS / "mitigation" / "pareto_frontier.json")


def report_ebm_global() -> dict:
    return read_json(V2_REPORTS / "ebm_v2" / "global_explanation.json")


def report_ebm_interactions() -> dict:
    return read_json(V2_REPORTS / "ebm_v2" / "interactions.json")


def report_ebm_curves() -> dict:
    return read_json(V2_REPORTS / "ebm_v2" / "feature_effect_curves.json")


def report_ebm_local_sample() -> dict:
    return read_json(V2_REPORTS / "ebm_v2" / "sample_local_explanation.json")


def governance_report():
    return dict(production_approved=False, promotion_allowed=False, approval_status="promotion_blocked", serving_mode="academic_demo")

def _compact_fairness() -> dict:
    assessment = report_fairness()
    compact = {}
    for model_id, block in assessment.get("models", {}).items():
        fairness = block.get("fairness", {})
        compact[model_id] = {
            "display_name": block.get("display_name"),
            "metrics": block.get("predictive_metrics", {}),
            "attributes": {
                attr: {
                    "metrics": detail.get("metrics", {}),
                    "groups": {
                        label: {
                            "sample_size": g.get("sample_size"),
                            "selection_rate_favourable": g.get("selection_rate_favourable"),
                            "true_positive_rate_favourable": g.get("true_positive_rate_favourable"),
                            "observed_default_rate": g.get("observed_default_rate"),
                        }
                        for label, g in detail.get("groups", {}).items()
                    },
                }
                for attr, detail in fairness.items()
            },
            "flags": block.get("fairness_flags", []),
        }
    return {
        "policy": assessment.get("policy", {}).get("thresholds"),
        "models": compact,
        "flags": assessment.get("flags", []),
        "recommendations": assessment.get("recommendations", []),
        "limitations": assessment.get("limitations", []),
    }


def _compact_mitigation() -> dict:
    report = report_mitigation()
    candidates = []
    for item in report.get("candidates", []):
        candidates.append({
            "candidate_id": item.get("candidate_id"),
            "display_name": item.get("display_name"),
            "family": item.get("family"),
            "category": item.get("category"),
            "attribute": item.get("attribute"),
            "metrics": item.get("metrics"),
            "worst_disparity": item.get("worst_disparity"),
            "worst_calibration_error": item.get("worst_calibration_error"),
            "policy_compliance": item.get("policy_compliance"),
            "calibration": item.get("calibration"),
        })
    return {
        "thresholds": report.get("thresholds"),
        "evaluation_protocol": report.get("evaluation_protocol"),
        "candidates": candidates,
        "pareto_frontier": report.get("pareto_frontier"),
        "policy_satisfying_candidates": report.get("policy_satisfying_candidates"),
        "recommendations": report.get("recommendations"),
        "limitations": report.get("limitations"),
        "automatic_promotion": report.get("automatic_promotion", False),
        "backend_frontend_gemini": report.get("backend_frontend_gemini"),
    }


def _compact_recourse() -> dict:
    data = report_recourse()
    improvement = data.get("improvement", {})
    result = {}
    for stage in ("before", "after"):
        result[stage] = {}
        for model_id, block in improvement.get(stage, {}).items():
            result[stage][model_id] = {
                key: value
                for key, value in block.items()
                if key not in {"applicants"}
            }
    return {"policy": data.get("policy"), "improvement": result, "methodology": improvement.get("methodology")}


def assistant_context(prediction: dict | None = None, explanation: dict | None = None) -> dict:
    context = {
        "project": "FairLend V2",
        "evaluation_label": "exploratory_test_comparison",
        "fresh_independent_data_available": False,
        "automatic_promotion": False,
        "fairness": _compact_fairness(),
        "mitigation": _compact_mitigation(),
        "recourse": _compact_recourse(),
        "ebm_global_top_features": report_ebm_global().get("feature_importance", [])[:8],
        "ebm_interactions": [
            {"term": item.get("term"), "features": item.get("features"), "importance": item.get("importance")}
            for item in report_ebm_interactions().get("interactions", [])
        ],
        "governance": {
            "production_approved": False,
            "approval_status": governance_report()["approval_status"],
            "policy_satisfying_candidates": report_mitigation().get("policy_satisfying_candidates", []),
            "thresholds_unchanged": report_mitigation().get("thresholds_unchanged", True),
        },
    }
    if prediction:
        allowed = {"primary_model", "models"}
        context["current_prediction"] = {key: prediction[key] for key in prediction if key in allowed}
    if explanation:
        context["current_explanation"] = explanation
    return context


def assistant_status():
    return {"gemini_configured": bool(os.getenv("GEMINI_API_KEY") and os.getenv("GEMINI_MODEL"))}


def _pct(value: Any, digits: int = 1) -> str:
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "n/a"


def _num(value: Any, digits: int = 3) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def _local_grounded_reply(message: str, context: dict) -> str:
    text = message.lower()
    fair = context.get("fairness", {})
    models = fair.get("models", {})
    parts: list[str] = []
    if any(word in text for word in ["risk", "probab", "score", "applicant", "predict", "why", "ebm", "compare", "dice", "counterfactual", "explain", "this application"]):
        prediction = context.get("current_prediction")
        if prediction:
            for name, result in prediction.get("models", {}).items():
                parts.append(
                    f"{name.upper()} estimates {_pct(result.get('default_probability'))} default probability "
                    f"(threshold {_num(result.get('decision_threshold'))}, risk {result.get('risk_category')}, class {result.get('predicted_class')})."
                )
            explanation = context.get("current_explanation") or {}
            terms = explanation.get("terms") or []
            if terms:
                top = "; ".join(
                    f"{item.get('term')} {'+' if float(item.get('contribution_logit', 0)) > 0 else ''}{_num(item.get('contribution_logit'))} logit"
                    for item in terms[:5]
                )
                parts.append(f"Top native EBM contributions: {top}. These explain the model score, not causation.")
            scenarios = explanation.get("scenarios") or []
            if scenarios:
                first = scenarios[0]
                parts.append(
                    f"DiCE scenario 1 for {prediction.get('primary_model')} changes {', '.join(first.get('changed_features', []))} and lowers the probability to {_pct(first.get('revised_probability'))}."
                )
        else:
            parts.append("No live prediction is selected in this conversation. Score an application on the Prediction page first, then ask again.")
    if any(word in text for word in ["fair", "bias", "age", "income", "disparit", "equal"]):
        for model_id in ["xgboost", "ebm"]:
            block = models.get(model_id, {})
            attrs = block.get("attributes", {})
            age = attrs.get("Age", {}).get("metrics", {})
            income = attrs.get("Income", {}).get("metrics", {})
            parts.append(
                f"{model_id.upper()} Age demographic parity difference is {_num(age.get('demographic_parity_difference'))} "
                f"and equalized odds difference is {_num(age.get('equalized_odds_difference'))}; Income values are "
                f"{_num(income.get('demographic_parity_difference'))} and {_num(income.get('equalized_odds_difference'))}."
            )
        parts.append(f"The fairness report records {len(fair.get('flags', []))} policy flags. Disparities are statistical findings, not proof of causation.")
    if any(word in text for word in ["mitigat", "reweight", "equalized", "hpo", "pareto", "candidate"]):
        mit = context.get("mitigation", {})
        candidates = mit.get("candidates", [])
        parts.append(f"The mitigation report compares {len(candidates)} candidates on exploratory test metrics.")
        pareto = report_pareto()["frontier"]
        if pareto and isinstance(pareto[0], dict):
            parts.append("Pareto-optimal candidates: " + ", ".join(str(item.get("candidate_id")) for item in pareto) + ".")
        for cid in ["xgboost_reweight_joint", "ebm_constrained_hpo_joint", "xgboost_equalized_odds_joint", "ebm_equalized_odds_joint"]:
            item = next((c for c in candidates if c.get("candidate_id") == cid), None)
            if item:
                parts.append(
                    f"{cid}: ROC-AUC {_num(item.get('metrics', {}).get('roc_auc'))}, worst disparity {_num(item.get('worst_disparity'))}, "
                    f"policy breaches {item.get('policy_compliance', {}).get('breach_count')}."
                )
        parts.append(f"Policy-satisfying candidates: {mit.get('policy_satisfying_candidates') or 'none'}. Thresholds were not relaxed.")
    if any(word in text for word in ["recourse", "counterfactual", "dice", "action"]):
        after = context.get("recourse", {}).get("improvement", {}).get("after", {})
        for model_id in ["xgboost", "ebm", "ebm_constrained_hpo_joint"]:
            block = after.get(model_id)
            if block:
                parts.append(
                    f"{model_id} recourse: availability {_pct(block.get('availability_rate'))}, "
                    f"average cost {_num(block.get('average_recourse_cost'))}, robustness {_num(block.get('mean_robustness'))}, "
                    f"availability gap {_num(block.get('availability_gap'))}, cost gap {_num(block.get('average_cost_gap'))}."
                )
        parts.append("Inconclusive searches are reported separately and are not labelled proven absence.")
    if any(word in text for word in ["model", "compare", "performance", "auc", "f1", "brier", "calibrat"]):
        for model_id in ["xgboost", "ebm"]:
            metrics = models.get(model_id, {}).get("metrics", {})
            parts.append(
                f"{model_id.upper()}: ROC-AUC {_num(metrics.get('roc_auc'))}, PR-AUC {_num(metrics.get('pr_auc'))}, "
                f"F1 {_num(metrics.get('f1'))}, Brier {_num(metrics.get('brier_score'))}, log loss {_num(metrics.get('log_loss'))}."
            )
    if any(word in text for word in ["govern", "approv", "promot", "registry", "deploy"]):
        gov = context.get("governance", {})
        parts.append(
            f"Governance status is {gov.get('approval_status')}. Production approved: {gov.get('production_approved')}. "
            f"Automatic promotion is disabled and policy-satisfying candidates are {gov.get('policy_satisfying_candidates') or 'none'}."
        )
    if not parts:
        parts.append("I can explain the current prediction, EBM terms, DiCE scenarios, fairness metrics, mitigation trade-offs, recourse results or governance status using the live backend reports.")
        parts.append("Ask a specific question, for example: 'Why is this applicant higher risk?' or 'Compare Age fairness for XGBoost and EBM'.")
    return " ".join(parts)


def assistant_chat(request):
    from fairlend_assistant_demo import generate_text
    prediction = None
    explanation = None
    if request.prediction_id:
        prediction = get_v2_prediction(request.prediction_id)
        if not prediction:
            raise V2NotFound("Prediction unavailable")
        explanation = local_ebm_explanation(prediction["applicant"])
    message = request.message.lower()
    if request.history and re.search(r"^(why|how so|and |what about|how about|tell me more|what does that|explain that|which one)", message.strip()):
        previous = next((m.content for m in reversed(request.history) if m.role == "user"), "")
        message += " " + previous.lower()
    if prediction and any(k in message for k in ("dice", "counterfactual", "explain this prediction")):
        primary = prediction["primary_model"]
        if prediction["selected"]["predicted_class"]:
            try:
                explanation["scenarios"] = counterfactuals(prediction["applicant"], primary, 3)["scenarios"]
            except (V2Error, dice_engine.CounterfactualError):
                explanation["scenarios"] = []
    context = assistant_context(prediction, explanation)
    reply = _local_grounded_reply(message, context)
    if any(word in message for word in ("approve", "reject", "deny", "eligible", "lend to")):
        reply = "I cannot make lending decisions. This workspace requires human review."
    if "dice" in message or "counterfactual" in message:
        reply += " DiCE searches permitted feature changes for a score below the model threshold. Scenarios are hypothetical."
    if "ebm" in message:
        reply += " EBM adds feature effects and interactions to a base logit before probability calibration."
    if not assistant_status()["gemini_configured"]:
        return {"reply": reply, "mode": "Local report - Gemini credentials missing"}

    # The model can select and organize verified sentences. Neither personal
    # inputs, user text, nor numerical results are sent to the provider.
    sentences = reply.split(". ")
    topics = [t for t in ("compare", "risk", "fairness", "age", "income", "ebm", "dice", "mitigation", "recourse") if t in message]
    outlines = [re.sub(r"[+-]?\d+(?:\.\d+)?%?", "[value]", sentence) for sentence in sentences]
    try:
        selection = generate_text(
            "Build a concise response for the requested topics by choosing relevant sentence indices in logical order. "
            "Return only a JSON array of unique zero-based indices. Include both models when comparing. "
            + json.dumps({"topics": topics, "sentences": outlines})
        )
        order = json.loads(selection.strip().removeprefix("```json").removesuffix("```"))
        if (isinstance(order, list) and order and len(set(order)) == len(order)
                and all(type(i) is int and 0 <= i < len(sentences) for i in order)):
            answer = ". ".join(sentences[i].rstrip(".") for i in order) + "."
            return {"reply": answer, "mode": "Gemini - verified facts"}
    except Exception:
        pass
    return {"reply": reply, "mode": "Local report - Gemini unavailable"}
