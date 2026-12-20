"""FairLend V2 API: live XGBoost/EBM scoring, DiCE, EBM explanations, fairness, mitigation and assistant."""
from __future__ import annotations

import os

from fastapi import APIRouter, HTTPException, Query

from app.schemas import (
    V2AssistantRequest,
    V2CounterfactualRequest,
    V2EbmLocalRequest,
    V2PredictionRequest,
    V2WhatIfRequest,
)
from app.services import v2_service as service

router = APIRouter(prefix="/v2", tags=["FairLend V2"])


def _fail(exc: Exception):
    status = getattr(exc, "status_code", 500)
    raise HTTPException(status_code=status, detail=str(exc) if status < 500 else "Service unavailable") from exc


@router.get("/status")
def v2_status():
    models = service.list_models()
    return {
        "status": "ready",
        "temporary_history": os.getenv("FAIRLEND_TEMPORARY_HISTORY") == "true",
        "live_model_count": sum(1 for m in models if m["live"]),
        "published_candidate_count": len(service.list_models()),
        "production_approved": False,
        "assistant": service.assistant_status(),
    }


@router.get("/schema")
def v2_schema():
    try:
        return service.read_schema()
    except Exception as exc:
        _fail(exc)


@router.get("/models")
def v2_models():
    return {
        "models": service.list_models(),
        "comparison_candidate_count": len(service.list_models()),
        "note": "Live models can score applicants. Only baseline XGBoost and challenger EBM support live scoring.",
    }


@router.post("/predict")
def v2_predict(request: V2PredictionRequest):
    try:
        result = service.score_pair(request.applicant.model_dump(), request.model_id)
        stored = service.record_prediction(result)
        return stored
    except Exception as exc:
        _fail(exc)


@router.post("/what-if")
def v2_what_if(request: V2WhatIfRequest):
    try:
        return service.score_pair(request.applicant.model_dump(), request.model_id)
    except Exception as exc:
        _fail(exc)


@router.post("/counterfactuals")
def v2_counterfactuals(request: V2CounterfactualRequest):
    try:
        result = service.counterfactuals(
            request.applicant.model_dump(),
            request.model_id,
            request.num_counterfactuals,
        )
        from recourse_fairness import feasible_change_summary
        policy = service.read_json(service.V2_CONFIGS / "fairness_policy.json")["recourse"]
        for scenario in result["scenarios"]:
            _, scenario["effort"] = feasible_change_summary(
                request.applicant.model_dump(), scenario["modified_attributes"], policy
            )
        return result
    except Exception as exc:
        _fail(exc)


@router.get("/predictions")
def v2_predictions(limit: int = Query(50, ge=1, le=200)):
    return {"predictions": service.list_v2_predictions(limit)}


@router.get("/predictions/{prediction_id}")
def v2_prediction_detail(prediction_id: str):
    result = service.get_v2_prediction(prediction_id)
    if result is None:
        raise HTTPException(404, "V2 prediction not found")
    return result


@router.post("/ebm/explain/local")
def v2_ebm_local(request: V2EbmLocalRequest):
    try:
        return service.local_ebm_explanation(request.applicant.model_dump(), request.model_id)
    except Exception as exc:
        _fail(exc)


@router.get("/ebm/explain/global")
def v2_ebm_global():
    try:
        payload = service.report_ebm_global()
        return {**payload, "model_id": "ebm", "production_approved": False}
    except Exception as exc:
        _fail(exc)


@router.get("/ebm/explain/interactions")
def v2_ebm_interactions():
    try:
        payload = service.report_ebm_interactions()
        return {**payload, "model_id": "ebm", "production_approved": False}
    except Exception as exc:
        _fail(exc)


@router.get("/ebm/explain/curves")
def v2_ebm_curves():
    try:
        return service.report_ebm_curves()
    except Exception as exc:
        _fail(exc)


@router.get("/ebm/explain/curves/{feature_name}")
def v2_ebm_curve(feature_name: str):
    try:
        payload = service.report_ebm_curves()
        curves = payload.get("curves", {})
        if feature_name not in curves:
            raise HTTPException(404, f"Feature effect unavailable: {feature_name}")
        return {
            "feature": feature_name,
            "curve": curves[feature_name],
            "feature_count": payload.get("feature_count", len(curves)),
            "missing_values_note": payload.get("missing_values_note"),
        }
    except HTTPException:
        raise
    except Exception as exc:
        _fail(exc)


@router.get("/ebm/sample-local")
def v2_ebm_sample_local():
    try:
        return service.report_ebm_local_sample()
    except Exception as exc:
        _fail(exc)


@router.get("/fairness/assessment")
def v2_fairness_assessment():
    try:
        return service.report_fairness()
    except Exception as exc:
        _fail(exc)


@router.get("/fairness/summary")
def v2_fairness_summary():
    try:
        return service.report_fairness_summary()
    except Exception as exc:
        _fail(exc)


@router.get("/fairness/age-sensitivity")
def v2_age_sensitivity():
    try:
        return service.report_age_sensitivity()
    except Exception as exc:
        _fail(exc)


@router.get("/fairness/recourse")
def v2_recourse():
    try:
        return service.report_recourse()
    except Exception as exc:
        _fail(exc)


@router.get("/mitigation")
def v2_mitigation():
    try:
        return service.report_mitigation()
    except Exception as exc:
        _fail(exc)


@router.get("/mitigation/pareto")
def v2_pareto():
    try:
        return service.report_pareto()
    except Exception as exc:
        _fail(exc)


@router.get("/governance")
def v2_governance():
    try:
        return service.governance_report()
    except Exception as exc:
        _fail(exc)


@router.get("/assistant/status")
def v2_assistant_status():
    return service.assistant_status()


@router.get("/assistant/context")
def v2_assistant_context():
    try:
        return service.assistant_context()
    except Exception as exc:
        _fail(exc)


@router.post("/assistant/chat")
def v2_assistant_chat(request: V2AssistantRequest):
    try:
        return service.assistant_chat(request)
    except Exception as exc:
        _fail(exc)


@router.get("/comparison")
def comparison():
    return service.read_json(service.V2_REPORTS / "mitigation" / "model_comparison.json")
