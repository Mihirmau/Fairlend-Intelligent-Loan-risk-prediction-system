"""Serve fictional Fairlend explanations.

Install with: py -3.12 -m pip install fastapi uvicorn
Run from this directory: py -3.12 -m uvicorn fairlend_assistant_api:app
Open http://127.0.0.1:8000/docs to try the endpoint.
Set GEMINI_API_KEY and GEMINI_MODEL before starting the server for live summaries.
"""

import logging
from typing import Literal
from urllib.error import URLError

from fastapi import FastAPI, Response
from pydantic import BaseModel

from fairlend_assistant_demo import DEMO_OUTPUT, gemini_summary, local_summary


app = FastAPI(title="Fairlend Assistant Demo")
logger = logging.getLogger(__name__)


class ExplanationResponse(BaseModel):
    source: Literal["local_template", "gemini"]
    summary: str
    is_demo: Literal[True] = True
    warning: str | None = None


@app.post("/api/assistant/demo", response_model=ExplanationResponse)
def explain_demo(
    response: Response,
    use_gemini: bool = False,
    no_scenario: bool = False,
) -> ExplanationResponse:
    """Summarize a fixed fictional prediction and its example explanations."""
    response.headers["Cache-Control"] = "no-store"
    output = {**DEMO_OUTPUT, "dice": None} if no_scenario else DEMO_OUTPUT
    warning = None

    if use_gemini:
        try:
            return ExplanationResponse(source="gemini", summary=gemini_summary(output))
        except (URLError, TimeoutError, ValueError) as error:
            logger.warning("Gemini demo summary failed (%s)", type(error).__name__)
            warning = "Gemini is unavailable. Showing the local summary."

    return ExplanationResponse(
        source="local_template",
        summary=local_summary(output),
        warning=warning,
    )

