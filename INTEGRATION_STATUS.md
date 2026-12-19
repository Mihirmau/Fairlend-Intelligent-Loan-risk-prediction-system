# FairLend V2 integration
- Fetched origin. All three upstream tips are ancestors of integration at 383cba6. Reusing neighboring V2 React and FastAPI implementations.
- Adapted model loading, V2 validation, scoped history and report APIs. Both artifacts scored locally. Using backend-only Gemini fact ordering with local fallback.
- 37 upstream regression tests passed. Live API verified scoring, EBM terms, history-backed chat and three DiCE scenarios per model. React workspace connected.
- Production bundle passed. Chromium traversed 6 views at 1400 and 390 px including model scoring, DiCE, history, assistant, all effect selectors, both audits and 18 comparison rows.
- Final checks passed. 38 Python tests, 1 Vitest test, code-split production build and both Chromium viewport journeys passed. Gemini provider unavailable without GEMINI_API_KEY and GEMINI_MODEL. Verified local fallback, timeout handling and isolation of browser histories.
- Only the two baseline artifacts are exposed for scoring. No model promotion or external deployment. MLflow training and tracking code remains unchanged.

## Local launch
Use Python 3.13 with requirements-api.txt and Node 22. Run npm ci and npm run build in frontend, then python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 from the project root. The server serves the built UI and API together. For separate hosting set VITE_API_BASE_URL at build time and FRONTEND_ORIGINS on the server. Supply Gemini settings through the backend environment only.
History is scoped by browser workspace and stored locally in runtime/predictions.db. Use de-identified data. Workspace keys are not user accounts. Restrict access and establish retention controls before shared use.
