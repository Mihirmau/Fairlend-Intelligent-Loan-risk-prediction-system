# FairLend interface upgrade
- Inspected the V2 React pages, scoring and report contracts, financial constraints and local server. Existing assistant and artifacts retained.
- Six synthetic profiles prepared for dual-model validation.
- Verified all profiles. B, C and E exceed both thresholds. A, D and F fall below both. DiCE returns three candidates per high-risk model. Added realistic effort checks and separate-host configurations.
- Live dashboard, guided navigation, applicant comparison, three-step form, risk gauges, local contributions and policy-limited slider simulator implemented. All 38 Python regressions passed.
- Implemented responsive light and dark styles, dashboard, recourse education, interactive model lab, glossary and walkthrough. Preparing production browser checks.
- Production build and Vitest passed. Checked all six profiles, both audit models, all 16 curves, all 18 candidates, history, tour and assistant entry point. Inspected desktop and phone screenshots. Corrected wrapped rates and added a sticky mobile score summary.
- Final Playwright journeys passed at 390, 820 and 1440 px, including score changes and reset, invalid age, saved and unsaved scores, educational simulation and hash navigation. No live Gemini messages sent. No external deployment.

## Run and verify
Install requirements-api.txt in a compatible Python environment. From frontend run npm ci and npm run build. From the repository root run python -m uvicorn app.main:app --host 127.0.0.1 --port 8000. With existing backend settings, supply --env-file .env and install python-dotenv. For browser checks install Playwright and Chromium, then run python tests/browser_upgrade.py. CHROMIUM_PATH optionally selects an existing Chromium executable.

## Hosting preparation
Use frontend as the Vercel root and set VITE_API_BASE_URL to the HTTPS origin of the API. The Render blueprint uses the repository root. Set FRONTEND_ORIGINS to the exact frontend origin without a trailing slash. Configure Gemini only in backend settings. The local SQLite file needs persistent storage to survive host replacement. Use de-identified inputs and restrict access. No public deployment, model promotion or change to training artifacts.
