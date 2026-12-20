# FairLend hosting

The React app runs on Vercel. The Render blueprint runs a single FastAPI process with both saved models. These instructions target the research demo. They do not authorize lending decisions.

## Before publishing

Use the same reviewed commit on feature/system-integration for both services. Reserve the frontend origin in Vercel before configuring Render. Use the free Render web service without a disk. SQLite history is temporary and can disappear on sleep, restart or redeploy. Allow a cold start after inactivity. Auto-deploys are off on Render.

Use synthetic or de-identified inputs. Browser workspace IDs separate history but are not user authentication. Restrict access to both services before using confidential data. CORS does not prevent direct API calls. Protect the public assistant with authentication and rate limits before opening it to untrusted users. Set provider quotas and review data retention.

## Render

1. Create a Blueprint from the repository root using render.yaml. Confirm the integration branch and Free plan. Set FRONTEND_ORIGINS to the exact HTTPS frontend origin. Separate additional trusted origins with commas. Do not use a wildcard.
2. Set GEMINI_API_KEY in Render's secret settings. GEMINI_MODEL defaults to gemini-3.5-flash-lite. Never put the key in Vercel, Git or browser code.
3. Check /healthz after startup and /v2/status for both models. Use the Render service's public HTTPS origin for the next step. The runtime uses ephemeral runtime/predictions.db. Do not upload local history, training data or .env.
4. If the frontend origin changes, update FRONTEND_ORIGINS and restart Render. Preview domains are separate origins.

## Vercel

1. Import the same repository and set the Root Directory to frontend. Select the same branch and Node 22. Use the build settings from frontend/vercel.json.
2. Set VITE_API_BASE_URL to the public Render HTTPS origin without /v2. Rebuild after environment changes. The deployment build rejects missing or malformed origins.
3. Check Overview, score synthetic applicant B, inspect the scenarios and reopen History after refreshing. Confirm both models are shown. Check the assistant's live or local label. Confirm that History shows the temporary storage warning.

## Local checks

Use Python 3.13 with requirements-api.txt. Use the full training environment for the ML regression suite. Run npm ci, npm test and npm run build from frontend. Start python -m uvicorn app.main:app from the root. Local development can leave VITE_API_BASE_URL blank and use the built-in Vite proxy. For separate hosting tests run python -m unittest discover -s tests -p test_hosting.py.
