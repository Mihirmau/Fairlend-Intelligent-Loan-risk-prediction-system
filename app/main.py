import os
import hashlib
from urllib.parse import urlsplit
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.routers.v2 import router
from app.services import v2_service as service


@asynccontextmanager
async def lifespan(app):
    service.initialize_v2_db()
    for name in ("xgboost", "ebm"):
        service.get_model(name)
    yield


def allowed_origins():
    configured = os.environ.get("FRONTEND_ORIGINS", "")
    hosted = os.environ.get("RENDER") == "true"
    if not configured and not hosted:
        return ["http://127.0.0.1:5173", "http://localhost:5173"]
    origins = [v.strip().rstrip("/") for v in configured.split(",")]
    for value in origins:
        url = urlsplit(value)
        schemes = {"https"} if hosted else {"https", "http"}
        if (url.scheme not in schemes or not url.hostname or url.username is not None
                or url.path or url.query or url.fragment or "*" in value
                or any(c.isspace() for c in value)):
            raise RuntimeError("Set FRONTEND_ORIGINS to comma-separated frontend origins")
    return origins


app = FastAPI(title="FairLend V2", lifespan=lifespan)


@app.get("/healthz", include_in_schema=False)
def health():
    # Lifespan finishes loading both models before the server accepts traffic.
    return {"status": "ready"}


@app.middleware("http")
async def scope_history(request: Request, call_next):
    key = request.headers.get("X-Workspace", "")
    if request.url.path.startswith(("/v2/predict", "/v2/assistant/chat")) and len(key) < 32:
        return JSONResponse({"detail": "Workspace key required"}, status_code=401)
    token = service.owner.set(hashlib.sha256(key.encode()).hexdigest())
    try:
        response = await call_next(request)
        if request.url.path.startswith("/v2/"):
            response.headers["Cache-Control"] = "no-store"
        return response
    finally:
        service.owner.reset(token)


app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins(),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-Workspace"],
)
app.include_router(router)
dist = service.ROOT / "frontend/dist"
if dist.is_dir() and os.environ.get("RENDER") != "true":
    app.mount("/", StaticFiles(directory=dist, html=True))
