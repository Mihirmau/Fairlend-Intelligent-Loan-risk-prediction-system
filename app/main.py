import os
import hashlib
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


app = FastAPI(title="FairLend V2", lifespan=lifespan)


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


app.add_middleware(CORSMiddleware, allow_origins=os.getenv("FRONTEND_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173").split(","),
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type", "X-Workspace"])
app.include_router(router)
dist = service.ROOT / "frontend/dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True))
