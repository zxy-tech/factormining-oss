"""Clean open-source FastAPI server powering AlphaLens Modified frontend & local factor research."""
from __future__ import annotations
import os
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from ..security.auth import TokenAuthenticator
from .api_alphalens import create_alphalens_router, default_alphalens_adapter

_adapter = None
_auth = TokenAuthenticator.from_env()

def get_alphalens_adapter():
    global _adapter
    if _adapter is None:
        _adapter = default_alphalens_adapter()
    return _adapter

def configure_alphalens_adapter(custom):
    global _adapter
    _adapter = custom
    return _adapter

app = FastAPI(title="factormining-oss", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def rbac_middleware(request: Request, call_next):
    if _auth.enabled:
        ok, code, msg, _ = _auth.authorize(
            request.method, request.url.path,
            authorization=request.headers.get("authorization"),
            api_key=request.headers.get("x-api-key"),
            query_token=request.query_params.get("token"),
        )
        if not ok:
            return JSONResponse(status_code=code, content={"error": msg})
    return await call_next(request)

@app.get("/api/v1/health")
def health():
    return {"status": "ok", "app": "factormining-oss", "api_version": "1.0"}

app.include_router(create_alphalens_router(get_alphalens_adapter))

DIST_DIR = Path(__file__).resolve().parents[2] / "frontend" / "alphalens" / "dist"
if DIST_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(DIST_DIR), html=True), name="alphalens")
