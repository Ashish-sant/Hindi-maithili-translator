"""
app.py
FastAPI backend + frontend server for the Hindi <-> Maithili translation
project. Serves the static frontend (../frontend) AND the translation API
from a single process — one deployment, one URL, no CORS complexity.

Endpoints:
  GET  /                     -> frontend (index.html and all pages/assets)
  GET  /health                -> health check (JSON, used by uptime checks)
  POST /translate              -> {"text": "...", "direction": "hin2mai"|"mai2hin"} -> {"translation": "..."}
  GET  /metrics/{direction}    -> saved evaluation metrics for that direction
"""
import json

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from inference import TranslationService

app = FastAPI(
    title="Hindi-Maithili Translation API",
    description="Knowledge-graph-enhanced seq2seq translation between Hindi and Maithili.",
    version="1.0.0",
)

# Same-origin now (frontend is served by this same app), but kept permissive
# in case the API is ever called from a different origin during development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Loaded once at startup, kept in memory for the life of the process.
service: TranslationService | None = None


@app.on_event("startup")
def init_service():
    # Cheap: does NOT load model weights yet. Each direction's model loads
    # lazily on its first /translate request (see inference.py) to keep
    # peak memory low on constrained free hosting.
    global service
    service = TranslationService()
    print("Service initialized (models load lazily on first request).")


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500, description="Text to translate")
    direction: str = Field(..., description="'hin2mai' or 'mai2hin'")


class TranslateResponse(BaseModel):
    translation: str
    direction: str
    source: str


@app.get("/health")
def health():
    loaded = list(service._engines.keys()) if service else []
    return {"status": "ok", "service_ready": service is not None, "models_loaded": loaded}


@app.post("/translate", response_model=TranslateResponse)
def translate(req: TranslateRequest):
    if service is None:
        raise HTTPException(status_code=503, detail="Models still loading, try again shortly.")

    if req.direction not in ("hin2mai", "mai2hin"):
        raise HTTPException(status_code=400, detail="direction must be 'hin2mai' or 'mai2hin'")

    try:
        result = service.translate(req.text, req.direction)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Translation failed: {e}")

    return TranslateResponse(translation=result, direction=req.direction, source=req.text)


# /translate only accepts POST. Without this route, a GET (or PUT/PATCH/DELETE)
# to /translate falls through to the static-file mount registered last, which
# answers 404. Returning 405 with an Allow header is the correct HTTP behaviour.
@app.api_route("/translate", methods=["GET", "PUT", "PATCH", "DELETE"], include_in_schema=False)
def translate_wrong_method():
    raise HTTPException(
        status_code=405,
        detail="Method not allowed. Use POST /translate.",
        headers={"Allow": "POST"},
    )


@app.get("/metrics/{direction}")
def get_metrics(direction: str):
    if direction not in ("hin2mai", "mai2hin"):
        raise HTTPException(status_code=400, detail="direction must be 'hin2mai' or 'mai2hin'")
    try:
        with open(f"artifacts/metrics_{direction}.json", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Metrics file not found")


# IMPORTANT: this must be the LAST thing registered. FastAPI checks routes in
# the order they were added — since this mount claims "/" and everything
# under it, any API route defined AFTER this point would be unreachable
# (the static file handler would try to match it first and 404).
app.mount("/", StaticFiles(directory="../frontend", html=True), name="frontend")
