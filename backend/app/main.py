# backend/app/main.py
from fastapi import FastAPI
# explicit import of the router module
from backend.app.routers.parse import router as parse_router
from backend.app.routers.match import router as match_router
import logging

app = FastAPI(title="Resume Matcher Backend")
logger = logging.getLogger("uvicorn")

app.include_router(parse_router)
app.include_router(match_router)

@app.get("/")
def health():
    return {"ok": True}

@app.on_event("startup")
async def startup_event():
    # warm up heavy services so first API call is fast
    try:
        from backend.app.services.matcher import get_model, load_index
        logger.info("Warming up model and index...")
        _ = get_model()   # loads sentence-transformers model once
        load_index()      # loads existing FAISS index (if present)
        logger.info("Warmup complete.")
    except Exception as e:
        logger.exception("Warmup error (continuing): %s", e)

