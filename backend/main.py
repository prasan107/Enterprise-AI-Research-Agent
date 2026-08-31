"""
FastAPI application entrypoint.

Step 1: mounts only the research router, calls init_db() on startup so
the SQLite file + tables exist before any request comes in.
"""
from fastapi import FastAPI
from backend.db.database import init_db
from backend.api.research import router as research_router

app = FastAPI(title="Enterprise AI Research Agent", version="0.1.0")


@app.on_event("startup")
def on_startup():
    init_db()


@app.get("/health")
def health():
    return {"status": "ok"}


app.include_router(research_router)
