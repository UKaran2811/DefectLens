from contextlib import asynccontextmanager
from fastapi import FastAPI
from ..db import init_db
from .routes.inspections import router

@asynccontextmanager
async def lifespan(app):
    init_db()
    yield

app = FastAPI(title="VisionForge", lifespan=lifespan)
app.include_router(router)

@app.get("/api/v1/health")
def health():
    return {"status": "ok"}
