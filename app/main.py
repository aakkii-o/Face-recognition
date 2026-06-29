from contextlib import asynccontextmanager
from fastapi import FastAPI
from loguru import logger

from app.api.routes.faces import router
from app.core.db import AsyncSessionLocal
from app.services.vector_store import bootstrap


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Startup: bootstrapping pgvector schema …")
    async with AsyncSessionLocal() as session:
        await bootstrap(session)
    logger.info("Ready.")
    yield
    logger.info("Shutdown.")


app = FastAPI(
    title="Face Detection API",
    description="MTCNN detection · ArcFace 512-d embedding · pgvector storage",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router, prefix="/api/v1")


@app.get("/health", tags=["Health"])
async def health():
    return {"status": "ok"}
