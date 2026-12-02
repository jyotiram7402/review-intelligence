from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from review_intel import __version__
from review_intel.api.routes import router
from review_intel.config import Settings, load_settings
from review_intel.pipeline import ReviewIntelligencePipeline


def create_app(
    pipeline: ReviewIntelligencePipeline | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app.state.pipeline is None:
            from review_intel.factory import build_pipeline

            app.state.pipeline = build_pipeline(settings or load_settings())
        yield

    app = FastAPI(
        title="Review Intelligence API",
        description="Authenticity screening, aspect-based sentiment, ad generation and "
        "complaint prioritization for multimodal customer reviews.",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.pipeline = pipeline
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app
