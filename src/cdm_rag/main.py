from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from fastapi import FastAPI
from cdm_rag.api.dependencies import create_answer_service
from cdm_rag.api.routes import router
from cdm_rag.config import get_settings
from cdm_rag.retrieval.answer_service import AnswerService


def create_app(
    answer_service: AnswerService | None = None,
) -> FastAPI:
    """Create the FastAPI application, optionally with a test service"""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if answer_service is not None:
            app.state.answer_service = answer_service
            yield
            return

        settings = get_settings()
        service, client = create_answer_service(settings)
        app.state.answer_service = service
        try:
            yield
        finally:
            await service.aclose()
            await client.close()

    application = FastAPI(
        title="CDM RAG API",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.include_router(router, prefix="/api/v1")
    return application


app = create_app()
