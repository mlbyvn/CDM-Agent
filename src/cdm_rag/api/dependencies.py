from typing import cast
from fastapi import HTTPException, Request, status
from langchain_openai import ChatOpenAI
from qdrant_client import AsyncQdrantClient
from cdm_rag.config import Settings
from cdm_rag.db.connection import create_qdrant_client
from cdm_rag.db.vec_db import QdrantVectorStore
from cdm_rag.ingestion.embed import OpenAIEmbeddingsModel
from cdm_rag.retrieval.answer_service import AnswerService
from cdm_rag.retrieval.retriever import CdmRetriever


def create_answer_service(
    settings: Settings,
) -> tuple[AnswerService, AsyncQdrantClient]:
    """
    Build the app from settings

    :param settings: Settings object
    :return: tuple[AnswerService, AsyncQdrantClient]
    """
    client = create_qdrant_client(settings)
    vector_store = QdrantVectorStore(client)
    embedding_model = OpenAIEmbeddingsModel(
        model_name=settings.embedding.model,
        api_key=settings.openai_api_key,
    )
    retriever = CdmRetriever(
        vector_store=vector_store,
        embedding_model=embedding_model,
        collection_name=settings.ingestion.collection_name,
        config=settings.retrieval,
    )
    llm = ChatOpenAI(
        model=settings.llm.model,
        api_key=settings.openai_api_key,
        reasoning_effort=settings.llm.reasoning_effort,
        timeout=settings.llm.timeout,
        max_retries=settings.llm.max_retries,
        use_responses_api=True,
        store=False,
    )
    return AnswerService(retriever=retriever, llm=llm), client


def get_answer_service(request: Request) -> AnswerService:
    """"
    Returns the answer service initialized during application startup

    :param request: Request object
    :return: AnswerService object
    """
    service = getattr(request.app.state, "answer_service", None)
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Answer service is not initialized",
        )
    return cast(AnswerService, service)
