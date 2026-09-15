from typing import cast
from fastapi import HTTPException, Request, status
from langchain_openai import ChatOpenAI
from qdrant_client import AsyncQdrantClient
from cdm_rag.config import Settings
from cdm_rag.db.connection import create_qdrant_client
from cdm_rag.db.vec_db import QdrantVectorStore
from cdm_rag.ingestion.embed import OpenAIEmbeddingsModel
from cdm_rag.retrieval.answer_service import AnswerService
from cdm_rag.retrieval.reranker import CohereReranker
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
    retriever = create_retriever(settings, client)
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


def create_retriever(
    settings: Settings,
    client: AsyncQdrantClient,
) -> CdmRetriever:
    """
    Build a CDM retriever using an existing Qdrant client

    :param settings: Settings object
    :param client: AsyncQdrantClient object
    :return: CdmRetriever object
    """
    if (
        settings.cohere_api_key is None
        or not settings.cohere_api_key.get_secret_value().strip()
    ):
        raise ValueError(
            "COHERE_API_KEY must be set for retrieval and answering"
        )

    return CdmRetriever(
        vector_store=QdrantVectorStore(client),
        embedding_model=OpenAIEmbeddingsModel(
            model_name=settings.embedding.model,
            api_key=settings.openai_api_key,
        ),
        reranker=CohereReranker.from_api_key(
            settings.cohere_api_key.get_secret_value(),
            settings.reranker,
        ),
        collection_name=settings.ingestion.collection_name,
        config=settings.retrieval,
    )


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
