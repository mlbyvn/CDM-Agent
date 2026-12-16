from typing import Annotated
from fastapi import APIRouter, Depends
from cdm_rag.api.auth import check_api_key
from cdm_rag.api.dependencies import get_answer_service
from cdm_rag.api.schemas import HealthResponse, QueryRequest
from cdm_rag.retrieval.answer_service import AnswerResult, AnswerService

router = APIRouter()

@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """
    Health check endpoint

    :return: HealthResponse object
    """
    return HealthResponse()


@router.post("/query", response_model=AnswerResult, dependencies=[Depends(check_api_key)])
async def query(
    request: QueryRequest,
    answer_service: Annotated[AnswerService, Depends(get_answer_service)],
) -> AnswerResult:
    """
    Answer a natural-language question about the ingested CDM schemas

    :param request: QueryRequest object (i.e., object that contains the user's question)
    :param answer_service: AnswerService object
    :return: AnswerResult object
    """
    return await answer_service.answer(
        request.question,
        model_id=request.model_id,
    )
