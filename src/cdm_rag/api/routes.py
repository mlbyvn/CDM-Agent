from typing import Annotated
from fastapi import APIRouter, Depends
from cdm_rag.api.dependencies import get_answer_service
from cdm_rag.api.schemas import HealthResponse, QueryRequest
from cdm_rag.retrieval.answer_service import AnswerResult, AnswerService, chat_history

router = APIRouter()

@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """
    Health check endpoint

    :return: HealthResponse object
    """
    return HealthResponse()


@router.post("/query", response_model=AnswerResult)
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
        session_id=request.session_id,
    )


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    # forget the chat history of a session
    del chat_history[session_id]
    return {"status": "deleted"}
