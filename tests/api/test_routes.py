from collections.abc import Iterator
import pytest
from fastapi.testclient import TestClient
from cdm_rag.main import create_app
from cdm_rag.retrieval.answer_service import AnswerResult, AnswerService


class StubAnswerService(AnswerService):
    """Small in-memory stand-in for the API's answer service"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    async def answer(
        self,
        question: str,
        model_id: str | None = None,
    ) -> AnswerResult:
        self.calls.append((question, model_id))
        return AnswerResult(answer="Account is a CDM entity.")


@pytest.fixture
def answer_service() -> StubAnswerService:
    return StubAnswerService()


@pytest.fixture
def client(answer_service: StubAnswerService) -> Iterator[TestClient]:
    app = create_app(answer_service=answer_service)
    with TestClient(app) as test_client:
        yield test_client


def test_health_returns_ok(client: TestClient) -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_query_delegates_to_answer_service(
    client: TestClient,
    answer_service: StubAnswerService,
) -> None:
    response = client.post(
        "/api/v1/query",
        headers={"X-API-Key": "changeme"},
        json={
            "question": "  What is Account?  ",
            "model_id": "retail_banking",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Account is a CDM entity.",
        "sources": [],
    }
    assert answer_service.calls == [
        ("What is Account?", "retail_banking")
    ]


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "   "},
        {"question": "What is Account?", "unexpected": True},
        {"question": "What is Account?", "model_id": ""},
    ],
)
def test_query_rejects_invalid_requests(
    client: TestClient,
    answer_service: StubAnswerService,
    payload: dict[str, object],
) -> None:
    response = client.post("/api/v1/query", json=payload, headers={"X-API-Key": "changeme"})

    assert response.status_code == 422
    assert answer_service.calls == []
