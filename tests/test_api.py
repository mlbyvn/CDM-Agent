import unittest
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from cdm_rag.main import create_app
from cdm_rag.retrieval.answer_service import AnswerResult


class ApiTests(unittest.TestCase):
    def test_health_and_query(self) -> None:
        service = AsyncMock()
        service.answer.return_value = AnswerResult(
            answer="Account is an entity.",
        )
        app = create_app(answer_service=service)

        with TestClient(app) as client:
            health = client.get("/api/v1/health")
            response = client.post(
                "/api/v1/query",
                json={"question": "What is Account?"},
            )

        self.assertEqual(200, health.status_code)
        self.assertEqual({"status": "ok"}, health.json())
        self.assertEqual(200, response.status_code)
        self.assertEqual("Account is an entity.", response.json()["answer"])
        service.answer.assert_awaited_once_with(
            "What is Account?",
            model_id=None,
        )

    def test_blank_question_is_rejected(self) -> None:
        service = AsyncMock()
        app = create_app(answer_service=service)

        with TestClient(app) as client:
            response = client.post(
                "/api/v1/query",
                json={"question": "   "},
            )

        self.assertEqual(422, response.status_code)
        service.answer.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
