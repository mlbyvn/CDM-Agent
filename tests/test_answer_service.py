import unittest
from unittest.mock import AsyncMock

from langchain_core.messages import AIMessage

from cdm_rag.data_models.chunks import Chunk
from cdm_rag.retrieval.answer_service import AnswerService
from cdm_rag.retrieval.retriever import RetrievedChunk


class AnswerServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_answer_returns_model_text_and_deterministic_sources(self) -> None:
        chunk = Chunk(
            chunk_id="entity-summary:account",
            record_type="entity",
            chunk_type="entity_summary",
            model_id="retail_banking",
            entity_id="cdm:/Account.cdm.json/Account",
            entity_name="Account",
            source="cdm:/Account.cdm.json/Account",
            source_revision="abc123",
            content="Entity: Account",
        )
        retriever = AsyncMock()
        retriever.retrieve.return_value = [
            RetrievedChunk(
                chunk=chunk,
                score=0.8,
                method="hybrid",
            )
        ]
        llm = AsyncMock()
        llm.ainvoke.return_value = AIMessage(
            content="Account is a CDM entity [C1]."
        )
        service = AnswerService(retriever=retriever, llm=llm)

        result = await service.answer("What is Account?")

        self.assertEqual("Account is a CDM entity [C1].", result.answer)
        self.assertEqual("C1", result.sources[0].citation)
        self.assertEqual(chunk.chunk_id, result.sources[0].chunk_id)
        messages = llm.ainvoke.await_args.args[0]
        self.assertIn("Entity: Account", messages[1].content)

    async def test_no_context_returns_without_calling_model(self) -> None:
        retriever = AsyncMock()
        retriever.retrieve.return_value = []
        llm = AsyncMock()
        service = AnswerService(retriever=retriever, llm=llm)

        result = await service.answer("Unknown entity")

        self.assertIn("could not find", result.answer)
        self.assertEqual((), result.sources)
        llm.ainvoke.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
