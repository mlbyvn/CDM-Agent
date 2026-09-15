import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from qdrant_client import models

from cdm_rag.config import RetrievalConfig
from cdm_rag.data_models.chunks import Chunk
from cdm_rag.retrieval.retriever import CdmRetriever, RetrievedChunk


def make_chunk(
    chunk_id: str,
    *,
    chunk_type: str = "entity_summary",
    entity_id: str | None = "cdm:/Account.cdm.json/Account",
    related_entity_ids: tuple[str, ...] = (),
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        record_type=(
            "relationship" if chunk_type == "relationship" else "entity"
        ),
        chunk_type=chunk_type,
        model_id="retail_banking",
        entity_id=entity_id,
        entity_name="Account" if entity_id else None,
        related_entity_ids=related_entity_ids,
        source="cdm:/source",
        source_revision="abc123",
        content="Entity: Account",
    )


class FakeEmbeddingModel:
    def __init__(self) -> None:
        self.embed_query = AsyncMock(return_value=[0.1, 0.2])


class FakeVectorStore:
    def __init__(self, candidate: Chunk, expansion: Chunk) -> None:
        self.hybrid_search = AsyncMock(
            return_value=SimpleNamespace(
                points=[
                    models.ScoredPoint(
                        id=1,
                        version=0,
                        score=0.9,
                        payload=candidate.model_dump(mode="json"),
                    )
                ]
            )
        )
        self.scroll = AsyncMock(
            return_value=[
                models.Record(
                    id=2,
                    payload=expansion.model_dump(mode="json"),
                )
            ]
        )


class CdmRetrieverTests(unittest.IsolatedAsyncioTestCase):
    def test_expansion_uses_only_entities_named_in_question(self) -> None:
        account_id = "cdm:/Account.cdm.json/Account"
        organization_id = "cdm:/Organization.cdm.json/Organization"
        chunk = make_chunk(
            "entity-summary:account",
            related_entity_ids=(organization_id,),
        )
        store = FakeVectorStore(chunk, chunk)
        retriever = CdmRetriever(
            vector_store=store,
            embedding_model=FakeEmbeddingModel(),
            collection_name="cdm_models",
            config=RetrievalConfig(),
        )
        retrieved = [
            RetrievedChunk(chunk=chunk, score=0.9, method="hybrid")
        ]

        self.assertEqual(
            (account_id,),
            retriever._entity_ids(
                retrieved,
                "What relationships does Account have?",
            ),
        )
        self.assertEqual(
            (account_id, organization_id),
            retriever._entity_ids(
                retrieved,
                "How does Account relate to Organization?",
            ),
        )

    async def test_retrieve_hybrid_candidate_and_entity_expansion(self) -> None:
        candidate = make_chunk("entity-summary:account")
        expansion = make_chunk(
            "attribute-detail:account:name",
            chunk_type="attribute_detail",
        )
        store = FakeVectorStore(candidate, expansion)
        embeddings = FakeEmbeddingModel()
        retriever = CdmRetriever(
            vector_store=store,
            embedding_model=embeddings,
            collection_name="cdm_models",
            config=RetrievalConfig(),
        )

        results = await retriever.retrieve(
            "What are the attributes of Account?"
        )

        self.assertEqual(
            [candidate.chunk_id, expansion.chunk_id],
            [result.chunk.chunk_id for result in results],
        )
        self.assertEqual("hybrid", results[0].method)
        self.assertEqual("structure", results[1].method)
        embeddings.embed_query.assert_awaited_once()
        store.scroll.assert_awaited_once()

    async def test_catalog_query_uses_hybrid_search(self) -> None:
        summary = make_chunk("entity-summary:account")
        store = FakeVectorStore(summary, summary)
        embeddings = FakeEmbeddingModel()
        retriever = CdmRetriever(
            vector_store=store,
            embedding_model=embeddings,
            collection_name="cdm_models",
            config=RetrievalConfig(),
        )

        results = await retriever.retrieve("Which entities exist?")

        self.assertEqual([summary.chunk_id], [r.chunk.chunk_id for r in results])
        embeddings.embed_query.assert_awaited_once_with(
            "Which entities exist?"
        )
        store.hybrid_search.assert_awaited_once()
        store.scroll.assert_awaited_once()

    async def test_missing_payload_fails_loudly(self) -> None:
        store = FakeVectorStore(
            make_chunk("candidate"),
            make_chunk("expansion"),
        )
        store.hybrid_search.return_value = SimpleNamespace(
            points=[
                models.ScoredPoint(
                    id=1,
                    version=0,
                    score=0.5,
                    payload=None,
                )
            ]
        )
        retriever = CdmRetriever(
            vector_store=store,
            embedding_model=FakeEmbeddingModel(),
            collection_name="cdm_models",
            config=RetrievalConfig(),
        )

        with self.assertRaisesRegex(RuntimeError, "has no payload"):
            await retriever.retrieve("Describe Account")


if __name__ == "__main__":
    unittest.main()
