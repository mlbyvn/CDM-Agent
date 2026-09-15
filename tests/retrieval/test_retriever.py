import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
import pytest
from cdm_rag.config import RetrievalConfig
from cdm_rag.data_models.chunks import Chunk
from cdm_rag.retrieval.reranker import RerankHit
from cdm_rag.retrieval.retriever import CdmRetriever, RetrievedChunk


def make_chunk(
    chunk_id: str,
    entity_id: str | None = "retail_banking/Account",
    entity_name: str | None = "Account",
    related_entity_ids: tuple[str, ...] = (),
    chunk_type: str = "entity_summary",
    record_type: str = "entity",
) -> Chunk:
    return Chunk.model_validate(
        {
            "chunk_id": chunk_id,
            "record_type": record_type,
            "chunk_type": chunk_type,
            "model_id": "retail_banking",
            "entity_id": entity_id,
            "entity_name": entity_name,
            "attribute_names": (),
            "related_entity_ids": related_entity_ids,
            "source": f"cdm:/{chunk_id}.cdm.json",
            "source_revision": "test-revision",
            "content": f"Definition for {chunk_id}",
        }
    )


def make_retriever() -> tuple[CdmRetriever, Mock, Mock, Mock]:
    vector_store = Mock()
    vector_store.hybrid_search = AsyncMock()
    vector_store.scroll = AsyncMock()

    embedding_model = Mock()
    embedding_model.embed_query = AsyncMock(return_value=[0.1, 0.2])

    reranker = Mock()
    reranker.rerank = AsyncMock()
    reranker.aclose = AsyncMock()

    retriever = CdmRetriever(
        vector_store=vector_store,
        embedding_model=embedding_model,
        reranker=reranker,
        collection_name="cdm_models",
        config=RetrievalConfig(
            top_k=2,
            candidate_pool_size=3,
            max_context_chunks=4,
            max_entity_expansions=2,
            max_chunks_per_entity=3,
            max_relationship_chunks=2,
        ),
    )
    return retriever, vector_store, embedding_model, reranker


@pytest.mark.parametrize("method_name", ["search", "retrieve"])
def test_retrieval_rejects_blank_questions(method_name: str) -> None:
    retriever, vector_store, embedding_model, _ = make_retriever()

    with pytest.raises(ValueError, match="question must not be empty"):
        asyncio.run(getattr(retriever, method_name)("   "))

    embedding_model.embed_query.assert_not_awaited()
    vector_store.hybrid_search.assert_not_awaited()


def test_search_runs_filtered_hybrid_search_and_reranks() -> None:
    retriever, vector_store, embedding_model, reranker = make_retriever()
    first = make_chunk("account-summary")
    second = make_chunk(
        "account-name",
        chunk_type="attribute_detail",
    )
    vector_store.hybrid_search.return_value = SimpleNamespace(
        points=[
            SimpleNamespace(
                id="point-1",
                payload=first.model_dump(mode="json"),
                score=0.7,
            ),
            SimpleNamespace(
                id="point-2",
                payload=second.model_dump(mode="json"),
                score=0.6,
            ),
        ]
    )
    reranker.rerank.return_value = [
        RerankHit(index=1, score=0.95),
        RerankHit(index=0, score=0.80),
    ]

    results = asyncio.run(
        retriever.search(
            "  What is the Account name?  ",
            model_id="retail_banking",
        )
    )

    embedding_model.embed_query.assert_awaited_once_with(
        "What is the Account name?"
    )
    search_call = vector_store.hybrid_search.await_args
    assert search_call.kwargs["collection_name"] == "cdm_models"
    assert search_call.kwargs["query_vector"] == [0.1, 0.2]
    assert search_call.kwargs["query_text"] == "What is the Account name?"
    assert search_call.kwargs["top_k"] == 3

    model_condition = search_call.kwargs["filters"].must[0]
    assert model_condition.key == "model_id"
    assert model_condition.match.value == "retail_banking"

    reranker.rerank.assert_awaited_once_with(
        "What is the Account name?",
        [first, second],
        top_n=2,
    )
    assert [result.chunk.chunk_id for result in results] == [
        "account-name",
        "account-summary",
    ]
    assert [result.rerank_score for result in results] == [0.95, 0.80]


def test_retrieve_expands_entities_and_relationships_before_reranking() -> None:
    retriever, _, embedding_model, _ = make_retriever()
    account = make_chunk(
        "account-summary",
        related_entity_ids=("application_common/Contact",),
    )
    account_attribute = make_chunk(
        "account-name",
        chunk_type="attribute_detail",
    )
    contact = make_chunk(
        "contact-summary",
        entity_id="application_common/Contact",
        entity_name="Contact",
    )
    relationship = make_chunk(
        "account-contact",
        entity_id=None,
        entity_name=None,
        related_entity_ids=(
            "retail_banking/Account",
            "application_common/Contact",
        ),
        chunk_type="relationship",
        record_type="relationship",
    )
    initial = RetrievedChunk(chunk=account, score=0.8, method="hybrid")
    expected = [initial]

    retriever._hybrid_search = AsyncMock(return_value=[initial])
    retriever.get_entity_chunks = AsyncMock(
        side_effect=[
            [RetrievedChunk(chunk=account_attribute, method="structure")],
            [RetrievedChunk(chunk=contact, method="structure")],
        ]
    )
    retriever.get_relationships = AsyncMock(
        return_value=[RetrievedChunk(chunk=relationship, method="structure")]
    )
    retriever._cohere_rerank = AsyncMock(return_value=expected)

    results = asyncio.run(
        retriever.retrieve(
            "  How does Account relate to Contact?  ",
            model_id="retail_banking",
        )
    )

    assert results == expected
    retriever.get_relationships.assert_awaited_once_with(
        ("retail_banking/Account", "application_common/Contact"),
        question="How does Account relate to Contact?",
        query_vector=[0.1, 0.2],
        model_id="retail_banking",
    )
    assert [
        call.args[0]
        for call in retriever.get_entity_chunks.await_args_list
    ] == ["retail_banking/Account", "application_common/Contact"]

    rerank_call = retriever._cohere_rerank.await_args
    assert [result.chunk.chunk_id for result in rerank_call.args[0]] == [
        "account-summary",
        "account-name",
        "contact-summary",
        "account-contact",
    ]
    assert rerank_call.kwargs == {
        "question": "How does Account relate to Contact?",
        "limit": 4,
    }
    embedding_model.embed_query.assert_awaited_once()


def test_cohere_rerank_deduplicates_and_preserves_best_hybrid_score() -> None:
    retriever, _, _, reranker = make_retriever()
    account = make_chunk("account-summary")
    contact = make_chunk(
        "contact-summary",
        entity_id="application_common/Contact",
        entity_name="Contact",
    )
    candidates = [
        RetrievedChunk(chunk=account, score=0.2, method="hybrid"),
        RetrievedChunk(chunk=account, score=0.9, method="structure"),
        RetrievedChunk(chunk=contact, score=0.7, method="hybrid"),
    ]
    reranker.rerank.return_value = [
        RerankHit(index=1, score=0.98),
        RerankHit(index=0, score=0.85),
    ]

    results = asyncio.run(
        retriever._cohere_rerank(
            candidates,
            question="Account and Contact",
            limit=2,
        )
    )

    reranked_chunks = reranker.rerank.await_args.args[1]
    assert [chunk.chunk_id for chunk in reranked_chunks] == [
        "account-summary",
        "contact-summary",
    ]
    assert [result.chunk.chunk_id for result in results] == [
        "contact-summary",
        "account-summary",
    ]
    assert results[1].score == 0.9
    assert results[1].method == "structure"
    assert [result.rerank_score for result in results] == [0.98, 0.85]
