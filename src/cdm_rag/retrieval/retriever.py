import asyncio
from collections.abc import Iterable
from typing import Literal
from pydantic import BaseModel, ConfigDict
from qdrant_client import models
from cdm_rag.config import RetrievalConfig
from cdm_rag.data_models.chunks import Chunk
from cdm_rag.db.vec_db import QdrantVectorStore
from cdm_rag.ingestion.embed import OpenAIEmbeddingsModel
from cdm_rag.retrieval.reranker import ChunkReranker


class RetrievedChunk(BaseModel):
    """A validated chunk together with its retrieval metadata"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk: Chunk
    score: float | None = None
    rerank_score: float | None = None
    method: Literal["hybrid", "structure"]


class CdmRetriever:
    """Retrieve semantic candidates and expand their CDM structure"""

    def __init__(
        self,
        vector_store: QdrantVectorStore,
        embedding_model: OpenAIEmbeddingsModel,
        reranker: ChunkReranker,
        collection_name: str,
        config: RetrievalConfig,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.reranker = reranker
        self.collection_name = collection_name
        self.config = config

    async def retrieve(
        self,
        question: str,
        model_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """
        Retrieve and structurally expand context for a CDM question, then rerank

        :param question: Question to retrieve context for
        :param model_id: Optional CDM Id to filter by
        :return: List of retrieved chunks
        """
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")

        query_vector = await self.embedding_model.embed_query(question)
        candidate_pool = await self._hybrid_search(
            question=question,
            query_vector=query_vector,
            limit=max(self.config.candidate_pool_size, self.config.top_k),
            filters=self._model_filter(model_id),
            method="hybrid",
        )
        entity_ids = self._entity_ids(
            candidate_pool[:self.config.top_k]
        )

        entity_tasks = [
            self.get_entity_chunks(
                entity_id,
                question=question,
                query_vector=query_vector,
                model_id=model_id,
            )
            for entity_id in entity_ids
        ]
        relationship_task = (
            self.get_relationships(
                entity_ids,
                question=question,
                query_vector=query_vector,
                model_id=model_id,
            )
            if entity_ids
            else None
        )
        tasks = [*entity_tasks]
        if relationship_task is not None:
            tasks.append(relationship_task)
        expansion_groups = await asyncio.gather(*tasks)
        expanded = [
            result
            for group in expansion_groups
            for result in group
        ]

        return await self._cohere_rerank(
            candidate_pool + expanded,
            question=question,
            limit=self.config.max_context_chunks,
        )

    async def search(
        self,
        question: str,
        model_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """
        Run dense and BM25 retrieval fused with RRF

        :param question: User question to retrieve context for
        :param model_id: Optional CDM Id to filter by
        :return: List of retrieved chunks
        """
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")

        query_vector = await self.embedding_model.embed_query(question)
        candidates = await self._hybrid_search(
            question=question,
            query_vector=query_vector,
            limit=max(self.config.candidate_pool_size, self.config.top_k),
            filters=self._model_filter(model_id),
            method="hybrid",
        )
        return await self._cohere_rerank(
            candidates,
            question=question,
            limit=self.config.top_k,
        )

    async def get_entity_chunks(
        self,
        entity_id: str,
        question: str,
        query_vector: list[float],
        model_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """
        Retrieve one summary and query-ranked attributes for an entity

        :param entity_id: Entity Id to retrieve chunks for
        :param question: User question to retrieve context for
        :param query_vector: Query vector to use for retrieval
        :param model_id: Optional CDM Id to filter by
        :return: List of retrieved chunks
        """
        entity_conditions = [
            models.FieldCondition(
                key="entity_id",
                match=models.MatchValue(value=entity_id),
            )
        ]
        self._add_model_condition(entity_conditions, model_id)

        summary_conditions = list(entity_conditions)
        summary_conditions.append(
            models.FieldCondition(
                key="chunk_type",
                match=models.MatchValue(value="entity_summary"),
            )
        )
        summaries = await self._scroll_chunks(
            models.Filter(must=summary_conditions),
            limit=1,
        )

        attribute_limit = self.config.max_chunks_per_entity - len(summaries)
        if attribute_limit <= 0:
            return summaries

        attribute_conditions = list(entity_conditions)
        attribute_conditions.append(
            models.FieldCondition(
                key="chunk_type",
                match=models.MatchValue(value="attribute_detail"),
            )
        )
        attributes = await self._hybrid_search(
            question=question,
            query_vector=query_vector,
            limit=attribute_limit,
            filters=models.Filter(must=attribute_conditions),
            method="structure",
        )
        return summaries + attributes

    async def get_relationships(
        self,
        entity_ids: tuple[str, ...],
        question: str,
        query_vector: list[float],
        model_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """
        Retrieve ranked relationships containing any supplied entity

        :param entity_ids: Entity Ids to retrieve chunks for
        :param question: User question to retrieve context for
        :param query_vector: Query vector to use for retrieval
        :param model_id: Optional CDM Id to filter by
        :return: List of retrieved chunks
        """
        conditions: list[models.Condition] = [
            models.FieldCondition(
                key="record_type",
                match=models.MatchValue(value="relationship"),
            )
        ]
        conditions.append(
            models.FieldCondition(
                key="related_entity_ids",
                match=models.MatchAny(any=list(entity_ids)),
            )
        )
        self._add_model_condition(conditions, model_id)
        return await self._hybrid_search(
            question=question,
            query_vector=query_vector,
            limit=self.config.max_relationship_chunks,
            filters=models.Filter(must=conditions),
            method="structure",
        )

    async def _hybrid_search(
        self,
        question: str,
        query_vector: list[float],
        limit: int,
        filters: models.Filter | None,
        method: Literal["hybrid", "structure"],
    ) -> list[RetrievedChunk]:
        """
        Perform a hybrid search in the db

        :param question: User question to retrieve context for
        :param query_vector: Query vector to use for retrieval
        :param limit: Maximum number of chunks to retrieve
        :param filters: Optional filters to apply to the search
        :param method: Search method to use
        :return: List of retrieved chunks
        """
        response = await self.vector_store.hybrid_search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            query_text=question,
            top_k=limit,
            filters=filters,
        )
        return [
            RetrievedChunk(
                chunk=self._chunk_from_payload(point.payload, point.id),
                score=point.score,
                method=method,
            )
            for point in response.points
        ]

    async def _scroll_chunks(
        self,
        filters: models.Filter,
        limit: int,
    ) -> list[RetrievedChunk]:
        """Scroll through the chunks using the vector store"""
        records = await self.vector_store.scroll(
            collection_name=self.collection_name,
            filters=filters,
            limit=limit,
        )
        return [
            RetrievedChunk(
                chunk=self._chunk_from_payload(record.payload, record.id),
                method="structure",
            )
            for record in records
        ]

    def _entity_ids(
        self,
        chunks: list[RetrievedChunk],
    ) -> tuple[str, ...]:
        """Get the list of entity ids"""
        direct: list[str] = []
        related: list[str] = []

        for result in chunks:
            chunk = result.chunk
            if chunk.entity_id is not None:
                direct.append(chunk.entity_id)
            related.extend(chunk.related_entity_ids)
        return self._unique_entity_ids([*direct, *related])

    async def _cohere_rerank(
        self,
        chunks: Iterable[RetrievedChunk],
        question: str,
        limit: int,
    ) -> list[RetrievedChunk]:
        """Rerank the chunks using Cohere"""
        candidates = self._deduplicate(chunks)
        if not candidates:
            return []
        hits = await self.reranker.rerank(
            question,
            [result.chunk for result in candidates],
            top_n=min(limit, len(candidates)),
        )
        return [
            candidates[hit.index].model_copy(
                update={"rerank_score": hit.score}
            )
            for hit in hits
        ]

    def _unique_entity_ids(
        self,
        entity_ids: Iterable[str],
    ) -> tuple[str, ...]:
        """Remove entity duplicates"""
        unique: list[str] = []
        for entity_id in entity_ids:
            if entity_id not in unique:
                unique.append(entity_id)
            if len(unique) >= self.config.max_entity_expansions:
                break
        return tuple(unique)

    async def aclose(self) -> None:
        """Close resources owned by the second-stage reranker"""
        await self.reranker.aclose()

    @staticmethod
    def _model_filter(model_id: str | None) -> models.Filter | None:
        if model_id is None:
            return None
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="model_id",
                    match=models.MatchValue(value=model_id),
                )
            ]
        )

    @staticmethod
    def _add_model_condition(
        conditions: list[models.Condition],
        model_id: str | None,
    ) -> None:
        """Add a model condition to the list of conditions"""
        if model_id is not None:
            conditions.append(
                models.FieldCondition(
                    key="model_id",
                    match=models.MatchValue(value=model_id),
                )
            )

    @staticmethod
    def _chunk_from_payload(
        payload: dict[str, object] | None,
        point_id: object,
    ) -> Chunk:
        """Get the chunk from its payload"""
        if payload is None:
            raise RuntimeError(f"Qdrant point {point_id} has no payload")
        try:
            return Chunk.model_validate(payload)
        except ValueError as error:
            raise RuntimeError(
                f"Qdrant point {point_id} contains an invalid chunk payload"
            ) from error

    @staticmethod
    def _deduplicate(
        chunks: Iterable[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """Remove duplicates"""
        unique: dict[str, RetrievedChunk] = {}
        for result in chunks:
            existing = unique.get(result.chunk.chunk_id)
            if existing is None or (
                result.score is not None
                and (existing.score is None or result.score > existing.score)
            ):
                unique[result.chunk.chunk_id] = result
        return list(unique.values())
