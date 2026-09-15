import asyncio
import re
from collections.abc import Awaitable
from typing import Literal
from pydantic import BaseModel, ConfigDict
from qdrant_client import models
from cdm_rag.config import RetrievalConfig
from cdm_rag.data_models.chunks import Chunk
from cdm_rag.db.vec_db import QdrantVectorStore
from cdm_rag.ingestion.embed import OpenAIEmbeddingsModel


class RetrievedChunk(BaseModel):
    """A validated chunk together with its retrieval metadata"""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    chunk: Chunk
    score: float | None = None
    method: Literal["hybrid", "structure"]


class CdmRetriever:
    """Retrieve semantic candidates and expand their CDM structure"""

    _RELATIONSHIP_MARKERS = (
        "relationship",
        "relate",
        "related",
        "reference",
        "references",
        "connected",
        "link",
    )

    def __init__(
        self,
        vector_store: QdrantVectorStore,
        embedding_model: OpenAIEmbeddingsModel,
        collection_name: str,
        config: RetrievalConfig,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.collection_name = collection_name
        self.config = config

    async def retrieve(
        self,
        question: str,
        model_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """
        Retrieve and structurally expand context for a CDM question

        :question: the question to retrieve context for
        :model_id: the model id to use for retrieval
        :return: a list of RetrievedChunk objects
        """
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")

        candidates = await self.search(
            question,
            model_id=model_id,
        )
        entity_ids = self._entity_ids(candidates, question)
        expansion_tasks: list[Awaitable[list[RetrievedChunk]]] = []
        normalized_question = question.casefold()

        if (
            entity_ids
            and any(
                marker in normalized_question
                for marker in self._RELATIONSHIP_MARKERS
            )
        ):
            expansion_tasks.append(
                self.get_relationships(
                    entity_ids,
                    model_id=model_id,
                )
            )

        for entity_id in entity_ids:
            expansion_tasks.append(
                self.get_entity_chunks(
                    entity_id,
                    model_id=model_id,
                )
            )

        expanded = [
            result
            for group in await asyncio.gather(*expansion_tasks)
            for result in group
        ]

        return self._deduplicate(
            candidates + expanded,
            limit=self.config.max_context_chunks,
        )

    async def search(
        self,
        question: str,
        model_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """
        Run dense and BM25 retrieval fused with reciprocal rank fusion

        :param question: User query
        :param model_id: optional CDM model id to use for metadata filtering
        :return: a list of RetrievedChunk objects
        """
        query_vector = await self.embedding_model.embed_query(question)
        response = await self.vector_store.hybrid_search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            query_text=question,
            top_k=self.config.top_k,
            filters=self._model_filter(model_id),
        )

        return [
            RetrievedChunk(
                chunk=self._chunk_from_payload(point.payload, point.id),
                score=point.score,
                method="hybrid",
            )
            for point in response.points
        ]

    async def get_entity_chunks(
        self,
        entity_id: str,
        *,
        model_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """
        Retrieve the summary and all attribute chunks for one entity

        :param entity_id: the entity id to retrieve chunks for
        :param model_id: optional CDM model id to use for metadata filtering
        :return: a list of RetrievedChunk objects
        """
        conditions = [
            models.FieldCondition(
                key="entity_id",
                match=models.MatchValue(value=entity_id),
            ),
            models.FieldCondition(
                key="chunk_type",
                match=models.MatchAny(
                    any=["entity_summary", "attribute_detail"]
                ),
            ),
        ]
        self._add_model_condition(conditions, model_id)
        return await self._scroll_chunks(
            models.Filter(must=conditions),
            limit=self.config.max_context_chunks,
        )

    async def get_relationships(
        self,
        entity_ids: tuple[str, ...],
        *,
        model_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """
        Retrieve relationships containing every supplied entity ID

        :param entity_ids: the entity ids to retrieve relationships for
        :param model_id: optional CDM model id to use for metadata filtering
        :return: a list of RetrievedChunk objects
        """
        conditions: list[models.Condition] = [
            models.FieldCondition(
                key="record_type",
                match=models.MatchValue(value="relationship"),
            )
        ]
        conditions.extend(
            models.FieldCondition(
                key="related_entity_ids",
                match=models.MatchValue(value=entity_id),
            )
            for entity_id in entity_ids
        )
        self._add_model_condition(conditions, model_id)
        return await self._scroll_chunks(
            models.Filter(must=conditions),
            limit=self.config.max_context_chunks,
        )

    async def _scroll_chunks(
        self,
        filters: models.Filter,
        *,
        limit: int,
    ) -> list[RetrievedChunk]:
        """
        Retrieve chunks that match the supplied metadata filters

        :param filters: CDM object
        :param limit: Limit of chunks to retrieve
        :return: a list of RetrievedChunk objects
        """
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
        question: str,
    ) -> tuple[str, ...]:
        """
        Retrieve entity ids from chunks

        :param chunks: list of RetrievedChunk objects
        :param question: User query
        :return: tuple of entity ids
        """
        candidates: list[tuple[str, str]] = []

        for result in chunks:
            chunk = result.chunk
            if chunk.entity_id is not None:
                candidates.append(
                    (
                        chunk.entity_name
                        or self._entity_name(chunk.entity_id),
                        chunk.entity_id,
                    )
                )
            candidates.extend(
                (self._entity_name(entity_id), entity_id)
                for entity_id in chunk.related_entity_ids
            )

        explicit = [
            entity_id
            for entity_name, entity_id in candidates
            if re.search(
                rf"(?<!\w){re.escape(entity_name)}(?!\w)",
                question,
                flags=re.IGNORECASE,
            )
        ]
        return self._unique_entity_ids(
            explicit
            or [entity_id for _, entity_id in candidates]
        )

    def _unique_entity_ids(
        self,
        entity_ids: list[str],
    ) -> tuple[str, ...]:
        """
        Remove duplicates from a list of entity ids

        :param entity_ids: list of entity ids
        :return: tuple of unique entity ids
        """
        unique: list[str] = []
        for entity_id in entity_ids:
            if entity_id not in unique:
                unique.append(entity_id)
            if len(unique) >= self.config.max_entity_expansions:
                break
        return tuple(unique)

    @staticmethod
    def _entity_name(entity_id: str) -> str:
        """
        Extract the entity name from an entity id

        :param entity_id: Entity id
        :return: Entity name
        """
        return entity_id.rsplit("/", 1)[-1]

    @staticmethod
    def _model_filter(model_id: str | None) -> models.Filter | None:
        """
        Create a model filter for Qdrant search for a given model id

        :param model_id: Model id
        :return: Model filter
        """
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
        chunks: list[RetrievedChunk],
        *,
        limit: int,
    ) -> list[RetrievedChunk]:
        unique: dict[str, RetrievedChunk] = {}
        for result in chunks:
            unique.setdefault(result.chunk.chunk_id, result)
            if len(unique) >= limit:
                break
        return list(unique.values())
