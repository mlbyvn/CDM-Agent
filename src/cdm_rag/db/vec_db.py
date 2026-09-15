from qdrant_client import AsyncQdrantClient, models
import asyncio
import logging
from uuid import NAMESPACE_URL, uuid5

from cdm_rag.data_models.chunks import Chunk
from qdrant_client.http.exceptions import ResponseHandlingException
from qdrant_client.http.models.models import QueryResponse
from typing import Optional

logger = logging.getLogger(__name__)

PAYLOAD_INDEXES = {
    "record_type": models.PayloadSchemaType.KEYWORD,
    "chunk_type": models.PayloadSchemaType.KEYWORD,
    "model_id": models.PayloadSchemaType.KEYWORD,
    "entity_id": models.PayloadSchemaType.KEYWORD,
    "entity_name": models.PayloadSchemaType.KEYWORD,
    "attribute_names": models.PayloadSchemaType.KEYWORD,
    "related_entity_ids": models.PayloadSchemaType.KEYWORD,
    "source": models.PayloadSchemaType.KEYWORD,
    "source_revision": models.PayloadSchemaType.KEYWORD,
}

class QdrantVectorStore:
    """
    Async Qdrant for vector database operations
    """

    def __init__(self, client: AsyncQdrantClient):
        self.client = client

    async def create_collection(
        self,
        collection_name: str,
        vector_size: int,
        ) -> None:
        """
        Creates a new hybrid collection if it does not already exist
        Also creates a payload index if the collection is created successfully

        :param collection_name: The name of the collection to be created
        :param vector_size: The size of the dense vector for the collection
        :return: None
        """
        if vector_size <= 0:
            raise ValueError("vector_size must be positive")
        if await self.client.collection_exists(collection_name):
            logger.info(f"Collection {collection_name} already exists")
        else:
            await self.client.create_collection(
                collection_name=collection_name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=vector_size,
                        distance=models.Distance.COSINE
                    ),
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(
                        index=models.SparseIndexParams(),
                        modifier=models.Modifier.IDF,
                    )},
            )
            logger.info(f"Collection {collection_name} is created")
            for field_name, field_type in PAYLOAD_INDEXES.items():
                await self.client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field_name,
                    field_type=field_type,
                    wait=True,
                )
            logger.info(f"Payload index for {collection_name} is created")

    async def delete_collection(
        self,
        collection_name: str,
    ) -> None:
        """
        Delete an existing collection

        :param collection_name: The name of the collection to be deleted
        :return: None
        """
        if await self.client.collection_exists(collection_name):
                await self.client.delete_collection(collection_name)
                logger.info(f"Collection {collection_name} is deleted")

    async def add_documents(
            self,
            collection_name: str,
            embeddings: list[list[float]],
            chunks: list[Chunk],
            batch_size: int,
            max_retries: int = 3,
            retry_backoff_seconds: float = 1.0,
    ) -> None:
        """
        Insert points into the vector database

        :param collection_name: The name of the collection to insert documents into
        :param embeddings: The embeddings of the documents
        :param chunks: The validated chunks to upload
        :param batch_size: The batch size for inserting documents
        :param max_retries: The maximum number of retries for inserting documents
        :param retry_backoff_seconds: The backoff time in seconds between retries
        :return: None
        """
        if batch_size <= 0:
            raise ValueError("Batch size must be greater than 0")
        if max_retries < 0:
            raise ValueError("max_retries must be greater than or equal to 0")
        if retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds must be greater than or equal to 0")
        points: list[models.PointStruct] = []
        for embedding, chunk in zip(
                embeddings,
                chunks,
                strict=True):
            point_id = uuid5(
                NAMESPACE_URL,
                "|".join(
                    (
                        chunk.model_id,
                        chunk.chunk_type,
                        chunk.entity_id or "",
                        chunk.chunk_id,
                    )
                ),
            )

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        "dense": list(embedding),
                        "sparse": models.Document(
                            text=chunk.content,
                            model="qdrant/bm25",
                        )
                    },
                    payload=chunk.model_dump(mode="json"),
                )
            )
        for start in range(0, len(points), batch_size):
            batch = points[start:start + batch_size]
            for attempt in range(max_retries + 1):
                try:
                    result = await self.client.upsert(
                        collection_name=collection_name,
                        points=batch,
                        wait=True,
                    )
                    break
                except ResponseHandlingException:
                    if attempt >= max_retries:
                        raise
                    delay = retry_backoff_seconds * (2 ** attempt)
                    logger.warning(
                        "Qdrant upsert failed for batch starting at %d; "
                        "retrying in %.1f seconds (%d/%d)",
                        start,
                        delay,
                        attempt + 1,
                        max_retries,
                    )
                    await asyncio.sleep(delay)
            if result.status != models.UpdateStatus.COMPLETED:
                raise RuntimeError(
                    "Qdrant did not complete point upsert: "
                    f"batch starting at {start}, status={result.status}"
                )
        logger.info("Added %d documents to %s", len(chunks), collection_name)

    async def search(
            self,
            collection_name: str,
            query_vector: list[float],
            top_k: int = 10,
            filters: Optional[models.Filter] = None,
    ) -> QueryResponse:
        """
        Naive dense vector search

        :dev: Needed only for performance testing, use hybrid_search instead
        :param collection_name: The name of the collection to insert documents into
        :param query_vector: The embedded query
        :param top_k: Top k results to return
        :param filters: Optional filters to apply to the search
        :return: QueryResponse
        """
        return await self.client.query_points(
            collection_name=collection_name,
            query=query_vector,
            using="dense",
            limit=top_k,
            query_filter=filters,
            with_payload=True,
            with_vectors=False,
        )

    async def hybrid_search(
            self,
            collection_name: str,
            query_vector: list[float],
            query_text: str,
            top_k: int = 10,
            filters: Optional[models.Filter] = None,
    ) -> QueryResponse:
        """
        Hybrid search:
        * Sub-requests with prefetch
        * Main query is applied over the results of its prefetches

        :param collection_name: The name of the collection to insert documents into
        :param query_vector:
        :param query_text:
        :param top_k:
        :param filters:
        :return: QueryResponse
        """
        return await self.client.query_points(
            collection_name=collection_name,
            prefetch=[
                models.Prefetch(
                    query=list(query_vector),
                    using="dense",
                    limit=top_k*2,
                    filter=filters,
                ),
                models.Prefetch(
                    query=models.Document(text=query_text, model="qdrant/bm25"),
                    using="sparse",
                    limit=top_k*2,
                    filter=filters,
                )
            ],
            query=models.RrfQuery(rrf=models.Rrf()),
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )

    async def scroll(
        self,
        collection_name: str,
        filters: models.Filter | None,
        limit: int,
    ) -> list[models.Record]:
        """
        Retrieve payload records using exact metadata filters

        :param collection_name: Collection to read from
        :param filters: Optional Qdrant payload filters
        :param limit: Maximum number of records to return
        :return: Matching Qdrant records
        """
        if limit <= 0:
            raise ValueError("limit must be greater than 0")

        records: list[models.Record] = []
        offset: models.ExtendedPointId | None = None

        while len(records) < limit:
            page, next_offset = await self.client.scroll(
                collection_name=collection_name,
                scroll_filter=filters,
                limit=min(100, limit - len(records)),
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            records.extend(page)

            if next_offset is None or not page:
                break
            offset = next_offset

        return records
