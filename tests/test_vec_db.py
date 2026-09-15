import unittest
from unittest.mock import AsyncMock

from qdrant_client import models
from qdrant_client.http.exceptions import ResponseHandlingException

from cdm_rag.data_models.chunks import Chunk
from cdm_rag.db.vec_db import QdrantVectorStore


def make_chunk(index: int) -> Chunk:
    return Chunk(
        chunk_id=f"entity-summary:entity-{index}",
        record_type="entity",
        chunk_type="entity_summary",
        model_id="test_model",
        entity_id=f"cdm:/Entity{index}.cdm.json/Entity{index}",
        entity_name=f"Entity{index}",
        source=f"cdm:/Entity{index}.cdm.json/Entity{index}",
        source_revision="abc123",
        content=f"Entity: Entity{index}",
    )


class QdrantVectorStoreTests(unittest.IsolatedAsyncioTestCase):
    async def test_add_documents_awaits_each_upsert_batch(self) -> None:
        client = AsyncMock()
        client.upsert.return_value = models.UpdateResult(
            operation_id=1,
            status=models.UpdateStatus.COMPLETED,
        )
        store = QdrantVectorStore(client)
        chunks = [make_chunk(index) for index in range(3)]

        await store.add_documents(
            collection_name="cdm_models",
            embeddings=[[0.1, 0.2]] * 3,
            chunks=chunks,
            batch_size=2,
        )

        self.assertEqual(2, client.upsert.await_count)
        first_batch = client.upsert.await_args_list[0].kwargs["points"]
        second_batch = client.upsert.await_args_list[1].kwargs["points"]
        self.assertEqual(2, len(first_batch))
        self.assertEqual(1, len(second_batch))
        self.assertTrue(client.upsert.await_args_list[0].kwargs["wait"])

    async def test_add_documents_rejects_uncommitted_batch(self) -> None:
        client = AsyncMock()
        client.upsert.return_value = models.UpdateResult(
            operation_id=1,
            status=models.UpdateStatus.WAIT_TIMEOUT,
        )
        store = QdrantVectorStore(client)

        with self.assertRaisesRegex(RuntimeError, "did not complete"):
            await store.add_documents(
                collection_name="cdm_models",
                embeddings=[[0.1, 0.2]],
                chunks=[make_chunk(1)],
                batch_size=1,
            )

    async def test_add_documents_retries_network_failure(self) -> None:
        client = AsyncMock()
        client.upsert.side_effect = [
            ResponseHandlingException(TimeoutError("timed out")),
            models.UpdateResult(
                operation_id=1,
                status=models.UpdateStatus.COMPLETED,
            ),
        ]
        store = QdrantVectorStore(client)

        await store.add_documents(
            collection_name="cdm_models",
            embeddings=[[0.1, 0.2]],
            chunks=[make_chunk(1)],
            batch_size=1,
            max_retries=1,
            retry_backoff_seconds=0,
        )

        self.assertEqual(2, client.upsert.await_count)


if __name__ == "__main__":
    unittest.main()
