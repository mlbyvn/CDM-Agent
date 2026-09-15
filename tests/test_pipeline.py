import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from cdm_rag.config import IngestionConfig, ManifestSpec
from cdm_rag.data_models.entities import EntityRecord
from cdm_rag.data_models.relations import RelationshipRecord
from cdm_rag.ingestion.pipeline import CdmIngestionPipeline


class FakeLoader:
    def __init__(self) -> None:
        self.spec = ManifestSpec(
            model_id="retail_banking",
            path="cdm:/banking/model.manifest.cdm.json",
        )
        self.config = SimpleNamespace(manifests=(self.spec,))
        self.manifest = SimpleNamespace(
            relationships=(object(),),
            populate_manifest_relationships_async=AsyncMock(),
        )
        self.corpus = SimpleNamespace(
            calculate_entity_graph_async=AsyncMock(),
            storage=SimpleNamespace(
                create_absolute_corpus_path=Mock(
                    side_effect=lambda path, _context: path
                )
            ),
        )

    async def load_manifest(self, spec: ManifestSpec) -> object:
        return self.manifest

    async def iterate_entities(
        self,
        manifest: object,
        spec: ManifestSpec,
    ):
        yield "cdm:/banking/Account.cdm.json/Account", object()


class FakeEmbeddingModel:
    def __init__(self) -> None:
        self.received_chunks = []

    async def embed_chunks(self, chunks):
        self.received_chunks = chunks
        return [[0.1, 0.2, 0.3] for _ in chunks]

    def count_tokens(self, chunks):
        return 123


class FakeVectorStore:
    def __init__(self) -> None:
        self.delete_collection = AsyncMock()
        self.create_collection = AsyncMock()
        self.add_documents = AsyncMock()


class CdmIngestionPipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_run_ingests_entities_and_relationships(self) -> None:
        loader = FakeLoader()
        embedding_model = FakeEmbeddingModel()
        vector_store = FakeVectorStore()

        entity = EntityRecord(
            model_id="retail_banking",
            entity_id="cdm:/banking/Account.cdm.json/Account",
            name="Account",
            attributes=(),
            source="cdm:/banking/Account.cdm.json/Account",
            source_revision="abc123",
        )
        relationship = RelationshipRecord(
            model_id="retail_banking",
            from_entity="cdm:/banking/Account.cdm.json/Account",
            from_attribute="ownerId",
            to_entity="cdm:/common/Contact.cdm.json/Contact",
            to_attribute="contactId",
            source="cdm:/banking/model.manifest.cdm.json",
            source_revision="abc123",
        )

        pipeline = CdmIngestionPipeline(
            loader=loader,
            embedding_model=embedding_model,
            vector_store=vector_store,
            config=IngestionConfig(
                collection_name="cdm_models",
                source_revision="abc123",
                batch_size=32,
            ),
        )

        with (
            patch.object(EntityRecord, "from_cdm", return_value=entity),
            patch.object(
                RelationshipRecord,
                "from_cdm",
                return_value=relationship,
            ),
        ):
            result = await pipeline.run(recreate_collection=True)

        self.assertEqual(1, result.manifest_count)
        self.assertEqual(1, result.entity_count)
        self.assertEqual(1, result.relationship_count)
        self.assertEqual(2, result.chunk_count)
        self.assertEqual(3, result.vector_size)
        self.assertEqual(123, result.embedding_input_tokens)
        self.assertGreaterEqual(result.duration_seconds, 0)
        loader.corpus.calculate_entity_graph_async.assert_awaited_once_with(
            loader.manifest
        )
        loader.manifest.populate_manifest_relationships_async.assert_awaited_once_with()
        vector_store.delete_collection.assert_awaited_once_with("cdm_models")
        vector_store.create_collection.assert_awaited_once_with(
            collection_name="cdm_models",
            vector_size=3,
        )
        vector_store.add_documents.assert_awaited_once()
        call = vector_store.add_documents.await_args.kwargs
        self.assertEqual("cdm_models", call["collection_name"])
        self.assertEqual(32, call["batch_size"])
        self.assertEqual(3, call["max_retries"])
        self.assertEqual(1.0, call["retry_backoff_seconds"])
        self.assertEqual(2, len(call["chunks"]))
        self.assertEqual(2, len(call["embeddings"]))

    def test_validate_embeddings_rejects_inconsistent_dimensions(self) -> None:
        chunks = [Mock(), Mock()]

        with self.assertRaisesRegex(
            RuntimeError,
            "Embedding dimensions are inconsistent",
        ):
            CdmIngestionPipeline._validate_embeddings(
                chunks,
                [[0.1, 0.2], [0.1]],
            )


if __name__ == "__main__":
    unittest.main()
