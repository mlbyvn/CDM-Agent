import logging
from time import perf_counter
from pydantic import BaseModel, ConfigDict, Field
from cdm_rag.config import IngestionConfig
from cdm_rag.data_models.chunks import Chunk
from cdm_rag.data_models.entities import EntityRecord
from cdm_rag.data_models.relations import RelationshipRecord
from cdm_rag.db.vec_db import QdrantVectorStore
from cdm_rag.ingestion.cdm_loader import CdmModelLoader
from cdm_rag.ingestion.chunk import create_chunks
from cdm_rag.ingestion.embed import OpenAIEmbeddingsModel

logger = logging.getLogger(__name__)


class IngestionResult(BaseModel):
    """
    Summary of a completed CDM ingestion run
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    manifest_count: int = Field(ge=0)
    entity_count: int = Field(ge=0)
    relationship_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    vector_size: int = Field(ge=1)
    embedding_input_tokens: int = Field(ge=0)
    duration_seconds: float = Field(ge=0)


class CdmIngestionPipeline:
    """
    Orchestrates loading, transforming, embedding, and storing CDM data
    """

    def __init__(
        self,
        loader: CdmModelLoader,
        embedding_model: OpenAIEmbeddingsModel,
        vector_store: QdrantVectorStore,
        config: IngestionConfig,
    ) -> None:
        self.loader = loader
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.config = config

    async def run(
        self,
        recreate_collection: bool = False,
    ) -> IngestionResult:
        """
        Ingest all configured CDM manifests into Qdrant
        * Existing points with the same deterministic IDs are updated
        * Set `recreate_collection` to remove stale points from earlier revisions

        :param recreate_collection: Replace the complete Qdrant collection
        :return: Statistics for the completed ingestion run
        """
        started_at = perf_counter()
        entities, relationships = await self._load_records()
        chunks = create_chunks(entities, relationships)

        if not chunks:
            raise RuntimeError("CDM ingestion produced no chunks")

        embedding_input_tokens = self.embedding_model.count_tokens(chunks)
        embeddings = await self.embedding_model.embed_chunks(chunks)
        vector_size = self._validate_embeddings(chunks, embeddings)

        if recreate_collection:
            await self.vector_store.delete_collection(
                self.config.collection_name
            )

        await self.vector_store.create_collection(
            collection_name=self.config.collection_name,
            vector_size=vector_size,
        )
        await self.vector_store.add_documents(
            collection_name=self.config.collection_name,
            embeddings=embeddings,
            chunks=chunks,
            batch_size=self.config.batch_size,
            max_retries=self.config.upsert_max_retries,
            retry_backoff_seconds=self.config.retry_backoff_seconds,
        )

        result = IngestionResult(
            manifest_count=len(self.loader.config.manifests),
            entity_count=len(entities),
            relationship_count=len(relationships),
            chunk_count=len(chunks),
            vector_size=vector_size,
            embedding_input_tokens=embedding_input_tokens,
            duration_seconds=perf_counter() - started_at,
        )
        logger.info(
            "CDM ingestion complete: %d manifests, %d entities, "
            "%d relationships, %d chunks, %d embedding input tokens, "
            "%.3f seconds",
            result.manifest_count,
            result.entity_count,
            result.relationship_count,
            result.chunk_count,
            result.embedding_input_tokens,
            result.duration_seconds,
        )
        return result

    async def _load_records(
        self,
    ) -> tuple[list[EntityRecord], list[RelationshipRecord]]:
        """
        Load SDK objects and convert them into validated records

        :return: Tuple of lists of entity and relationship records
        """
        entities: dict[tuple[str, str], EntityRecord] = {}
        relationships: dict[
            tuple[str, str, str, str, str],
            RelationshipRecord,
        ] = {}

        for spec in self.loader.config.manifests:
            manifest = await self.loader.load_manifest(spec)
            manifest_entity_ids: set[str] = set()

            async for entity_path, cdm_entity in self.loader.iterate_entities(
                manifest,
                spec,
            ):
                entity = EntityRecord.from_cdm(
                    cdm_entity,
                    model_id=spec.model_id,
                    entity_path=entity_path,
                    source_revision=self.config.source_revision,
                )
                entities[(entity.model_id, entity.entity_id)] = entity
                manifest_entity_ids.add(entity.entity_id)

            await self.loader.corpus.calculate_entity_graph_async(manifest)
            await manifest.populate_manifest_relationships_async()

            def absolute_path(path: str) -> str | None:
                return self.loader.corpus.storage.create_absolute_corpus_path(
                    path,
                    manifest,
                )

            manifest_path = absolute_path(spec.path)
            if manifest_path is None:
                raise RuntimeError(
                    "Unable to create an absolute corpus path for "
                    f"manifest {spec.model_id}: {spec.path}"
                )

            for cdm_relationship in manifest.relationships:
                relationship = RelationshipRecord.from_cdm(
                    cdm_relationship,
                    model_id=spec.model_id,
                    source=manifest_path,
                    source_revision=self.config.source_revision,
                    absolute_path=absolute_path,
                )

                if (
                    spec.entity_allowlist is not None
                    and relationship.from_entity not in manifest_entity_ids
                    and relationship.to_entity not in manifest_entity_ids
                ):
                    continue

                relationship_key = (
                    relationship.model_id,
                    relationship.from_entity,
                    relationship.from_attribute,
                    relationship.to_entity,
                    relationship.to_attribute,
                )
                relationships[relationship_key] = relationship

        return list(entities.values()), list(relationships.values())

    @staticmethod
    def _validate_embeddings(
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> int:
        """
        Validate the one-to-one chunk/vector mapping and dimensions

        :param chunks: List of chunks whose content will be embedded
        :param embeddings: List of embeddings corresponding to the chunks
        :return: Vector size
        """
        if len(embeddings) != len(chunks):
            raise RuntimeError(
                "Embedding count does not match chunk count: "
                f"{len(embeddings)} embeddings for {len(chunks)} chunks"
            )

        if not embeddings or not embeddings[0]:
            raise RuntimeError("Embedding model returned an empty vector")

        vector_size = len(embeddings[0])
        for index, embedding in enumerate(embeddings):
            if len(embedding) != vector_size:
                raise RuntimeError(
                    "Embedding dimensions are inconsistent: "
                    f"chunk {index} has dimension {len(embedding)}, "
                    f"expected {vector_size}"
                )

        return vector_size
