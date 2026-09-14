from cdm.objectmodel import CdmCorpusDefinition, CdmManifestDefinition, CdmEntityDefinition
from cdm.storage import LocalAdapter
from cdm.enums import CdmStatusLevel
from cdm_rag.config import CdmConfig, ManifestSpec
from collections.abc import AsyncIterator
import logging

logger = logging.getLogger(__name__)

class CdmModelLoader:
    """
    Used to load CDM models from a manifest
    """
    def __init__(
            self,
            config: CdmConfig,
    ):
        self.config = config
        self.corpus = self._create_corpus()

    def _create_corpus(
            self
    ) -> CdmCorpusDefinition:
        """
        Create a CDM corpus

        :return: CdmCorpusDefinition
        """
        schema_root = self.config.schema_root
        if not schema_root.is_dir():
            raise ValueError(f"Schema root {schema_root} is not a directory")
        corpus = CdmCorpusDefinition()
        corpus.storage.mount(
            "cdm",
            LocalAdapter(str(schema_root))
        )
        corpus.storage.default_namespace = "cdm"
        corpus.set_event_callback(
            self._on_cdm_message,
            CdmStatusLevel.WARNING,
        )
        logger.info(f"CDM corpus created from {schema_root}")
        return corpus

    @staticmethod
    def _on_cdm_message(
        level: CdmStatusLevel,
        message: str,
    ) -> None:
        """
        Event fallback, as CDM SDK does not raise

        :param level: Log level
        :param message: Message to log
        :return: None
        """
        if level == CdmStatusLevel.ERROR:
            logger.error("CDM: %s", message)
        else:
            logger.warning("CDM: %s", message)

    async def load_manifest(
            self,
            spec: ManifestSpec
    ) -> CdmManifestDefinition:
        """
        Load the model manifest
        * Determines which entity definitions belong to that model
        * Determines which versioned documents are used

        :param spec: Manifest spec
        :return: CdmManifestDefinition
        """
        manifest = await self.corpus.fetch_object_async(
            spec.path
        )
        if not isinstance(manifest, CdmManifestDefinition):
            raise RuntimeError(
                f"Failed to load manifest for {spec.model_id}: {spec.path}"
            )
        logger.info(f"Loaded manifest for {spec.model_id}: {spec.path}")
        return manifest

    async def load_manifests(
            self,
    ) -> dict[str, CdmManifestDefinition]:
        """
        Load all manifests

        :return: dict[str, CdmManifestDefinition]
        """
        manifests: dict[str, CdmManifestDefinition] = {}
        for spec in self.manifest_specs:
            manifests[spec.model_id] = await self.load_manifest(spec)
        return manifests

    async def iterate_entities(
            self,
            manifest: CdmManifestDefinition,
            spec: ManifestSpec,
    ) -> AsyncIterator[tuple[str, CdmEntityDefinition]]:
        """
        Load SDK objects from a manifest

        :param manifest: Manifest to iterate entities from
        :param spec: Manifest spec from config
        :return: AsyncIterator[tuple[str, CdmEntityDefinition]]
        """
        for declaration in manifest.entities:
            if (
                    spec.entity_allowlist is not None
                    and declaration.entity_name not in spec.entity_allowlist
            ):
                continue

            # Record absolute paths so that there are no confusions
            # if a named entity appears in multiple directories
            entity_path = self.corpus.storage.create_absolute_corpus_path(
                declaration.entity_path,
                manifest,
            )

            if entity_path is None:
                raise RuntimeError(f"Unable to create a corpus path for {declaration.entity_name}")

            entity = await self.corpus.fetch_object_async(
                declaration.entity_path,
                manifest,
            )

            if not isinstance(entity, CdmEntityDefinition):
                raise RuntimeError(
                    f"Failed to load entity: {entity_path}"
                )
            logger.info(f"Loaded entity: {entity_path}")

            yield entity_path, entity


