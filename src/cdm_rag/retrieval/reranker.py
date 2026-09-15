from collections.abc import Sequence
from typing import Protocol
import cohere
import httpx
import yaml
from pydantic import BaseModel, ConfigDict, Field
from cdm_rag.config import RerankerConfig
from cdm_rag.data_models.chunks import Chunk


class RerankHit(BaseModel):
    """Position and relevance score returned by a second-stage reranker"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int = Field(ge=0)
    score: float = Field(ge=0.0, le=1.0)


class ChunkReranker(Protocol):
    """Interface consumed by the CDM retriever"""

    async def rerank(
        self,
        question: str,
        chunks: Sequence[Chunk],
        *,
        top_n: int,
    ) -> list[RerankHit]: ...

    async def aclose(self) -> None: ...


class CohereReranker:
    """Rerank CDM chunks with Cohere's cross-encoder API"""

    def __init__(
        self,
        client: cohere.AsyncClientV2,
        config: RerankerConfig,
        *,
        owned_http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.client = client
        self.config = config
        self._owned_http_client = owned_http_client

    @classmethod
    def from_api_key(
        cls,
        api_key: str,
        config: RerankerConfig,
    ) -> "CohereReranker":
        """
        Create a reranker that owns its asynchronous HTTP client

        :param api_key: Cohere API key
        :param config: Reranker configuration
        :return: Reranker instance
        """
        http_client = httpx.AsyncClient(timeout=config.timeout)
        client = cohere.AsyncClientV2(
            api_key=api_key,
            httpx_client=http_client,
        )
        return cls(
            client,
            config,
            owned_http_client=http_client,
        )

    async def rerank(
        self,
        question: str,
        chunks: Sequence[Chunk],
        top_n: int,
    ) -> list[RerankHit]:
        """
        Return Cohere-ranked positions into the supplied chunk sequence

        :param question: Question to rerank against
        :param chunks: Chunk sequence to rerank
        :param top_n: Number of top-ranked chunks to return
        :return: List of rerank hits
        """
        if not chunks:
            return []
        if top_n <= 0:
            raise ValueError("top_n must be greater than 0")

        response = await self.client.rerank(
            model=self.config.model,
            query=question,
            documents=[self._as_yaml(chunk) for chunk in chunks],
            top_n=min(top_n, len(chunks)),
            max_tokens_per_doc=self.config.max_tokens_per_doc,
        )

        hits: list[RerankHit] = []
        seen_indexes: set[int] = set()
        for result in response.results:
            if result.index >= len(chunks):
                raise RuntimeError(
                    "Cohere returned an out-of-range document index: "
                    f"{result.index}"
                )
            if result.index in seen_indexes:
                raise RuntimeError(
                    "Cohere returned a duplicate document index: "
                    f"{result.index}"
                )
            seen_indexes.add(result.index)
            hits.append(
                RerankHit(
                    index=result.index,
                    score=result.relevance_score,
                )
            )
        return hits

    async def aclose(self) -> None:
        """Close the HTTP client created by ``from_api_key``"""
        if self._owned_http_client is not None:
            await self._owned_http_client.aclose()

    @staticmethod
    def _as_yaml(chunk: Chunk) -> str:
        """Serialize relevant CDM fields for structured reranking"""
        document: dict[str, object] = {
            "record_type": chunk.record_type,
            "chunk_type": chunk.chunk_type,
            "model": chunk.model_id,
        }
        if chunk.entity_name is not None:
            document["entity"] = chunk.entity_name
        if chunk.attribute_names:
            document["attributes"] = list(chunk.attribute_names)
        if chunk.related_entity_ids:
            document["related_entities"] = [
                entity_id.rsplit("/", 1)[-1]
                for entity_id in chunk.related_entity_ids
            ]
        document["definition"] = chunk.content
        return yaml.safe_dump(
            document,
            allow_unicode=True,
            sort_keys=False,
        )
