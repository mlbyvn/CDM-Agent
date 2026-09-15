from functools import lru_cache
import yaml
from typing import Any
from pathlib import Path
from pydantic import BaseModel, Field, SecretStr, ConfigDict
from pydantic_settings import BaseSettings, SettingsConfigDict

class LLMConfig(BaseModel):
    """
    LLM model config
    """
    model: str = "gpt-5.4-mini"
    reasoning_effort: str = "medium"
    timeout: int = 60
    max_retries: int = 3

class ManifestSpec(BaseModel):
    """
    Holds manifest specs
    """
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    model_id: str = Field(min_length=1)
    path: str = Field(min_length=1)
    entity_allowlist: frozenset[str] | None = None

class CdmConfig(BaseModel):
    """
    Holds CDM schemas path from and names of manifest in scope from config
    """
    schema_root: Path = Path(
        "/app/vendor/cdm/schemaDocuments"
    )
    manifests: tuple[ManifestSpec, ...] = Field(min_length=1)

class EmbeddingConfig(BaseModel):
    """
    Embedding model config
    """
    model: str = "text-embedding-3-small"

class RetrievalConfig(BaseModel):
    """
    Retrieval parameter config
    """
    top_k: int = Field(default=8, ge=1)
    candidate_pool_size: int = Field(default=30, ge=1)
    max_context_chunks: int = Field(default=12, ge=1)
    max_entity_expansions: int = Field(default=3, ge=1)
    max_chunks_per_entity: int = Field(default=4, ge=1)
    max_relationship_chunks: int = Field(default=4, ge=1)


class RerankerConfig(BaseModel):
    """Cohere second-stage reranker configuration"""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
    )

    model: str = Field(default="rerank-v4.0-fast", min_length=1)
    max_tokens_per_doc: int = Field(default=4_096, ge=1)
    timeout: float = Field(default=30.0, gt=0)


class EvaluationConfig(BaseModel):
    """Ragas evaluation and synthetic test-set configuration"""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
    )

    judge_model: str = Field(default="gpt-5.6-sol", min_length=1)
    generator_model: str = Field(default="gpt-5.6-sol", min_length=1)
    testset_size: int = Field(default=20, ge=1)
    max_source_chunks: int = Field(default=250, ge=1)
    max_tokens: int = Field(default=4_096, ge=1)


class IngestionConfig(BaseModel):
    """
    Ingestion pipeline config
    """
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
    )

    collection_name: str = Field(min_length=1)
    batch_size: int = Field(ge=1)
    upsert_max_retries: int = Field(default=3, ge=0)
    retry_backoff_seconds: float = Field(default=1.0, ge=0)
    source_revision: str = Field(min_length=1)


class Settings(BaseSettings):
    """
    Holds settings from config
    """
    model_config = SettingsConfigDict(env_file=".env")

    openai_api_key: SecretStr
    cohere_api_key: SecretStr | None = None
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_timeout: int = Field(default=60, ge=1)

    cdm: CdmConfig
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    ingestion: IngestionConfig

@lru_cache
def get_settings(config_path: str ="configs/config.yaml") -> Settings:
    """Load and cache settings from a YAML file"""
    path = Path(config_path)
    raw: dict[str, Any] = {}
    if path.is_file():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected a mapping in {path}")
        raw = loaded
    return Settings(**raw)
