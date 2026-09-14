from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class Chunk(BaseModel):
    """
    Chunk representation
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    chunk_id: str = Field(min_length=1)
    record_type: Literal["entity", "relationship"]
    chunk_type: Literal[
        "entity_summary",
        "attribute_detail",
        "relationship",
    ]
    model_id: str = Field(min_length=1)
    entity_id: str | None = None
    entity_name: str | None = None
    attribute_names: tuple[str, ...] | None = None
    related_entity_ids: tuple[str, ...] = ()
    source: str = Field(min_length=1)
    source_revision: str = Field(min_length=1)
    content: str = Field(min_length=1)

