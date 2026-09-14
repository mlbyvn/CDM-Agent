from collections.abc import Callable
from typing import Literal, Self

from cdm.objectmodel import CdmE2ERelationship
from pydantic import BaseModel, ConfigDict, Field


class RelationshipRecord(BaseModel):
    """
    Represents a relationship between two CDM entity attributes
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    record_type: Literal["relationship"] = "relationship"
    model_id: str = Field(min_length=1)
    name: str | None = None
    from_entity: str = Field(min_length=1)
    from_attribute: str = Field(min_length=1)
    to_entity: str = Field(min_length=1)
    to_attribute: str = Field(min_length=1)
    source: str = Field(min_length=1)
    source_revision: str = Field(min_length=1)

    @classmethod
    def from_cdm(
        cls,
        relationship: CdmE2ERelationship,
        *,
        model_id: str,
        source: str,
        source_revision: str,
        absolute_path: Callable[[str], str | None],
    ) -> Self:
        """
        Convert an SDK relationship into a pydantic model while preserving edge direction

        :param relationship: CDM relationship to convert
        :param model_id: ID of the model that the relationship belongs to (e.g., core or RetailBankingCoreDataModel)
        :param source: Source of the relationship
        :param source_revision: commit hash for debugging
        :param absolute_path: Function to resolve a relative path to an absolute path
        :return: RelationshipRecord
        """
        from_entity = relationship.from_entity
        if not from_entity:
            raise ValueError("CDM relationship is missing required endpoint 'from_entity'")

        from_attribute = relationship.from_entity_attribute
        if not from_attribute:
            raise ValueError("CDM relationship is missing required endpoint 'from_entity_attribute'")

        to_entity = relationship.to_entity
        if not to_entity:
            raise ValueError("CDM relationship is missing required endpoint 'to_entity'")

        to_attribute = relationship.to_entity_attribute
        if not to_attribute:
            raise ValueError("CDM relationship is missing required endpoint 'to_entity_attribute'")

        absolute_from_entity = absolute_path(from_entity)
        if not absolute_from_entity:
            raise ValueError(f"Unable to create an absolute corpus path for relationship endpoint 'from_entity': {from_entity}")

        absolute_to_entity = absolute_path(to_entity)
        if not absolute_to_entity:
            raise ValueError(f"Unable to create an absolute corpus path for relationship endpoint 'to_entity': {to_entity}")

        return cls(
            model_id=model_id,
            name=relationship.name or None,
            from_entity=absolute_from_entity,
            from_attribute=from_attribute,
            to_entity=absolute_to_entity,
            to_attribute=to_attribute,
            source=source,
            source_revision=source_revision,
        )
