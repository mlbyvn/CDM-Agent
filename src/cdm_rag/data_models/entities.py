from collections.abc import Iterable, Iterator
from typing import Literal, Self

from cdm.objectmodel import (
    CdmAttributeGroupDefinition,
    CdmAttributeGroupReference,
    CdmEntityAttributeDefinition,
    CdmEntityDefinition,
    CdmObjectReference,
    CdmTypeAttributeDefinition,
)
from pydantic import BaseModel, ConfigDict, Field


def _reference_name(
        reference: CdmObjectReference | None,
) -> str | None:
    """
    Handle named and explicit references

    :param reference: CDM object reference
    :return: str or None
    """
    if reference is None:
        return None

    named_reference = reference.named_reference
    if named_reference:
        return named_reference

    explicit_reference = reference.explicit_reference
    if explicit_reference is not None:
        return explicit_reference.get_name()

    return None


def _attribute_group_definition(
    reference: CdmAttributeGroupReference,
) -> CdmAttributeGroupDefinition:
    """
    CDM entities may organize attributes into groups

    :param reference: CDM object reference
    :return: CdmAttributeGroupDefinition
    """
    definition = reference.explicit_reference
    if not isinstance(definition, CdmAttributeGroupDefinition):
        definition = reference.fetch_object_definition()

    if not isinstance(definition, CdmAttributeGroupDefinition):
        group_name = reference.fetch_object_definition_name() or "<name_missing>"
        raise ValueError(f"Unable to resolve CDM attribute group: {group_name}")

    return definition


def _iter_supported_attributes(
    attributes: Iterable[object],
    entity_name: str,
    active_group_ids: frozenset[int] = frozenset(),
) -> Iterator[CdmTypeAttributeDefinition | CdmEntityAttributeDefinition]:
    """
    Walks through an entity’s attributes and produces a flat sequence

    :param attributes: CDM attributes
    :param entity_name: Name of the entity
    :param active_group_ids: Set of active group IDs
    :return: Iterator of supported attributes
    """
    for attribute in attributes:
        if isinstance(
            attribute,
            (CdmTypeAttributeDefinition, CdmEntityAttributeDefinition),
        ):
            yield attribute
            continue

        if isinstance(attribute, CdmAttributeGroupReference):
            group = _attribute_group_definition(attribute)
        elif isinstance(attribute, CdmAttributeGroupDefinition):
            group = attribute
        else:
            raise TypeError(f"Unsupported CDM attribute type in {entity_name}: {type(attribute)}")

        # cycle detection
        group_id = id(group)
        if group_id in active_group_ids:
            raise ValueError(
                f"Cyclic CDM attribute group in {entity_name}: {group.get_name()}")

        yield from _iter_supported_attributes(
            group.members,
            entity_name=entity_name,
            active_group_ids=active_group_ids | {group_id},
        )


class AttributeRecord(BaseModel):
    """
    CDM attribute represented as pydantic model
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    kind: Literal["type_attribute", "entity_attribute"]
    name: str = Field(min_length=1)
    display_name: str | None = None
    description: str | None = None
    data_type: str | None = None
    data_format: str | None = None
    nullable: bool | None = None
    primary_key: bool | None = None
    target_entity: str | None = None

    @classmethod
    def from_cdm(
        cls,
        attribute: CdmTypeAttributeDefinition | CdmEntityAttributeDefinition,
    ) -> Self:
        """
        Convert a supported CDM SDK attribute into an pydantic attribute record

        :param attribute: CDM attribute
        :return: AttributeRecord
        """
        if isinstance(attribute, CdmTypeAttributeDefinition):
            return cls(
                kind="type_attribute",
                name=attribute.name,
                display_name=attribute.display_name,
                description=attribute.description,
                data_type=_reference_name(attribute.data_type),
                data_format=attribute.data_format.name,
                nullable=attribute.is_nullable,
                primary_key=attribute.is_primary_key,
            )

        if isinstance(attribute, CdmEntityAttributeDefinition):
            return cls(
                kind="entity_attribute",
                name=attribute.name,
                display_name=attribute.display_name,
                description=attribute.description,
                target_entity=_reference_name(attribute.entity),
            )

        raise TypeError(
            f"Unsupported CDM attribute type: {type(attribute)}"
        )


class EntityRecord(BaseModel):
    """
    CDM entity represented as pydantic model
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    record_type: Literal["entity"] = "entity"
    model_id: str = Field(min_length=1)
    entity_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    display_name: str | None = None
    description: str | None = None
    version: str | None = None
    primary_key: str | None = None
    extends_entity: str | None = None
    attributes: tuple[AttributeRecord, ...]
    source: str = Field(min_length=1)
    source_revision: str = Field(min_length=1)

    @classmethod
    def from_cdm(
        cls,
        entity: CdmEntityDefinition,
        model_id: str,
        entity_path: str,
        source_revision: str,
    ) -> Self:
        """

        :param entity: CdmEntityDefinition object
        :param model_id: Determines which CDM model this entity belongs to (e.g., core or RetailBankingCoreDataModel)
        :param entity_path: path to the entity object file
        :param source_revision: commit hash for debugging
        :return: EntityRecord
        """
        attributes = tuple(
            AttributeRecord.from_cdm(attribute)
            for attribute in _iter_supported_attributes(
                entity.attributes,
                entity_name=entity.entity_name,
            )
        )

        return cls(
            model_id=model_id,
            entity_id=entity_path,
            name=entity.entity_name,
            display_name=entity.display_name,
            description=entity.description,
            version=entity.version,
            primary_key=entity.primary_key,
            extends_entity=_reference_name(entity.extends_entity),
            attributes=attributes,
            source=entity_path,
            source_revision=source_revision,
        )
