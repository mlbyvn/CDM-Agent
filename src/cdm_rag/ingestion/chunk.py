from collections.abc import Iterable
from cdm_rag.data_models.chunks import Chunk
from cdm_rag.data_models.entities import AttributeRecord, EntityRecord
from cdm_rag.data_models.relations import RelationshipRecord


def _clean_text(value: str | None) -> str | None:
    """
    Normalize CDM text descriptions

    :param value: Text description
    :return: Normalized text description
    """
    if value is None:
        return None

    cleaned = " ".join(value.split())
    return cleaned or None


def _entity_name(entity_id: str) -> str:
    """
    Extract the entity name from an absolute CDM corpus path

    :param entity_id: Absolute CDM corpus path
    :return: Entity name
    """
    return entity_id.rsplit("/", 1)[-1]


def create_attribute_chunk(
    entity: EntityRecord,
    attribute: AttributeRecord,
) -> Chunk:
    """
    Creates one self-contained chunk for an entity attribute

    :param entity: Entity record
    :param attribute: Attribute record
    :return: Chunk
    """
    content_lines = [
        "Record type: attribute",
        f"Model: {entity.model_id}",
        f"Entity: {entity.name}",
        f"Attribute: {attribute.name}",
        f"Attribute kind: {attribute.kind}",
    ]

    display_name = _clean_text(attribute.display_name)
    if display_name and display_name != attribute.name:
        content_lines.append(f"Display name: {display_name}")

    description = _clean_text(attribute.description)
    if description:
        content_lines.append(f"Description: {description}")

    related_entity_ids: tuple[str, ...] = ()
    if attribute.kind == "type_attribute":
        if attribute.data_type:
            content_lines.append(
                f"Data type: {attribute.data_type}"
            )

        if attribute.data_format and attribute.data_format != "UNKNOWN":
            content_lines.append(
                f"Data format: {attribute.data_format}"
            )

        if attribute.nullable is not None:
            content_lines.append(
                "Nullable: " + ("yes" if attribute.nullable else "no")
            )

        if attribute.primary_key is not None:
            content_lines.append(
                "Primary key: "
                + ("yes" if attribute.primary_key else "no")
            )
    elif attribute.target_entity:
        content_lines.extend(
            (
                f"Referenced entity: {attribute.target_entity}",
                (
                    f"Relationship: {entity.name}.{attribute.name} "
                    f"references {attribute.target_entity}"
                ),
            )
        )
        related_entity_ids = (attribute.target_entity,)
    else:
        content_lines.append(
            "Referenced entity: unspecified entity-valued attribute"
        )

    return Chunk(
        chunk_id=(
            f"attribute-detail:{entity.entity_id}:"
            f"{attribute.kind}:{attribute.name}"
        ),
        record_type="entity",
        chunk_type="attribute_detail",
        model_id=entity.model_id,
        entity_id=entity.entity_id,
        entity_name=entity.name,
        attribute_names=(attribute.name,),
        related_entity_ids=related_entity_ids,
        source=entity.source,
        source_revision=entity.source_revision,
        content="\n".join(content_lines),
    )


def create_entity_chunks(entity: EntityRecord) -> list[Chunk]:
    """
    Creates an entity summary followed by one chunk per attribute

    :param entity: Entity record
    :return: List of chunks
    """
    attribute_names = tuple(
        attribute.name for attribute in entity.attributes
    )
    related_entity_ids = tuple(
        dict.fromkeys(
            attribute.target_entity
            for attribute in entity.attributes
            if attribute.target_entity
        )
    )

    content_lines = [
        "Record type: entity",
        f"Model: {entity.model_id}",
        f"Entity: {entity.name}",
    ]

    display_name = _clean_text(entity.display_name)
    if display_name and display_name != entity.name:
        content_lines.append(f"Display name: {display_name}")

    description = _clean_text(entity.description)
    if description:
        content_lines.append(f"Description: {description}")

    if entity.extends_entity:
        content_lines.append(
            f"Extends entity: {entity.extends_entity}"
        )

    if entity.primary_key:
        content_lines.append(
            f"Primary key: {entity.primary_key}"
        )

    content_lines.append(f"Attribute count: {len(attribute_names)}")
    content_lines.append(
        "Declared attributes: "
        + (", ".join(attribute_names) if attribute_names else "none")
    )

    if related_entity_ids:
        content_lines.append(
            "Referenced entities: " + ", ".join(related_entity_ids)
        )

    chunks = [
        Chunk(
            chunk_id=f"entity-summary:{entity.entity_id}",
            record_type="entity",
            chunk_type="entity_summary",
            model_id=entity.model_id,
            entity_id=entity.entity_id,
            entity_name=entity.name,
            attribute_names=attribute_names,
            related_entity_ids=related_entity_ids,
            source=entity.source,
            source_revision=entity.source_revision,
            content="\n".join(content_lines),
        )
    ]

    chunks.extend(
        create_attribute_chunk(entity, attribute)
        for attribute in entity.attributes
    )
    return chunks


def create_relationship_chunk(
    relationship: RelationshipRecord,
) -> Chunk:
    """
    Creates a self-contained chunk for one directed relationship

    :param relationship: Relationship record
    :return: Chunk
    """
    from_name = _entity_name(relationship.from_entity)
    to_name = _entity_name(relationship.to_entity)

    content_lines = [
        "Record type: relationship",
        f"Model: {relationship.model_id}",
    ]

    relationship_name = _clean_text(relationship.name)
    if relationship_name:
        content_lines.append(
            f"Relationship name: {relationship_name}"
        )

    content_lines.extend(
        (
            f"From entity: {from_name}",
            f"From attribute: {relationship.from_attribute}",
            f"To entity: {to_name}",
            f"To attribute: {relationship.to_attribute}",
            (
                f"Relationship: "
                f"{from_name}.{relationship.from_attribute} references "
                f"{to_name}.{relationship.to_attribute}"
            ),
            f"Direction: {from_name} -> {to_name}",
        )
    )

    return Chunk(
        chunk_id=(
            f"relationship:{relationship.model_id}:"
            f"{relationship.from_entity}:{relationship.from_attribute}:"
            f"{relationship.to_entity}:{relationship.to_attribute}"
        ),
        record_type="relationship",
        chunk_type="relationship",
        model_id=relationship.model_id,
        entity_id=None,
        entity_name=None,
        attribute_names=(
            relationship.from_attribute,
            relationship.to_attribute,
        ),
        related_entity_ids=(
            relationship.from_entity,
            relationship.to_entity,
        ),
        source=relationship.source,
        source_revision=relationship.source_revision,
        content="\n".join(content_lines),
    )


def create_chunks(
    entities: Iterable[EntityRecord],
    relationships: Iterable[RelationshipRecord],
) -> list[Chunk]:
    """
    Converts entity and relationship records into retrieval chunks

    :param entities: Iterable of entity records
    :param relationships: Iterable of relationship records
    :return: List of chunks
    """
    chunks: list[Chunk] = []

    for entity in entities:
        chunks.extend(create_entity_chunks(entity))

    for relationship in relationships:
        chunks.append(create_relationship_chunk(relationship))

    return chunks
