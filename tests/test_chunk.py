import unittest

from cdm_rag.data_models.entities import AttributeRecord, EntityRecord
from cdm_rag.data_models.relations import RelationshipRecord
from cdm_rag.ingestion.chunk import (
    create_entity_chunks,
    create_relationship_chunk,
)


class ChunkFallbackTests(unittest.TestCase):
    def test_entity_and_attributes_have_structural_fallback_content(self) -> None:
        entity = EntityRecord(
            model_id="retail_banking",
            entity_id="cdm:/banking/Account.cdm.json/Account",
            name="Account",
            attributes=(
                AttributeRecord(
                    kind="type_attribute",
                    name="accountId",
                    data_type="guid",
                    data_format="GUID",
                    nullable=False,
                    primary_key=True,
                ),
                AttributeRecord(
                    kind="entity_attribute",
                    name="owner",
                    target_entity="Contact",
                ),
            ),
            source="cdm:/banking/Account.cdm.json/Account",
            source_revision="abc123",
        )

        chunks = create_entity_chunks(entity)

        self.assertEqual(3, len(chunks))
        self.assertTrue(all(chunk.content.strip() for chunk in chunks))
        self.assertIn("Entity: Account", chunks[0].content)
        self.assertIn(
            "Declared attributes: accountId, owner",
            chunks[0].content,
        )
        self.assertIn("Data type: guid", chunks[1].content)
        self.assertIn("Referenced entity: Contact", chunks[2].content)

    def test_description_whitespace_is_normalized(self) -> None:
        entity = EntityRecord(
            model_id="retail_banking",
            entity_id="cdm:/banking/Account.cdm.json/Account",
            name="Account",
            description="Represents  a\ncustomer account",
            attributes=(),
            source="cdm:/banking/Account.cdm.json/Account",
            source_revision="abc123",
        )

        summary = create_entity_chunks(entity)[0]

        self.assertIn(
            "Description: Represents a customer account",
            summary.content,
        )

    def test_relationship_without_name_has_directed_fallback_content(self) -> None:
        relationship = RelationshipRecord(
            model_id="retail_banking",
            from_entity="cdm:/banking/Account.cdm.json/Account",
            from_attribute="ownerId",
            to_entity="cdm:/common/Contact.cdm.json/Contact",
            to_attribute="contactId",
            source="cdm:/banking/model.manifest.cdm.json",
            source_revision="abc123",
        )

        chunk = create_relationship_chunk(relationship)

        self.assertIn(
            "Relationship: Account.ownerId references Contact.contactId",
            chunk.content,
        )
        self.assertIn("Direction: Account -> Contact", chunk.content)
        self.assertEqual(
            (relationship.from_entity, relationship.to_entity),
            chunk.related_entity_ids,
        )


if __name__ == "__main__":
    unittest.main()
