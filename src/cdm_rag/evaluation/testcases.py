import asyncio
import json
from pathlib import Path
from typing import Any
from langchain_core.documents import Document
from qdrant_client import models
from ragas.testset import Testset
from ragas.testset.synthesizers.generate import TestsetGenerator
from cdm_rag.data_models.chunks import Chunk
from cdm_rag.db.vec_db import QdrantVectorStore
from cdm_rag.evaluation.models import EvaluationCase


def load_test_cases(path: Path) -> list[EvaluationCase]:
    """
    Load labelled cases from a Ragas-compatible JSON or JSONL file

    :param path: Path to the evaluation dataset file
    :return: List of evaluation cases
    """
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation dataset does not exist: {path}")

    if path.suffix.casefold() == ".jsonl":
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif path.suffix.casefold() == ".json":
        loaded = json.loads(path.read_text(encoding="utf-8"))
        rows = loaded.get("samples") if isinstance(loaded, dict) else loaded
    else:
        raise ValueError("Evaluation datasets must use .json or .jsonl")

    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Evaluation dataset contains no cases: {path}")

    return [EvaluationCase.model_validate(row) for row in rows]


def write_testset(
    testset: Testset,
    path: Path,
    model_id: str | None,
) -> None:
    """
    Write generated Ragas samples as line-delimited JSON for review

    :param testset: Testset to write
    :param path: Path to write the testset to
    :param model_id: Model ID to include in the testset
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = testset.to_list()
    with path.open("w", encoding="utf-8") as output:
        for index, row in enumerate(rows, start=1):
            row["case_id"] = f"generated-{index}"
            if model_id is not None:
                row["model_id"] = model_id
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


class PrechunkedCdmTestsetGenerator:
    """
    Generate Ragas test cases directly from the chunks stored in Qdrant
    Based on: https://docs.ragas.io/en/stable/howtos/customizations/testgenerator/prechunked_data/
    """

    def __init__(
        self,
        vector_store: QdrantVectorStore,
        collection_name: str,
        generator: TestsetGenerator,
    ) -> None:
        self.vector_store = vector_store
        self.collection_name = collection_name
        self.generator = generator

    async def generate(
        self,
        testset_size: int,
        max_source_chunks: int,
        model_id: str | None = None,
    ) -> Testset:
        """
        Load CDM chunks and run Ragas without applying another splitter

        :param testset_size: Number of test cases to generate
        :param max_source_chunks: Maximum number of source chunks to use
        :param model_id: Model ID to filter by
        :return: Generated testset
        """
        if testset_size <= 0:
            raise ValueError("testset_size must be greater than 0")
        if max_source_chunks <= 0:
            raise ValueError("max_source_chunks must be greater than 0")

        filters = None
        if model_id is not None:
            filters = models.Filter(
                must=[
                    models.FieldCondition(
                        key="model_id",
                        match=models.MatchValue(value=model_id),
                    )
                ]
            )

        records = await self.vector_store.scroll(
            collection_name=self.collection_name,
            filters=filters,
            limit=max_source_chunks,
        )
        chunks = [self._chunk_from_record(record) for record in records]
        if not chunks:
            raise RuntimeError(
                "No CDM chunks were found for test-set generation"
            )

        documents = [
            Document(
                page_content=chunk.content,
                metadata=chunk.model_dump(
                    mode="json",
                    exclude={"content"},
                ),
            )
            for chunk in chunks
        ]
        generated = await asyncio.to_thread(
            self.generator.generate_with_chunks,
            chunks=documents,
            testset_size=testset_size,
        )
        if not isinstance(generated, Testset):
            raise RuntimeError("Ragas did not return a completed test set")
        return generated

    @staticmethod
    def _chunk_from_record(record: models.Record) -> Chunk:
        if record.payload is None:
            raise RuntimeError(f"Qdrant point {record.id} has no payload")
        try:
            return Chunk.model_validate(record.payload)
        except ValueError as error:
            raise RuntimeError(
                f"Qdrant point {record.id} contains an invalid chunk payload"
            ) from error
