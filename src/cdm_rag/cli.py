"""
CLI for test purposes, vibecoded
"""

import argparse
import asyncio
import logging
from pathlib import Path

from ragas.metrics.collections import (
    AnswerAccuracy,
    ContextPrecision,
    ContextRecall,
    ContextRelevance,
    ResponseGroundedness,
)

from cdm_rag.api.dependencies import create_answer_service, create_retriever
from cdm_rag.config import Settings, get_settings
from cdm_rag.db.connection import create_qdrant_client
from cdm_rag.db.vec_db import QdrantVectorStore
from cdm_rag.evaluation.end_to_end.evaluator import EndToEndEvaluator
from cdm_rag.evaluation.models import (
    EndToEndEvaluationReport,
    RetrievalEvaluationReport,
)
from cdm_rag.evaluation.ragas_factory import (
    create_ragas_judge,
    create_ragas_testset_generator,
)
from cdm_rag.evaluation.retrieval.evaluator import RetrievalEvaluator
from cdm_rag.evaluation.testcases import (
    PrechunkedCdmTestsetGenerator,
    load_test_cases,
    write_testset,
)
from cdm_rag.ingestion.cdm_loader import CdmModelLoader
from cdm_rag.ingestion.embed import OpenAIEmbeddingsModel
from cdm_rag.ingestion.pipeline import CdmIngestionPipeline


async def run_ingestion(
    settings: Settings,
    *,
    recreate_collection: bool,
) -> None:
    """Run ingestion and print its validated result."""
    client = create_qdrant_client(settings)
    try:
        pipeline = CdmIngestionPipeline(
            loader=CdmModelLoader(settings.cdm),
            embedding_model=OpenAIEmbeddingsModel(
                model_name=settings.embedding.model,
                api_key=settings.openai_api_key,
            ),
            vector_store=QdrantVectorStore(client),
            config=settings.ingestion,
        )
        result = await pipeline.run(
            recreate_collection=recreate_collection
        )
        print(result.model_dump_json(indent=2))
    finally:
        await client.close()


async def run_chat(
    settings: Settings,
    *,
    model_id: str | None,
) -> None:
    """Run an interactive terminal chat against the CDM answer service."""
    answer_service, client = create_answer_service(settings)
    print("CDM chat ready. Type 'exit' or 'quit' to stop.")
    try:
        while True:
            try:
                question = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if question.casefold() in {"exit", "quit"}:
                break
            if not question:
                continue

            result = await answer_service.answer(
                question,
                model_id=model_id,
            )
            print(f"\nAssistant: {result.answer}")
            if result.sources:
                print("\nSources:")
                for source in result.sources:
                    print(
                        f"  [{source.citation}] "
                        f"{source.chunk_id} ({source.source})"
                    )
    finally:
        await answer_service.aclose()
        await client.close()


def _write_or_print_report(
    report: RetrievalEvaluationReport | EndToEndEvaluationReport,
    output: Path | None,
) -> None:
    serialized = report.model_dump_json(indent=2)
    if output is None:
        print(serialized)
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(serialized + "\n", encoding="utf-8")
    print(f"Evaluation report written to {output}")


async def run_testset_generation(
    settings: Settings,
    *,
    output: Path,
    testset_size: int,
    max_source_chunks: int,
    model_id: str | None,
) -> None:
    """Generate labelled Ragas cases from the ingested CDM chunks."""
    qdrant_client = create_qdrant_client(settings)
    generator, openai_client = create_ragas_testset_generator(settings)
    try:
        testset = await PrechunkedCdmTestsetGenerator(
            vector_store=QdrantVectorStore(qdrant_client),
            collection_name=settings.ingestion.collection_name,
            generator=generator,
        ).generate(
            testset_size=testset_size,
            max_source_chunks=max_source_chunks,
            model_id=model_id,
        )
        write_testset(testset, output, model_id=model_id)
        print(f"Generated {len(testset.samples)} cases in {output}")
    finally:
        openai_client.close()
        await qdrant_client.close()


async def run_retrieval_evaluation(
    settings: Settings,
    *,
    dataset: Path,
    output: Path | None,
) -> None:
    """Evaluate the retriever with context precision and context recall."""
    cases = load_test_cases(dataset)
    qdrant_client = create_qdrant_client(settings)
    judge, judge_client = create_ragas_judge(settings)
    retriever = create_retriever(settings, qdrant_client)
    try:
        evaluator = RetrievalEvaluator(
            retriever=retriever,
            context_precision=ContextPrecision(llm=judge),
            context_recall=ContextRecall(llm=judge),
            judge_model=settings.evaluation.judge_model,
        )
        report = await evaluator.evaluate(cases)
        _write_or_print_report(report, output)
    finally:
        await retriever.aclose()
        await judge_client.close()
        await qdrant_client.close()


async def run_end_to_end_evaluation(
    settings: Settings,
    *,
    dataset: Path,
    output: Path | None,
) -> None:
    """Evaluate full RAG answers with Ragas' NVIDIA metric suite."""
    cases = load_test_cases(dataset)
    answer_service, qdrant_client = create_answer_service(settings)
    judge, judge_client = create_ragas_judge(settings)
    try:
        evaluator = EndToEndEvaluator(
            answer_service=answer_service,
            answer_accuracy=AnswerAccuracy(llm=judge),
            context_relevance=ContextRelevance(llm=judge),
            response_groundedness=ResponseGroundedness(llm=judge),
            judge_model=settings.evaluation.judge_model,
        )
        report = await evaluator.evaluate(cases)
        _write_or_print_report(report, output)
    finally:
        await answer_service.aclose()
        await judge_client.close()
        await qdrant_client.close()


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(description="CDM RAG utilities")
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to the YAML configuration file",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Ingest CDM schemas")
    ingest.add_argument(
        "--recreate",
        action="store_true",
        help="Replace the existing Qdrant collection",
    )

    chat = subparsers.add_parser("chat", help="Start interactive chat")
    chat.add_argument(
        "--model-id",
        help="Restrict retrieval to one configured model ID",
    )

    generate = subparsers.add_parser(
        "generate-testset",
        help="Generate Ragas cases from the ingested CDM chunks",
    )
    generate.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination .jsonl file",
    )
    generate.add_argument(
        "--testset-size",
        type=int,
        help="Number of cases; defaults to evaluation.testset_size",
    )
    generate.add_argument(
        "--max-source-chunks",
        type=int,
        help="Maximum source chunks; defaults to evaluation.max_source_chunks",
    )
    generate.add_argument(
        "--model-id",
        help="Generate cases from only one configured CDM model",
    )

    for command, help_text in (
        (
            "evaluate-retrieval",
            "Evaluate context precision and context recall",
        ),
        (
            "evaluate-end-to-end",
            "Evaluate answers with the Ragas NVIDIA metrics",
        ),
    ):
        evaluation = subparsers.add_parser(command, help=help_text)
        evaluation.add_argument(
            "--dataset",
            type=Path,
            required=True,
            help="Labelled .json or .jsonl evaluation dataset",
        )
        evaluation.add_argument(
            "--output",
            type=Path,
            help="Optional destination for the JSON report",
        )
    return parser


async def async_main() -> None:
    """Dispatch the selected CLI command."""
    args = build_parser().parse_args()
    settings = get_settings(args.config)

    if args.command == "ingest":
        await run_ingestion(
            settings,
            recreate_collection=args.recreate,
        )
    elif args.command == "chat":
        await run_chat(settings, model_id=args.model_id)
    elif args.command == "generate-testset":
        await run_testset_generation(
            settings,
            output=args.output,
            testset_size=(
                args.testset_size or settings.evaluation.testset_size
            ),
            max_source_chunks=(
                args.max_source_chunks
                or settings.evaluation.max_source_chunks
            ),
            model_id=args.model_id,
        )
    elif args.command == "evaluate-retrieval":
        await run_retrieval_evaluation(
            settings,
            dataset=args.dataset,
            output=args.output,
        )
    else:
        await run_end_to_end_evaluation(
            settings,
            dataset=args.dataset,
            output=args.output,
        )


def main() -> None:
    """Configure logging and run the async CLI."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
