"""
CLI for test purposes, vibecoded
"""

import argparse
import asyncio
import logging

from cdm_rag.api.dependencies import create_answer_service
from cdm_rag.config import Settings, get_settings
from cdm_rag.db.connection import create_qdrant_client
from cdm_rag.db.vec_db import QdrantVectorStore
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
        await client.close()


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
    else:
        await run_chat(settings, model_id=args.model_id)


def main() -> None:
    """Configure logging and run the async CLI."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
