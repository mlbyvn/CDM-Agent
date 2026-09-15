import re

from openai import AsyncOpenAI, OpenAI
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.testset.synthesizers.generate import TestsetGenerator

from cdm_rag.config import Settings


_GPT_MODEL_PATTERN = re.compile(r"^gpt-(?P<major>\d+)(?:\.\d+)?(?:[-_]|$)")
_O_SERIES_PATTERN = re.compile(r"^o\d+(?:[-_]|$)")


def _requires_reasoning_model_args(model: str) -> bool:
    """Return whether OpenAI requires reasoning-model request arguments"""
    normalized = model.casefold()
    gpt_match = _GPT_MODEL_PATTERN.match(normalized)
    return (
        (gpt_match is not None and int(gpt_match.group("major")) >= 5)
        or _O_SERIES_PATTERN.match(normalized) is not None
        or normalized.startswith("codex-mini")
    )


def _create_openai_ragas_llm(
    model: str,
    client: OpenAI | AsyncOpenAI,
    *,
    max_tokens: int,
) -> InstructorBaseRagasLLM:
    """Create a Ragas LLM and correct dotted reasoning-model arguments"""
    llm = llm_factory(
        model,
        client=client,
        max_tokens=max_tokens,
    )
    if _requires_reasoning_model_args(model):
        model_args = getattr(llm, "model_args", None)
        if not isinstance(model_args, dict):
            raise RuntimeError("Ragas LLM does not expose model arguments")
        model_args["max_completion_tokens"] = model_args.pop(
            "max_tokens",
            max_tokens,
        )
        model_args["temperature"] = 1.0
        model_args.pop("top_p", None)
    return llm


def create_ragas_judge(
    settings: Settings,
) -> tuple[InstructorBaseRagasLLM, AsyncOpenAI]:
    """Create the asynchronous LLM judge used by all evaluation metrics"""
    client = AsyncOpenAI(
        api_key=settings.openai_api_key.get_secret_value(),
        timeout=settings.llm.timeout,
        max_retries=settings.llm.max_retries,
    )
    judge = _create_openai_ragas_llm(
        settings.evaluation.judge_model,
        client,
        max_tokens=settings.evaluation.max_tokens,
    )
    return judge, client


def create_ragas_testset_generator(
    settings: Settings,
) -> tuple[TestsetGenerator, OpenAI]:
    """Create a synchronous Ragas generator for pre-chunked CDM data"""
    client = OpenAI(
        api_key=settings.openai_api_key.get_secret_value(),
        timeout=settings.llm.timeout,
        max_retries=settings.llm.max_retries,
    )
    generator_llm = _create_openai_ragas_llm(
        settings.evaluation.generator_model,
        client,
        max_tokens=settings.evaluation.max_tokens,
    )
    generator_embeddings = OpenAIEmbeddings(
        client=client,
        model=settings.embedding.model,
    )
    return (
        TestsetGenerator(
            llm=generator_llm,
            embedding_model=generator_embeddings,
        ),
        client,
    )
