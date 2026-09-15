from pydantic import BaseModel, ConfigDict, Field


class EvaluationCase(BaseModel):
    """One labelled question used by retrieval and end-to-end evaluation"""

    model_config = ConfigDict(
        frozen=True,
        extra="ignore",
        str_strip_whitespace=True,
    )

    case_id: str | None = Field(default=None, min_length=1)
    user_input: str = Field(min_length=1)
    reference: str = Field(min_length=1)
    model_id: str | None = Field(default=None, min_length=1)


class RetrievalMetricScores(BaseModel):
    """Ragas retrieval scores on a zero-to-one scale."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    context_precision: float | None = Field(default=None, ge=0, le=1)
    context_recall: float | None = Field(default=None, ge=0, le=1)


class NvidiaMetricScores(BaseModel):
    """Ragas NVIDIA metric scores on a zero-to-one scale"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    answer_accuracy: float | None = Field(default=None, ge=0, le=1)
    context_relevance: float | None = Field(default=None, ge=0, le=1)
    response_groundedness: float | None = Field(default=None, ge=0, le=1)


class RetrievalCaseAssessment(BaseModel):
    """Retrieval result and metric scores for one evaluation case"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str
    user_input: str
    reference: str
    model_id: str | None
    retrieved_chunk_ids: tuple[str, ...]
    retrieved_context_count: int = Field(ge=0)
    scores: RetrievalMetricScores


class RetrievalEvaluationReport(BaseModel):
    """Aggregate and per-case retrieval evaluation results"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    judge_model: str
    case_count: int = Field(ge=1)
    duration_seconds: float = Field(ge=0)
    averages: RetrievalMetricScores
    cases: tuple[RetrievalCaseAssessment, ...]


class EndToEndCaseAssessment(BaseModel):
    """Generated answer, supporting chunks, and NVIDIA metric scores"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str
    user_input: str
    reference: str
    response: str
    model_id: str | None
    retrieved_chunk_ids: tuple[str, ...]
    retrieved_context_count: int = Field(ge=0)
    scores: NvidiaMetricScores


class EndToEndEvaluationReport(BaseModel):
    """Aggregate and per-case end-to-end evaluation results"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    judge_model: str
    case_count: int = Field(ge=1)
    duration_seconds: float = Field(ge=0)
    averages: NvidiaMetricScores
    cases: tuple[EndToEndCaseAssessment, ...]
