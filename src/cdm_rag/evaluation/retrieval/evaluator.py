import asyncio
from time import perf_counter
from typing import Any, Protocol
from cdm_rag.evaluation.metrics import mean_score, score_value
from cdm_rag.evaluation.models import (
    EvaluationCase,
    RetrievalCaseAssessment,
    RetrievalEvaluationReport,
    RetrievalMetricScores,
)
from cdm_rag.retrieval.retriever import CdmRetriever


class AsyncMetric(Protocol):
    """Minimal interface implemented by Ragas collections metrics"""

    async def ascore(self, **kwargs: Any) -> Any: ...


class RetrievalEvaluator:
    """Assess retrieval with Ragas context precision and context recall"""

    def __init__(
        self,
        retriever: CdmRetriever,
        context_precision: AsyncMetric,
        context_recall: AsyncMetric,
        judge_model: str,
    ) -> None:
        self.retriever = retriever
        self.context_precision = context_precision
        self.context_recall = context_recall
        self.judge_model = judge_model

    async def evaluate(
        self,
        cases: list[EvaluationCase],
    ) -> RetrievalEvaluationReport:
        """
        Run the live retriever and score its contexts for every case

        :param cases: Evaluation cases to run
        :return: Evaluation report
        """
        if not cases:
            raise ValueError("At least one evaluation case is required")

        started_at = perf_counter()
        assessments: list[RetrievalCaseAssessment] = []
        for index, case in enumerate(cases, start=1):
            retrieved = await self.retriever.retrieve(
                case.user_input,
                model_id=case.model_id,
            )
            contexts = [result.chunk.content for result in retrieved]

            if contexts:
                precision_result, recall_result = await asyncio.gather(
                    self.context_precision.ascore(
                        user_input=case.user_input,
                        reference=case.reference,
                        retrieved_contexts=contexts,
                    ),
                    self.context_recall.ascore(
                        user_input=case.user_input,
                        reference=case.reference,
                        retrieved_contexts=contexts,
                    ),
                )
                scores = RetrievalMetricScores(
                    context_precision=score_value(precision_result),
                    context_recall=score_value(recall_result),
                )
            else:
                scores = RetrievalMetricScores(
                    context_precision=0.0,
                    context_recall=0.0,
                )

            assessments.append(
                RetrievalCaseAssessment(
                    case_id=case.case_id or f"case-{index}",
                    user_input=case.user_input,
                    reference=case.reference,
                    model_id=case.model_id,
                    retrieved_chunk_ids=tuple(
                        result.chunk.chunk_id for result in retrieved
                    ),
                    retrieved_context_count=len(contexts),
                    scores=scores,
                )
            )

        return RetrievalEvaluationReport(
            judge_model=self.judge_model,
            case_count=len(assessments),
            duration_seconds=perf_counter() - started_at,
            averages=RetrievalMetricScores(
                context_precision=mean_score(
                    item.scores.context_precision for item in assessments
                ),
                context_recall=mean_score(
                    item.scores.context_recall for item in assessments
                ),
            ),
            cases=tuple(assessments),
        )
