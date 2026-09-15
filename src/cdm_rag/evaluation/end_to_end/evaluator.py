import asyncio
from time import perf_counter
from typing import Any, Protocol
from cdm_rag.evaluation.metrics import mean_score, score_value
from cdm_rag.evaluation.models import (
    EndToEndCaseAssessment,
    EndToEndEvaluationReport,
    EvaluationCase,
    NvidiaMetricScores,
)
from cdm_rag.retrieval.answer_service import AnswerService


class AsyncMetric(Protocol):
    """Minimal interface implemented by Ragas collections metrics"""

    async def ascore(self, **kwargs: Any) -> Any: ...


class EndToEndEvaluator:
    """Assess complete answers using the three Ragas NVIDIA metrics"""

    def __init__(
        self,
        answer_service: AnswerService,
        answer_accuracy: AsyncMetric,
        context_relevance: AsyncMetric,
        response_groundedness: AsyncMetric,
        judge_model: str,
    ) -> None:
        self.answer_service = answer_service
        self.answer_accuracy = answer_accuracy
        self.context_relevance = context_relevance
        self.response_groundedness = response_groundedness
        self.judge_model = judge_model

    async def evaluate(
        self,
        cases: list[EvaluationCase],
    ) -> EndToEndEvaluationReport:
        """
        Run retrieval and generation, then score every answer

        :param cases: Evaluation cases to run
        :return: Evaluation report
        """
        if not cases:
            raise ValueError("At least one evaluation case is required")

        started_at = perf_counter()
        assessments: list[EndToEndCaseAssessment] = []
        for index, case in enumerate(cases, start=1):
            retrieved = await self.answer_service.retriever.retrieve(
                case.user_input,
                model_id=case.model_id,
            )
            answer = await self.answer_service.answer_from_chunks(
                case.user_input,
                retrieved,
            )
            contexts = [result.chunk.content for result in retrieved]

            accuracy_task = self.answer_accuracy.ascore(
                user_input=case.user_input,
                response=answer.answer,
                reference=case.reference,
            )
            if contexts:
                accuracy_result, relevance_result, groundedness_result = (
                    await asyncio.gather(
                        accuracy_task,
                        self.context_relevance.ascore(
                            user_input=case.user_input,
                            retrieved_contexts=contexts,
                        ),
                        self.response_groundedness.ascore(
                            response=answer.answer,
                            retrieved_contexts=contexts,
                        ),
                    )
                )
                scores = NvidiaMetricScores(
                    answer_accuracy=score_value(accuracy_result),
                    context_relevance=score_value(relevance_result),
                    response_groundedness=score_value(
                        groundedness_result
                    ),
                )
            else:
                accuracy_result = await accuracy_task
                scores = NvidiaMetricScores(
                    answer_accuracy=score_value(accuracy_result),
                    context_relevance=0.0,
                    response_groundedness=0.0,
                )

            assessments.append(
                EndToEndCaseAssessment(
                    case_id=case.case_id or f"case-{index}",
                    user_input=case.user_input,
                    reference=case.reference,
                    response=answer.answer,
                    model_id=case.model_id,
                    retrieved_chunk_ids=tuple(
                        result.chunk.chunk_id for result in retrieved
                    ),
                    retrieved_context_count=len(contexts),
                    scores=scores,
                )
            )

        return EndToEndEvaluationReport(
            judge_model=self.judge_model,
            case_count=len(assessments),
            duration_seconds=perf_counter() - started_at,
            averages=NvidiaMetricScores(
                answer_accuracy=mean_score(
                    item.scores.answer_accuracy for item in assessments
                ),
                context_relevance=mean_score(
                    item.scores.context_relevance for item in assessments
                ),
                response_groundedness=mean_score(
                    item.scores.response_groundedness
                    for item in assessments
                ),
            ),
            cases=tuple(assessments),
        )
