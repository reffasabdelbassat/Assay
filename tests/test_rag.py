import json

import pytest

from assay.models import JudgeSettings, ProviderResponse
from assay.rag import (
    MeanReciprocalRank,
    RAGEvaluationConfig,
    RAGTrace,
    RetrievalRecallAtK,
    evaluate_rag,
    load_rag_dataset,
)


def _trace() -> RAGTrace:
    return RAGTrace(
        id="capital",
        question="What is the capital of France?",
        answer="Paris is the capital of France.",
        relevant_document_ids=["doc-paris", "doc-france"],
        retrieved_documents=[
            {"id": "doc-noise", "text": "Unrelated."},
            {"id": "doc-paris", "text": "Paris is the capital of France."},
            {"id": "doc-france", "text": "France is in Europe."},
        ],
    )


def test_retrieval_recall_and_mrr_are_separate_metrics() -> None:
    trace = _trace()

    recall = RetrievalRecallAtK(2).score(trace)
    mrr = MeanReciprocalRank().score(trace)

    assert recall.scorer == "recall_at_2"
    assert recall.score == 0.5
    assert recall.details["found_relevant_ids"] == ["doc-paris"]
    assert mrr.score == 0.5
    assert mrr.details["first_relevant_rank"] == 2


def test_retrieval_metrics_are_unscored_when_no_gold_relevant_ids() -> None:
    trace = _trace().model_copy(update={"relevant_document_ids": []})

    assert RetrievalRecallAtK(5).score(trace).details["scored"] is False
    assert MeanReciprocalRank().score(trace).details["scored"] is False


def test_rag_dataset_loader_reports_duplicate_trace_ids(tmp_path) -> None:
    path = tmp_path / "rag.jsonl"
    row = {"id": "same", "question": "Q?", "answer": "A"}
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate RAG trace id 'same'"):
        load_rag_dataset(path)


@pytest.mark.asyncio
async def test_rag_judge_scores_faithfulness_and_relevance_separately() -> None:
    class FakeJudgeProvider:
        name = "fake-judge"

        def __init__(self) -> None:
            self.payloads = []

        async def generate(self, *, prompt: str, **kwargs) -> ProviderResponse:
            payload = json.loads(prompt.split("Evaluation data: ", 1)[1])
            self.payloads.append(payload)
            return ProviderResponse(
                output='{"score":0.8,"reason":"Supported and on topic."}',
                input_tokens=12,
                output_tokens=7,
            )

    provider = FakeJudgeProvider()
    config = RAGEvaluationConfig(
        retrieval_k=2,
        judge=JudgeSettings(
            provider="openai",
            model="fake",
            rubric="Be strict.",
            prices={"input_per_token": 0.000001, "output_per_token": 0.000002},
        ),
    )

    result = await evaluate_rag([_trace()], config, judge_provider=provider)

    scores = {score["scorer"]: score for score in result["examples"][0]["scores"]}
    assert scores["recall_at_2"]["score"] == 0.5
    assert scores["mrr"]["score"] == 0.5
    assert scores["faithfulness"]["score"] == 0.8
    assert scores["answer_relevance"]["score"] == 0.8
    assert "Document doc-paris" in provider.payloads[0]["context"]
    assert "context" not in provider.payloads[1]
    assert result["summary"]["averages"]["faithfulness"] == 0.8
    assert result["summary"]["total_judge_cost"] > 0
