"""RAG trace loading and retrieval/answer-quality evaluation."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from assay.config import _load_rubric_file
from assay.models import JudgeSettings, ScoreResult
from assay.providers.base import Provider
from assay.scorers.judge import JudgeScorer


class RetrievedDocument(BaseModel):
    """One retrieved document included in an evaluation trace."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    text: str


class RAGTrace(BaseModel):
    """Question, generated answer, and retrieval trace for one RAG example."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    answer: str
    relevant_document_ids: list[str] = Field(default_factory=list)
    retrieved_documents: list[RetrievedDocument] = Field(default_factory=list)

    @model_validator(mode="after")
    def require_unique_documents(self) -> "RAGTrace":
        document_ids = [document.id for document in self.retrieved_documents]
        if len(set(document_ids)) != len(document_ids):
            raise ValueError("retrieved_documents contains duplicate document ids")
        if len(set(self.relevant_document_ids)) != len(self.relevant_document_ids):
            raise ValueError("relevant_document_ids contains duplicate document ids")
        return self


class RAGEvaluationConfig(BaseModel):
    """Settings for retrieval and optional LLM-based RAG quality scores."""

    model_config = ConfigDict(extra="forbid")

    retrieval_k: int = Field(default=5, gt=0)
    judge: JudgeSettings | None = None


def load_rag_dataset(path: str | Path) -> list[RAGTrace]:
    """Load a JSONL file of RAG traces, reporting the exact invalid row."""
    dataset_path = Path(path)
    traces: list[RAGTrace] = []
    seen_ids: set[str] = set()
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                trace = RAGTrace.model_validate(json.loads(line))
            except (json.JSONDecodeError, ValidationError) as exc:
                raise ValueError(f"Invalid RAG trace at {dataset_path}:{line_number}: {exc}") from exc
            if trace.id in seen_ids:
                raise ValueError(f"Duplicate RAG trace id {trace.id!r} at line {line_number}")
            seen_ids.add(trace.id)
            traces.append(trace)
    return traces


def load_rag_config(path: str | Path) -> RAGEvaluationConfig:
    """Load and validate RAG evaluation YAML, including an optional judge rubric file."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw: Any = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"RAG config file must contain a YAML mapping: {config_path}")
    _load_rubric_file(raw, config_path)
    return RAGEvaluationConfig.model_validate(raw)


class RetrievalRecallAtK:
    """Recall of known relevant documents among the first k retrieved results."""

    def __init__(self, k: int) -> None:
        if k < 1:
            raise ValueError("k must be at least one")
        self.k = k
        self.name = f"recall_at_{k}"

    def score(self, trace: RAGTrace) -> ScoreResult:
        relevant = set(trace.relevant_document_ids)
        retrieved = [document.id for document in trace.retrieved_documents[: self.k]]
        found = relevant.intersection(retrieved)
        score = len(found) / len(relevant) if relevant else 0.0
        return ScoreResult(
            scorer=self.name,
            passed=score == 1.0 and bool(relevant),
            score=score,
            details={
                "k": self.k,
                "relevant_count": len(relevant),
                "found_relevant_ids": [doc_id for doc_id in retrieved if doc_id in relevant],
                "scored": bool(relevant),
            },
        )


class MeanReciprocalRank:
    """Reciprocal rank of the first known relevant retrieved document."""

    name = "mrr"

    def score(self, trace: RAGTrace) -> ScoreResult:
        relevant = set(trace.relevant_document_ids)
        rank = next((index for index, document in enumerate(trace.retrieved_documents, 1)
                     if document.id in relevant), None)
        score = 1.0 / rank if rank is not None else 0.0
        return ScoreResult(
            scorer=self.name,
            passed=score == 1.0 and bool(relevant),
            score=score,
            details={"first_relevant_rank": rank, "scored": bool(relevant)},
        )


RAGJudgeMode = Literal["faithfulness", "answer_relevance"]


class RAGJudgeScorer:
    """Judge faithfulness or answer relevance independently for a RAG trace."""

    _RUBRICS = {
        "faithfulness": (
            "Score faithfulness from 0 to 1. Check whether each factual claim in the answer is "
            "supported by the supplied retrieved context. Penalize unsupported or contradicted claims. "
            "Do not reward claims using outside knowledge."
        ),
        "answer_relevance": (
            "Score answer relevance from 0 to 1. Check whether the answer directly and sufficiently "
            "addresses the user's question. Penalize irrelevant material and important omissions."
        ),
    }

    def __init__(self, settings: JudgeSettings, provider: Provider, mode: RAGJudgeMode) -> None:
        rubric = self._RUBRICS[mode]
        if settings.rubric:
            rubric = f"{rubric}\nAdditional evaluation criteria:\n{settings.rubric}"
        judge_settings = settings.model_copy(update={"rubric": rubric, "rubric_file": None})
        self.mode = mode
        self._judge = JudgeScorer(judge_settings, provider)

    async def score(self, trace: RAGTrace) -> ScoreResult:
        context = None
        if self.mode == "faithfulness":
            context = "\n\n".join(
                f"Document {document.id}:\n{document.text}" for document in trace.retrieved_documents
            )
        result = await self._judge.score_example(
            trace.question, trace.answer, None, context=context,
        )
        result.scorer = self.mode
        result.details["mode"] = self.mode
        return result


async def evaluate_rag(
    traces: list[RAGTrace],
    config: RAGEvaluationConfig,
    *,
    judge_provider: Provider | None = None,
) -> dict[str, Any]:
    """Score retrieval quality and, optionally, answer faithfulness and relevance."""
    if config.judge is not None and judge_provider is None:
        raise ValueError("A judge_provider is required when RAG judge settings are configured")
    retrieval_scorers = (RetrievalRecallAtK(config.retrieval_k), MeanReciprocalRank())
    faithfulness = (
        RAGJudgeScorer(config.judge, judge_provider, "faithfulness")
        if config.judge is not None and judge_provider is not None else None
    )
    relevance = (
        RAGJudgeScorer(config.judge, judge_provider, "answer_relevance")
        if config.judge is not None and judge_provider is not None else None
    )

    async def score_trace(trace: RAGTrace) -> dict[str, Any]:
        scores = [scorer.score(trace) for scorer in retrieval_scorers]
        judge_results = await asyncio.gather(
            faithfulness.score(trace) if faithfulness is not None else _none(),
            relevance.score(trace) if relevance is not None else _none(),
        )
        scores.extend(score for score in judge_results if score is not None)
        return {"id": trace.id, "question": trace.question, "answer": trace.answer,
                "scores": [score.model_dump(mode="json") for score in scores]}

    results = await asyncio.gather(*(score_trace(trace) for trace in traces))
    score_values: dict[str, list[float]] = {}
    total_cost = 0.0
    total_latency_ms = 0.0
    for result in results:
        for score in result["scores"]:
            if score["details"].get("scored", True):
                score_values.setdefault(score["scorer"], []).append(score["score"])
            total_cost += score["cost"]
            total_latency_ms += score["latency_ms"]
    averages = {
        name: sum(values) / len(values) if values else None
        for name, values in score_values.items()
    }
    return {
        "examples": results,
        "summary": {
            "example_count": len(traces),
            "averages": averages,
            "scored_counts": {name: len(values) for name, values in score_values.items()},
            "total_judge_cost": total_cost,
            "total_judge_latency_ms": total_latency_ms,
        },
    }


async def _none() -> None:
    return None
