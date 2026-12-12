"""Deterministic evaluation metrics for recorded agent tool-use traces."""

from __future__ import annotations

import asyncio
import inspect
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from assay.models import ScoreResult, ScorerSettings
from assay.scorers.builtins import build_scorers


class AgentTrace(BaseModel):
    """One completed agent task and the expected and observed tool sequences."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    answer: str
    expected: str | None = None
    expected_tool_path: list[str] = Field(default_factory=list)
    observed_tool_path: list[str] = Field(default_factory=list)


class AgentEvaluationConfig(BaseModel):
    """Settings for checking an agent's final answer."""

    model_config = ConfigDict(extra="forbid")

    final_scorers: ScorerSettings = Field(default_factory=ScorerSettings)


def load_agent_dataset(path: str | Path) -> list[AgentTrace]:
    """Load agent traces from JSONL with file and line context for errors."""
    dataset_path = Path(path)
    traces: list[AgentTrace] = []
    seen_ids: set[str] = set()
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                trace = AgentTrace.model_validate(json.loads(line))
            except (json.JSONDecodeError, ValidationError) as exc:
                raise ValueError(f"Invalid agent trace at {dataset_path}:{line_number}: {exc}") from exc
            if trace.id in seen_ids:
                raise ValueError(f"Duplicate agent trace id {trace.id!r} at line {line_number}")
            seen_ids.add(trace.id)
            traces.append(trace)
    return traces


def load_agent_config(path: str | Path) -> AgentEvaluationConfig:
    """Load and validate agent evaluation settings from YAML."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw: Any = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Agent config file must contain a YAML mapping: {config_path}")
    return AgentEvaluationConfig.model_validate(raw)


def _edit_distance(left: list[str], right: list[str]) -> int:
    """Levenshtein edit distance for two tool-name sequences."""
    row = list(range(len(right) + 1))
    for left_index, left_item in enumerate(left, 1):
        next_row = [left_index]
        for right_index, right_item in enumerate(right, 1):
            next_row.append(min(
                next_row[-1] + 1,
                row[right_index] + 1,
                row[right_index - 1] + (left_item != right_item),
            ))
        row = next_row
    return row[-1]


async def score_agent_trace(trace: AgentTrace, config: AgentEvaluationConfig | None = None) -> list[ScoreResult]:
    """Measure tool path, tool selection, wasted calls, and final answer quality."""
    settings = config or AgentEvaluationConfig()
    expected = trace.expected_tool_path
    observed = trace.observed_tool_path

    distance = _edit_distance(expected, observed)
    path_scale = max(len(expected), len(observed), 1)
    path_similarity = 1.0 - distance / path_scale
    results = [
        ScoreResult(
            scorer="tool_path_exact",
            passed=expected == observed,
            score=float(expected == observed),
            details={"expected": expected, "observed": observed},
        ),
        ScoreResult(
            scorer="tool_path_similarity",
            passed=path_similarity == 1.0,
            score=path_similarity,
            details={"edit_distance": distance, "normalizer": path_scale},
        ),
    ]

    expected_counts = Counter(expected)
    observed_counts = Counter(observed)
    matched = sum(min(count, observed_counts[name]) for name, count in expected_counts.items())
    precision = matched / len(observed) if observed else float(not expected)
    recall = matched / len(expected) if expected else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    wasted_calls = sum(max(count - expected_counts[name], 0) for name, count in observed_counts.items())
    results.extend([
        ScoreResult(scorer="tool_precision", passed=precision == 1.0, score=precision,
                    details={"matched_calls": matched, "observed_calls": len(observed)}),
        ScoreResult(scorer="tool_recall", passed=recall == 1.0, score=recall,
                    details={"matched_calls": matched, "expected_calls": len(expected)}),
        ScoreResult(scorer="tool_f1", passed=f1 == 1.0, score=f1,
                    details={"precision": precision, "recall": recall}),
        ScoreResult(scorer="wasted_tool_calls", passed=wasted_calls == 0, score=float(wasted_calls == 0),
                    details={"count": wasted_calls, "observed": observed}),
    ])

    for scorer in build_scorers(settings.final_scorers):
        result = scorer.score(trace.answer, trace.expected)
        if inspect.isawaitable(result):
            result = await result
        result.details["stage"] = "final_answer"
        results.append(result)
    return results


async def evaluate_agent(
    traces: list[AgentTrace], config: AgentEvaluationConfig | None = None,
) -> dict[str, Any]:
    """Evaluate traces and return per-example results with aggregate averages."""
    examples: list[dict[str, Any]] = []
    values: dict[str, list[float]] = {}
    scored_examples = await asyncio.gather(*(score_agent_trace(trace, config) for trace in traces))
    for trace, scores in zip(traces, scored_examples):
        for score in scores:
            values.setdefault(score.scorer, []).append(score.score)
        examples.append({
            "id": trace.id,
            "question": trace.question,
            "answer": trace.answer,
            "scores": [score.model_dump(mode="json") for score in scores],
        })
    return {
        "examples": examples,
        "summary": {
            "example_count": len(traces),
            "averages": {name: sum(scores) / len(scores) for name, scores in values.items()},
        },
    }
