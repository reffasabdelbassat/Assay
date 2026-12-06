"""Repeated evaluations for measuring natural model-score variation."""

from __future__ import annotations

from statistics import fmean, pstdev
from typing import Any

from assay.models import AssayConfig, DatasetExample
from assay.providers.base import Provider
from assay.runner import run_evaluation


async def run_repeated_evaluation(
    examples: list[DatasetExample],
    config: AssayConfig,
    provider: Provider,
    *,
    repeats: int = 3,
    judge_provider: Provider | None = None,
) -> dict[str, Any]:
    """Run fresh, uncached evaluations and summarize accuracy variation."""
    if not 2 <= repeats <= 10:
        raise ValueError("Repeats must be between 2 and 10")
    results = []
    for _ in range(repeats):
        run_id, summary = await run_evaluation(
            examples,
            config,
            provider,
            no_cache=True,
            judge_provider=judge_provider,
            storage=None,
        )
        results.append({"run_id": run_id, **summary})

    accuracies = [result["accuracy"] for result in results if result["accuracy"] is not None]
    return {
        "runs": results,
        "average_accuracy": fmean(accuracies) if accuracies else None,
        "accuracy_stddev": pstdev(accuracies) if accuracies else None,
        "scored_repeats": len(accuracies),
    }
