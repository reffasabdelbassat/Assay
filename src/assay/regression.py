"""Compare evaluation runs by their stable dataset example keys."""

from __future__ import annotations

import random
from typing import Any, Literal

from assay.storage import Storage

Change = Literal["improved", "regressed", "unchanged", "unscored", "added", "removed"]


def paired_bootstrap_interval(
    differences: list[float], *, samples: int = 2000, seed: int = 0,
) -> tuple[float, float] | None:
    """Return a reproducible percentile 95% CI for paired score differences."""
    if not differences:
        return None
    if samples < 1:
        raise ValueError("Bootstrap samples must be at least one")
    rng = random.Random(seed)
    size = len(differences)
    means = sorted(
        sum(differences[rng.randrange(size)] for _ in range(size)) / size
        for _ in range(samples)
    )
    lower_index = int(0.025 * (samples - 1))
    upper_index = int(0.975 * (samples - 1))
    return means[lower_index], means[upper_index]


def compare_runs(
    storage: Storage,
    baseline_run_id: int,
    current_run_id: int,
    *,
    bootstrap_samples: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare per-example correctness across two runs using ``example_key``."""
    baseline = {
        row["example_key"]: row for row in storage.run_examples_with_scores(baseline_run_id)
    }
    current = {
        row["example_key"]: row for row in storage.run_examples_with_scores(current_run_id)
    }
    changes: list[dict[str, Any]] = []
    comparable: list[tuple[bool, bool]] = []

    for example_key in sorted(baseline.keys() | current.keys()):
        before = baseline.get(example_key)
        after = current.get(example_key)
        if before is None:
            change: Change = "added"
        elif after is None:
            change = "removed"
        elif before["passed"] is None or after["passed"] is None:
            change = "unscored"
        elif before["passed"] == after["passed"]:
            change = "unchanged"
        elif after["passed"]:
            change = "improved"
        else:
            change = "regressed"

        if before is not None and after is not None and before["passed"] is not None and after["passed"] is not None:
            comparable.append((before["passed"], after["passed"]))
        changes.append({
            "example_key": example_key,
            "input": (after or before)["input"],
            "baseline_passed": before["passed"] if before is not None else None,
            "current_passed": after["passed"] if after is not None else None,
            "baseline_output": before["output"] if before is not None else None,
            "current_output": after["output"] if after is not None else None,
            "change": change,
        })

    sample_count = len(comparable)
    baseline_accuracy = (
        sum(passed_before for passed_before, _ in comparable) / sample_count if sample_count else None
    )
    current_accuracy = (
        sum(passed_after for _, passed_after in comparable) / sample_count if sample_count else None
    )
    interval = paired_bootstrap_interval(
        [float(after) - float(before) for before, after in comparable],
        samples=bootstrap_samples,
        seed=seed,
    )
    counts = {name: 0 for name in ("improved", "regressed", "unchanged", "unscored", "added", "removed")}
    for item in changes:
        counts[item["change"]] += 1
    return {
        "baseline_run_id": baseline_run_id,
        "current_run_id": current_run_id,
        "baseline_accuracy": baseline_accuracy,
        "current_accuracy": current_accuracy,
        "accuracy_delta": current_accuracy - baseline_accuracy if sample_count else None,
        "accuracy_delta_ci_95": interval,
        "bootstrap_samples": bootstrap_samples,
        "seed": seed,
        "comparable_examples": sample_count,
        "counts": counts,
        "examples": changes,
    }


def format_regression_report(result: dict[str, Any]) -> str:
    """Render aggregate run change and per-example results for the CLI."""
    baseline_accuracy = result["baseline_accuracy"]
    current_accuracy = result["current_accuracy"]
    delta = result["accuracy_delta"]
    interval = result["accuracy_delta_ci_95"]
    if interval is None:
        confidence_line = "95% paired bootstrap CI: n/a"
        interpretation = "Statistical signal: insufficient scored examples"
    else:
        confidence_line = f"95% paired bootstrap CI for accuracy change: [{interval[0]:+.1%}, {interval[1]:+.1%}]"
        if interval[0] > 0:
            interpretation = "Statistical signal: improvement"
        elif interval[1] < 0:
            interpretation = "Statistical signal: regression"
        else:
            interpretation = "Statistical signal: inconclusive (interval includes no change)"
    lines = [
        f"Baseline run {result['baseline_run_id']}  accuracy: "
        f"{baseline_accuracy:.1%}" if baseline_accuracy is not None else
        f"Baseline run {result['baseline_run_id']}  accuracy: n/a",
        f"Current run  {result['current_run_id']}  accuracy: "
        f"{current_accuracy:.1%}" if current_accuracy is not None else
        f"Current run  {result['current_run_id']}  accuracy: n/a",
        f"Accuracy change: {delta:+.1%}" if delta is not None else "Accuracy change: n/a",
        confidence_line,
        interpretation,
        f"Comparable examples: {result['comparable_examples']}",
        "",
        "Example key                 Change      Baseline  Current",
        "--------------------------- ----------- --------- ---------",
    ]
    for item in result["examples"]:
        before = "n/a" if item["baseline_passed"] is None else ("pass" if item["baseline_passed"] else "fail")
        after = "n/a" if item["current_passed"] is None else ("pass" if item["current_passed"] else "fail")
        lines.append(
            f"{item['example_key']:<27} {item['change']:<11} {before:<9} {after:<9}"
        )
    return "\n".join(lines)
