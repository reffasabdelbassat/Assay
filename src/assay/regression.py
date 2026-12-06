"""Compare evaluation runs by their stable dataset example keys."""

from __future__ import annotations

from typing import Any, Literal

from assay.storage import Storage

Change = Literal["improved", "regressed", "unchanged", "unscored", "added", "removed"]


def compare_runs(storage: Storage, baseline_run_id: int, current_run_id: int) -> dict[str, Any]:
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
    counts = {name: 0 for name in ("improved", "regressed", "unchanged", "unscored", "added", "removed")}
    for item in changes:
        counts[item["change"]] += 1
    return {
        "baseline_run_id": baseline_run_id,
        "current_run_id": current_run_id,
        "baseline_accuracy": baseline_accuracy,
        "current_accuracy": current_accuracy,
        "accuracy_delta": current_accuracy - baseline_accuracy if sample_count else None,
        "comparable_examples": sample_count,
        "counts": counts,
        "examples": changes,
    }


def format_regression_report(result: dict[str, Any]) -> str:
    """Render aggregate run change and per-example results for the CLI."""
    baseline_accuracy = result["baseline_accuracy"]
    current_accuracy = result["current_accuracy"]
    delta = result["accuracy_delta"]
    lines = [
        f"Baseline run {result['baseline_run_id']}  accuracy: "
        f"{baseline_accuracy:.1%}" if baseline_accuracy is not None else
        f"Baseline run {result['baseline_run_id']}  accuracy: n/a",
        f"Current run  {result['current_run_id']}  accuracy: "
        f"{current_accuracy:.1%}" if current_accuracy is not None else
        f"Current run  {result['current_run_id']}  accuracy: n/a",
        f"Accuracy change: {delta:+.1%}" if delta is not None else "Accuracy change: n/a",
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
