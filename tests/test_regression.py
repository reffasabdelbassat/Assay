from assay.models import AssayConfig, DatasetExample, ProviderResponse, ScoreResult
from assay.regression import compare_runs, format_regression_report
from assay.storage import Storage


def _store_run(storage: Storage, examples: list[tuple[str, bool]]) -> int:
    run_id = storage.start_run(AssayConfig(), "now")
    for example_key, passed in examples:
        example_id = storage.add_example(
            run_id,
            DatasetExample(id=example_key, input=f"Question {example_key}", expected="right"),
        )
        output = "right" if passed else "wrong"
        response_id = storage.add_response(
            example_db_id=example_id,
            provider="fake",
            model="test-model",
            prompt="question",
            system_prompt="",
            response=ProviderResponse(output=output),
            cost=0,
            latency_ms=1,
            attempts=1,
            cache_hit=False,
            error=None,
        )
        storage.add_scores(response_id, [ScoreResult(
            scorer="exact_match", passed=passed, score=float(passed),
        )])
    return run_id


def test_regression_matches_stable_example_keys_and_classifies_changes(tmp_path) -> None:
    storage = Storage(tmp_path / "regression.sqlite3")
    baseline = _store_run(storage, [("improved", False), ("regressed", True), ("same", True)])
    current = _store_run(storage, [("improved", True), ("regressed", False), ("same", True), ("added", True)])

    result = compare_runs(storage, baseline, current)
    changes = {row["example_key"]: row["change"] for row in result["examples"]}

    assert changes == {
        "added": "added",
        "improved": "improved",
        "regressed": "regressed",
        "same": "unchanged",
    }
    assert result["baseline_accuracy"] == 2 / 3
    assert result["current_accuracy"] == 2 / 3
    assert result["accuracy_delta"] == 0
    assert result["counts"]["improved"] == 1
    assert result["counts"]["regressed"] == 1
    assert "improved" in format_regression_report(result)
    storage.close()
