from typer.testing import CliRunner

from assay.cli import app
from assay.models import AssayConfig, DatasetExample, ProviderResponse, ScoreResult
from assay.regression import compare_runs, format_regression_report, paired_bootstrap_interval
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
    assert "95% paired bootstrap CI" in format_regression_report(result)
    storage.close()


def test_named_baseline_can_be_set_listed_and_used_for_regression(tmp_path) -> None:
    database = tmp_path / "baseline.sqlite3"
    storage = Storage(database)
    baseline_run = _store_run(storage, [("question", True)])
    current_run = _store_run(storage, [("question", False)])
    storage.close()

    runner = CliRunner()
    set_result = runner.invoke(app, [
        "baseline", "set", "release", "--run-id", str(baseline_run), "--database", str(database),
    ])
    assert set_result.exit_code == 0, set_result.output
    list_result = runner.invoke(app, ["baseline", "list", "--database", str(database)])
    assert list_result.exit_code == 0, list_result.output
    assert "release" in list_result.output
    assert str(baseline_run) in list_result.output

    regression_result = runner.invoke(app, [
        "regress", "--baseline-name", "release", "--run-id", str(current_run),
        "--database", str(database),
    ])
    assert regression_result.exit_code == 1, regression_result.output
    assert "regressed" in regression_result.output
    assert "FAIL: accuracy drop 100.0% exceeds the 2.0% limit." in regression_result.output


def test_paired_bootstrap_interval_is_seed_reproducible_and_covers_no_change() -> None:
    differences = [1.0, 0.0, -1.0, 0.0]
    interval = paired_bootstrap_interval(differences, samples=1000, seed=47)

    assert interval == paired_bootstrap_interval(differences, samples=1000, seed=47)
    assert interval is not None
    assert interval[0] <= 0 <= interval[1]
