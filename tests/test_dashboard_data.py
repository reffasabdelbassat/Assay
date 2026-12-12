from assay.models import AssayConfig, DatasetExample, JudgeSettings, ProviderResponse, ScoreResult
from assay.storage import Storage


def _insert_answer(storage: Storage, run_id: int, example: DatasetExample, *, passed: bool) -> None:
    example_id = storage.add_example(run_id, example)
    response_id = storage.add_response(
        example_db_id=example_id, provider="fake", model="test-model", prompt=example.input,
        system_prompt="", response=ProviderResponse(output="Paris" if passed else "Lyon"),
        cost=0.001, latency_ms=12.5, attempts=1, cache_hit=False, error=None,
    )
    storage.add_scores(response_id, [
        ScoreResult(scorer="exact_match", passed=passed, score=float(passed)),
        ScoreResult(
            scorer="llm_judge", passed=passed, score=0.9 if passed else 0.2,
            details={"reason": "matches rubric" if passed else "wrong city"},
            provider="openai", model="judge",
        ),
    ])


def test_dashboard_history_and_run_details_are_ready_for_display(tmp_path) -> None:
    storage = Storage(tmp_path / "dashboard.sqlite3")
    config = AssayConfig(
        provider="fake",
        model="test-model",
        judge=JudgeSettings(provider="openai", model="judge", rubric="Is it correct?"),
    )
    example = DatasetExample(id="capital-france", input="Capital of France?", expected="Paris")
    first_run = storage.start_run(config, "2026-01-01T10:00:00+00:00")
    second_run = storage.start_run(config, "2026-01-02T10:00:00+00:00")
    _insert_answer(storage, first_run, example, passed=False)
    _insert_answer(storage, second_run, example, passed=True)

    history = storage.list_run_history()
    details = storage.run_details(second_run)

    assert [row["id"] for row in history] == [first_run, second_run]
    assert history[0]["dataset_id"] == history[1]["dataset_id"]
    assert history[1]["provider"] == "fake"
    assert history[1]["model"] == "test-model"
    assert history[1]["accuracy"] == 1
    assert history[1]["example_count"] == 1
    assert details[0]["example_key"] == "capital-france"
    assert details[0]["passed"] is True
    assert details[0]["judge_score"] == 0.9
    assert details[0]["judge_reason"] == "matches rubric"
    storage.close()


def test_dashboard_details_reject_unknown_run(tmp_path) -> None:
    storage = Storage(tmp_path / "empty.sqlite3")
    try:
        storage.run_details(999)
    except ValueError as exc:
        assert "Run 999 does not exist" in str(exc)
    else:
        raise AssertionError("Expected unknown run to fail")
    storage.close()
