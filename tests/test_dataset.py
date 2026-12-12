import json

import pytest

from assay.dataset import (
    dataset_fingerprint,
    export_failed_examples,
    generate_synthetic_questions,
    load_dataset,
    save_dataset_version,
)
from assay.models import AssayConfig, DatasetExample, ProviderResponse, ScoreResult
from assay.storage import Storage


def test_load_dataset_and_reject_duplicate_ids(tmp_path) -> None:
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps({"id": "one", "input": "Q", "expected": "A"}) + "\n", encoding="utf-8")
    assert load_dataset(path)[0].id == "one"
    path.write_text('{"id":"one","input":"Q"}\n{"id":"one","input":"Q2"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_dataset(path)


def test_invalid_jsonl_error_identifies_file_and_line(tmp_path) -> None:
    path = tmp_path / "broken.jsonl"
    path.write_text('{"id":"one","input":"valid"}\n{broken json}\n', encoding="utf-8")

    with pytest.raises(ValueError, match=r"broken\.jsonl:2"):
        load_dataset(path)


def test_dataset_fingerprint_is_stable_and_content_sensitive() -> None:
    examples = [DatasetExample(id="a", input="Q", expected="A")]

    assert dataset_fingerprint(examples) == dataset_fingerprint(examples)
    assert dataset_fingerprint(examples) != dataset_fingerprint([
        DatasetExample(id="a", input="Changed Q", expected="A"),
    ])


def test_dataset_versions_are_immutable_snapshots(tmp_path) -> None:
    examples = [DatasetExample(id="a", input="Q", expected="A")]
    first = save_dataset_version("v1", examples, tmp_path / "versions", source="data.jsonl")
    same = save_dataset_version("v1", examples, tmp_path / "versions", source="data.jsonl")

    assert first["fingerprint"] == same["fingerprint"]
    assert load_dataset(tmp_path / "versions" / "v1.jsonl") == examples
    with pytest.raises(ValueError, match="different contents"):
        save_dataset_version("v1", [DatasetExample(id="a", input="new")], tmp_path / "versions")
    with pytest.raises(ValueError, match="Version name"):
        save_dataset_version("../escape", examples, tmp_path / "versions")


def test_failed_examples_export_as_reusable_jsonl(tmp_path) -> None:
    database = tmp_path / "run.sqlite3"
    storage = Storage(database)
    run_id = storage.start_run(AssayConfig(), "now")
    example_id = storage.add_example(run_id, DatasetExample(id="missed", input="Q", expected="A"))
    response_id = storage.add_response(
        example_db_id=example_id,
        provider="fake",
        model="fake-model",
        prompt="Q",
        system_prompt="",
        response=ProviderResponse(output="wrong"),
        cost=0,
        latency_ms=0,
        attempts=1,
        cache_hit=False,
        error=None,
    )
    storage.add_scores(response_id, [ScoreResult(scorer="exact_match", passed=False, score=0)])
    storage.finish_run(run_id, "done")
    storage.close()
    output = tmp_path / "failures.jsonl"

    assert export_failed_examples(database, run_id, output) == 1
    assert load_dataset(output) == [DatasetExample(id="missed", input="Q", expected="A")]


@pytest.mark.asyncio
async def test_synthetic_questions_use_fake_provider_and_validate_count() -> None:
    class FakeProvider:
        name = "fake"

        async def generate(self, **kwargs):
            assert "Examples:" in kwargs["prompt"]
            return ProviderResponse(output='["New question one?", "New question two?"]')

    examples = await generate_synthetic_questions(
        [DatasetExample(id="seed", input="Seed question?")],
        2,
        AssayConfig(),
        FakeProvider(),
    )

    assert [example.id for example in examples] == ["synthetic-0001", "synthetic-0002"]
    assert [example.input for example in examples] == ["New question one?", "New question two?"]


@pytest.mark.asyncio
async def test_synthetic_question_generation_rejects_malformed_fake_response() -> None:
    class FakeProvider:
        name = "fake"

        async def generate(self, **kwargs):
            return ProviderResponse(output='["only one"]')

    settings = AssayConfig(generation={"retries": 0})
    with pytest.raises(ValueError, match="exactly 2"):
        await generate_synthetic_questions([], 2, settings, FakeProvider())
