import pytest

from assay.models import AssayConfig, DatasetExample, ProviderResponse
from assay.repeats import run_repeated_evaluation
from assay.storage import Storage


@pytest.mark.asyncio
async def test_repeated_evaluation_bypasses_cache_and_measures_fake_variation(tmp_path) -> None:
    database = tmp_path / "repeated.sqlite3"
    config = AssayConfig(model="fake-model", database=str(database))

    class AlternatingProvider:
        name = "fake"

        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, **kwargs) -> ProviderResponse:
            self.calls += 1
            output = "answer" if self.calls % 2 else "other"
            return ProviderResponse(output=output)

    provider = AlternatingProvider()
    result = await run_repeated_evaluation(
        [DatasetExample(id="one", input="Question", expected="answer")],
        config,
        provider,
        repeats=4,
    )

    assert provider.calls == 4
    assert len({run["run_id"] for run in result["runs"]}) == 4
    assert [run["accuracy"] for run in result["runs"]] == [1, 0, 1, 0]
    assert result["average_accuracy"] == 0.5
    assert result["accuracy_stddev"] == 0.5
    storage = Storage(database)
    cache_count = storage.connection.execute("SELECT COUNT(*) FROM response_cache").fetchone()[0]
    storage.close()
    assert cache_count == 0


@pytest.mark.asyncio
async def test_repeated_evaluation_requires_two_to_ten_runs(tmp_path) -> None:
    with pytest.raises(ValueError, match="Repeats must be between 2 and 10"):
        await run_repeated_evaluation(
            [], AssayConfig(database=str(tmp_path / "invalid.sqlite3")),
            object(), repeats=1,
        )
