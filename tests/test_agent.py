import pytest

from assay.agent import AgentEvaluationConfig, AgentTrace, evaluate_agent, score_agent_trace
from assay.models import ScoreResult
from assay.plugins import _SCORER_FACTORIES
from assay.scorers.base import Scorer


@pytest.mark.asyncio
async def test_agent_trace_scores_ordered_path_tools_waste_and_final_answer() -> None:
    trace = AgentTrace(
        id="weather",
        question="What is the weather in Paris?",
        answer='{"temperature_c":18}',
        expected='{"temperature_c":18}',
        expected_tool_path=["geocode", "weather"],
        observed_tool_path=["geocode", "weather", "weather"],
    )

    scores = {score.scorer: score for score in await score_agent_trace(trace)}

    assert scores["tool_path_exact"].score == 0
    assert scores["tool_path_similarity"].score == pytest.approx(2 / 3)
    assert scores["tool_precision"].score == 2 / 3
    assert scores["tool_recall"].score == 1
    assert scores["tool_f1"].score == 0.8
    assert scores["wasted_tool_calls"].details["count"] == 1
    assert scores["exact_match"].passed
    assert scores["valid_json"].passed


@pytest.mark.asyncio
async def test_agent_tool_metrics_handle_no_expected_tools_and_no_calls() -> None:
    trace = AgentTrace(id="direct", question="2+2?", answer="4", expected_tool_path=[])

    scores = {score.scorer: score for score in await score_agent_trace(trace)}

    assert scores["tool_precision"].score == 1
    assert scores["tool_recall"].score == 1
    assert scores["tool_f1"].score == 1
    assert scores["wasted_tool_calls"].details["count"] == 0


@pytest.mark.asyncio
async def test_agent_final_scorers_can_be_selected() -> None:
    trace = AgentTrace(id="x", question="Q?", answer="answer", expected="answer")
    config = AgentEvaluationConfig(final_scorers={
        "exact_match": True, "contains_text": False, "regex_match": False, "valid_json": False,
    })

    report = await evaluate_agent([trace], config)

    names = {score["scorer"] for score in report["examples"][0]["scores"]}
    assert names == {"tool_path_exact", "tool_path_similarity", "tool_precision", "tool_recall",
                     "tool_f1", "wasted_tool_calls", "exact_match"}
    assert report["summary"]["averages"]["exact_match"] == 1


@pytest.mark.asyncio
async def test_agent_evaluation_awaits_async_scorer_plugins(monkeypatch) -> None:
    class AsyncScorer(Scorer):
        name = "async_check"

        async def score(self, output: str, expected: str | None) -> ScoreResult:
            return ScoreResult(scorer=self.name, passed=output == expected, score=float(output == expected))

    monkeypatch.setitem(_SCORER_FACTORIES, "async_check", lambda options: AsyncScorer())
    config = AgentEvaluationConfig(final_scorers={
        "exact_match": False, "contains_text": False, "regex_match": False, "valid_json": False,
        "plugins": {"async_check": {}},
    })

    report = await evaluate_agent([AgentTrace(id="a", question="Q?", answer="A", expected="A")], config)

    assert report["summary"]["averages"]["async_check"] == 1
