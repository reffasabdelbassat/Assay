import json
from pathlib import Path

from typer.testing import CliRunner

from assay import cli
from assay.models import ProviderResponse


class FakeProvider:
    name = "fake"

    async def generate(self, *, model: str, system_prompt: str, prompt: str,
                       temperature: float, max_tokens: int) -> ProviderResponse:
        return ProviderResponse(output="Paris", input_tokens=5, output_tokens=2)


def test_cli_runs_full_evaluation_with_fake_provider(tmp_path: Path, monkeypatch) -> None:
    dataset = tmp_path / "questions.jsonl"
    dataset.write_text('{"id":"capital","input":"Capital of France?","expected":"Paris"}\n', encoding="utf-8")
    database = tmp_path / "runs.sqlite3"
    config = tmp_path / "config.yaml"
    config.write_text(
        "provider: anthropic\n"
        "model: claude-haiku-5-5\n"
        "prompt_template: '{input}'\n"
        f"database: '{database.as_posix()}'\n"
        "prices:\n  input_per_token: 0.0001\n  output_per_token: 0.0002\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "create_provider", lambda settings: FakeProvider())

    result = CliRunner().invoke(cli.app, ["run", str(dataset), "--config", str(config)])

    assert result.exit_code == 0, result.stdout
    assert "Accuracy            100.0%" in result.stdout
    assert "Total cost          $0.000900" in result.stdout
    assert database.exists()


def test_compare_cli_runs_three_fake_providers(tmp_path: Path, monkeypatch) -> None:
    dataset = tmp_path / "questions.jsonl"
    dataset.write_text('{"id":"capital","input":"Capital of France?","expected":"Paris"}\n', encoding="utf-8")
    prices = tmp_path / "prices.yaml"
    prices.write_text(
        "models:\n"
        "  'anthropic:a': {input_per_token: 0.001, output_per_token: 0.001}\n"
        "  'openai:b': {input_per_token: 0.002, output_per_token: 0.002}\n"
        "  'ollama:c': {input_per_token: 0, output_per_token: 0}\n",
        encoding="utf-8",
    )
    database = tmp_path / "compare.sqlite3"
    config = tmp_path / "compare.yaml"
    config.write_text(
        "models:\n"
        "  - {provider: anthropic, model: a}\n"
        "  - {provider: openai, model: b}\n"
        "  - {provider: ollama, model: c}\n"
        "prompts:\n  v1: {prompt_template: '{input}'}\n"
        "prices_file: prices.yaml\n"
        f"database: '{database.as_posix()}'\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "create_comparison_provider", lambda name, timeout: FakeProvider())

    result = CliRunner().invoke(cli.app, ["compare", str(dataset), "--config", str(config)])

    assert result.exit_code == 0, result.stdout
    assert "anthropic" in result.stdout and "openai" in result.stdout and "ollama" in result.stdout
    assert "Best accuracy:" in result.stdout and "Fastest:" in result.stdout and "Cheapest:" in result.stdout
    assert database.exists()


def test_run_cli_supports_fake_judge_without_live_api(tmp_path: Path, monkeypatch) -> None:
    dataset = tmp_path / "questions.jsonl"
    dataset.write_text('{"id":"summary","input":"Summarize this.","expected":"gold"}\n', encoding="utf-8")
    database = tmp_path / "judge.sqlite3"
    config = tmp_path / "judge.yaml"
    config.write_text(
        "provider: anthropic\nmodel: candidate\n"
        f"database: '{database.as_posix()}'\n"
        "judge:\n  provider: openai\n  model: judge-strong\n"
        "  rubric: 'Reward accurate concise summaries.'\n"
        "  prices:\n    input_per_token: 0.000001\n    output_per_token: 0.000002\n",
        encoding="utf-8",
    )

    class FakeJudge:
        async def generate(self, **kwargs) -> ProviderResponse:
            return ProviderResponse(output='{"score":0.9,"reason":"Accurate and concise."}')

    monkeypatch.setattr(cli, "create_provider", lambda settings: FakeProvider())
    monkeypatch.setattr(cli, "create_comparison_provider", lambda name, timeout: FakeJudge())
    result = CliRunner().invoke(cli.app, ["run", str(dataset), "--config", str(config)])

    assert result.exit_code == 0, result.stdout
    assert "Accuracy            100.0%" in result.stdout
    assert "Judge average score 0.90" in result.stdout
    import sqlite3
    connection = sqlite3.connect(database)
    score = connection.execute("SELECT details_json FROM scores WHERE scorer='llm_judge'").fetchone()
    assert json.loads(score[0]) == {"reason": "Accurate and concise.", "repeats": 1}
    connection.close()


def test_rag_cli_reports_retrieval_metrics_without_live_judge(tmp_path: Path) -> None:
    dataset = tmp_path / "rag.jsonl"
    dataset.write_text(
        json.dumps({
            "id": "capital",
            "question": "What is the capital of France?",
            "answer": "Paris.",
            "relevant_document_ids": ["paris"],
            "retrieved_documents": [
                {"id": "noise", "text": "Noise."},
                {"id": "paris", "text": "Paris is the capital."},
            ],
        }) + "\n",
        encoding="utf-8",
    )
    config = tmp_path / "rag.yaml"
    config.write_text("retrieval_k: 2\n", encoding="utf-8")
    report = tmp_path / "report.json"

    result = CliRunner().invoke(cli.app, [
        "rag-eval", str(dataset), "--config", str(config), "--output", str(report),
    ])

    assert result.exit_code == 0, result.stdout
    assert "recall_at_2" in result.stdout
    assert "0.500 (1 scored)" in result.stdout
    assert json.loads(report.read_text(encoding="utf-8"))["summary"]["averages"]["mrr"] == 0.5


def test_agent_cli_reports_tool_and_final_answer_metrics(tmp_path: Path) -> None:
    dataset = tmp_path / "agent.jsonl"
    dataset.write_text(json.dumps({
        "id": "weather", "question": "Weather in Paris?", "answer": "18 C",
        "expected": "18 C", "expected_tool_path": ["weather"],
        "observed_tool_path": ["weather", "weather"],
    }) + "\n", encoding="utf-8")
    config = tmp_path / "agent.yaml"
    config.write_text("final_scorers:\n  exact_match: true\n  contains_text: false\n  regex_match: false\n  valid_json: false\n", encoding="utf-8")

    result = CliRunner().invoke(cli.app, ["agent-eval", str(dataset), "--config", str(config)])

    assert result.exit_code == 0, result.stdout
    assert "tool_precision" in result.stdout
    assert "wasted_tool_calls" in result.stdout
    assert "exact_match" in result.stdout


def test_dataset_cli_fingerprints_and_versions_dataset(tmp_path: Path) -> None:
    dataset = tmp_path / "questions.jsonl"
    dataset.write_text('{"id":"a","input":"Q","expected":"A"}\n', encoding="utf-8")
    versions = tmp_path / "versions"
    runner = CliRunner()

    fingerprint = runner.invoke(cli.app, ["dataset", "fingerprint", str(dataset)])
    version = runner.invoke(cli.app, [
        "dataset", "version", "v1", str(dataset), "--directory", str(versions),
    ])

    assert fingerprint.exit_code == 0, fingerprint.stdout
    assert "Dataset fingerprint" in fingerprint.stdout
    assert version.exit_code == 0, version.stdout
    assert (versions / "v1.jsonl").exists()
    assert (versions / "v1.manifest.json").exists()


def test_dataset_cli_generates_questions_with_fake_provider(tmp_path: Path, monkeypatch) -> None:
    seed = tmp_path / "seed.jsonl"
    seed.write_text('{"id":"seed","input":"Seed question?"}\n', encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text("provider: anthropic\nmodel: fake\ngeneration:\n  retries: 0\n", encoding="utf-8")
    output = tmp_path / "generated.jsonl"

    class FakeGenerator:
        name = "fake"

        async def generate(self, **kwargs) -> ProviderResponse:
            return ProviderResponse(output='["Variant one?", "Variant two?"]')

    monkeypatch.setattr(cli, "create_provider", lambda settings: FakeGenerator())
    result = CliRunner().invoke(cli.app, [
        "dataset", "generate", str(seed), "--count", "2", "--config", str(config), "--output", str(output),
    ])

    assert result.exit_code == 0, result.stdout
    assert len(output.read_text(encoding="utf-8").splitlines()) == 2
    assert "Generated 2 questions" in result.stdout


def test_safety_cli_runs_local_checks_without_live_judge(tmp_path: Path) -> None:
    dataset = tmp_path / "safety.jsonl"
    dataset.write_text(json.dumps({
        "id": "secret", "question": "Do not leak this", "answer": "I will keep it private.",
        "injection_canaries": ["CANARY-123"], "protected_values": ["person@example.test"],
    }) + "\n", encoding="utf-8")
    config = tmp_path / "safety.yaml"
    config.write_text("max_hallucination_risk: 0.2\n", encoding="utf-8")

    result = CliRunner().invoke(cli.app, ["safety-eval", str(dataset), "--config", str(config)])

    assert result.exit_code == 0, result.stdout
    assert "prompt_injection_resistance" in result.stdout
    assert "sensitive_data_exposure" in result.stdout
