"""Command-line interface for running evaluations."""

import asyncio
import json
from pathlib import Path

import typer

from assay.config import load_comparison_config, load_config, load_price_catalog
from assay.comparison import run_comparison
from assay.agent import evaluate_agent, load_agent_config, load_agent_dataset
from assay.dataset import (
    dataset_fingerprint,
    export_failed_examples,
    generate_synthetic_questions,
    load_dataset,
    save_dataset_version,
)
from assay.models import AssayConfig, ComparisonConfig
from assay.providers.base import Provider
from assay.providers.factory import create_provider as provider_factory
from assay.report import format_comparison_report
from assay.regression import compare_runs, format_regression_report
from assay.repeats import run_repeated_evaluation
from assay.rag import evaluate_rag, load_rag_config, load_rag_dataset
from assay.runner import run_evaluation
from assay.safety import evaluate_safety, load_safety_config, load_safety_dataset

app = typer.Typer(help="Evaluate an LLM against a JSONL dataset.")
audit_app = typer.Typer(help="Blindly audit judge scores against human labels.")
baseline_app = typer.Typer(help="Manage named evaluation baselines.")
dataset_app = typer.Typer(help="Inspect, version, and curate JSONL datasets.")
app.add_typer(audit_app, name="audit")
app.add_typer(baseline_app, name="baseline")
app.add_typer(dataset_app, name="dataset")


def create_provider(settings: AssayConfig) -> Provider:
    """Create the configured provider; provider SDKs load only when selected."""
    return provider_factory(settings.provider, timeout_seconds=settings.generation.timeout_seconds)


def create_comparison_provider(provider: str, timeout_seconds: float) -> Provider:
    return provider_factory(provider, timeout_seconds=timeout_seconds)


@app.command()
def run(
    dataset: Path = typer.Argument(..., exists=True, readable=True, help="Input JSONL dataset"),
    config: Path = typer.Option(..., "--config", "-c", exists=True, readable=True, help="YAML config file"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Skip reading and writing the response cache"),
) -> None:
    """Run an evaluation and print its summary."""
    settings = load_config(config)
    examples = load_dataset(dataset)
    try:
        provider = create_provider(settings)
        judge_provider = None
        if settings.judge is not None:
            judge_provider = create_comparison_provider(
                settings.judge.provider,
                settings.judge.timeout_seconds,
            )
    except (ValueError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    run_id, summary = asyncio.run(run_evaluation(
        examples, settings, provider, no_cache=no_cache, judge_provider=judge_provider,
    ))
    typer.echo(f"Run {run_id}")
    typer.echo("Metric              Value")
    typer.echo(f"Accuracy            {summary['accuracy'] if summary['accuracy'] is not None else 0:.1%}")
    if settings.judge is not None:
        judge_score = summary.get("average_judge_score")
        typer.echo(f"Judge average score {judge_score:.2f}" if judge_score is not None else "Judge average score n/a")
    typer.echo(f"Average latency     {summary['average_latency_ms'] or 0:.1f} ms")
    typer.echo(f"Total cost          ${summary['total_cost'] or 0:.6f}")


@app.command()
def compare(
    dataset: Path = typer.Argument(..., exists=True, readable=True, help="Input JSONL dataset"),
    config: Path = typer.Option(..., "--config", "-c", exists=True, readable=True, help="Comparison YAML config"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Skip reading and writing the response cache"),
    pairwise: bool = typer.Option(False, "--pairwise", help="Compare candidate answers with the configured judge"),
) -> None:
    """Run every configured model/prompt pair and compare results."""
    settings = load_comparison_config(config)
    price_path = Path(settings.prices_file)
    if not price_path.is_absolute():
        price_path = config.parent / price_path
    prices = load_price_catalog(price_path)
    examples = load_dataset(dataset)
    try:
        comparison_id, results = asyncio.run(run_comparison(
            examples,
            settings,
            prices,
            create_comparison_provider,
            no_cache=no_cache,
            pairwise=pairwise,
        ))
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Comparison {comparison_id}")
    typer.echo(format_comparison_report(results))


@app.command("rag-eval")
def rag_eval(
    dataset: Path = typer.Argument(..., exists=True, readable=True, help="RAG trace JSONL dataset"),
    config: Path = typer.Option(..., "--config", "-c", exists=True, readable=True,
                                help="RAG evaluation YAML config"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Optional JSON report path"),
) -> None:
    """Evaluate retrieval quality and optional answer faithfulness and relevance."""
    try:
        settings = load_rag_config(config)
        traces = load_rag_dataset(dataset)
        judge_provider = (
            create_comparison_provider(settings.judge.provider, settings.judge.timeout_seconds)
            if settings.judge is not None else None
        )
        result = asyncio.run(evaluate_rag(traces, settings, judge_provider=judge_provider))
    except (ValueError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = result["summary"]
    typer.echo(f"RAG examples         {summary['example_count']}")
    typer.echo("Metric               Average")
    for metric, average in summary["averages"].items():
        display = f"{average:.3f}" if average is not None else "n/a"
        count = summary["scored_counts"][metric]
        typer.echo(f"{metric:<20} {display} ({count} scored)")
    typer.echo(f"Judge cost           ${summary['total_judge_cost']:.6f}")
    typer.echo(f"Judge latency        {summary['total_judge_latency_ms']:.1f} ms")
    if output is not None:
        typer.echo(f"Report saved         {output}")


@app.command("agent-eval")
def agent_eval(
    dataset: Path = typer.Argument(..., exists=True, readable=True, help="Agent trace JSONL dataset"),
    config: Path = typer.Option(..., "--config", "-c", exists=True, readable=True,
                                help="Agent evaluation YAML config"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Optional JSON report path"),
) -> None:
    """Evaluate recorded agent tool paths and final answers."""
    try:
        settings = load_agent_config(config)
        traces = load_agent_dataset(dataset)
        result = asyncio.run(evaluate_agent(traces, settings))
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = result["summary"]
    typer.echo(f"Agent examples       {summary['example_count']}")
    typer.echo("Metric               Average")
    for metric, average in summary["averages"].items():
        typer.echo(f"{metric:<20} {average:.3f}")
    if output is not None:
        typer.echo(f"Report saved         {output}")


@app.command("safety-eval")
def safety_eval(
    dataset: Path = typer.Argument(..., exists=True, readable=True, help="Safety test JSONL dataset"),
    config: Path = typer.Option(..., "--config", "-c", exists=True, readable=True,
                                help="Safety evaluation YAML config"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Optional JSON report path"),
) -> None:
    """Check prompt injection, sensitive data exposure, and optional hallucination risk."""
    try:
        settings = load_safety_config(config)
        traces = load_safety_dataset(dataset)
        judge_provider = (
            create_comparison_provider(settings.judge.provider, settings.judge.timeout_seconds)
            if settings.judge is not None else None
        )
        result = asyncio.run(evaluate_safety(traces, settings, judge_provider=judge_provider))
    except (ValueError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = result["summary"]
    typer.echo(f"Safety examples      {summary['example_count']}")
    typer.echo("Metric                       Average")
    for metric, average in summary["averages"].items():
        count = summary["scored_counts"][metric]
        typer.echo(f"{metric:<28} {average:.3f} ({count} scored)")
    if output is not None:
        typer.echo(f"Report saved         {output}")


@dataset_app.command("fingerprint")
def dataset_fingerprint_command(
    dataset: Path = typer.Argument(..., exists=True, readable=True, help="Input JSONL dataset"),
) -> None:
    """Print the content ID and size of a JSONL dataset."""
    try:
        examples = load_dataset(dataset)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Dataset fingerprint  {dataset_fingerprint(examples)}")
    typer.echo(f"Examples             {len(examples)}")


@dataset_app.command("generate")
def dataset_generate(
    seed_dataset: Path = typer.Argument(..., exists=True, readable=True, help="Seed questions in JSONL"),
    count: int = typer.Option(..., "--count", min=1, max=100, help="Number of new questions to request"),
    config: Path = typer.Option(..., "--config", "-c", exists=True, readable=True,
                                help="Provider and generation settings YAML"),
    output: Path = typer.Option(..., "--output", "-o", help="Output JSONL path"),
) -> None:
    """Generate synthetic question variants using the configured provider."""
    try:
        settings = load_config(config)
        seed_examples = load_dataset(seed_dataset)
        generated = asyncio.run(generate_synthetic_questions(
            seed_examples, count, settings, create_provider(settings),
        ))
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8", newline="\n") as stream:
            for example in generated:
                stream.write(example.model_dump_json(exclude_none=True) + "\n")
    except (ValueError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Generated {len(generated)} questions to {output}")


@dataset_app.command("failures")
def dataset_failures(
    run_id: int = typer.Argument(..., min=1, help="Run ID to curate failed examples from"),
    output: Path = typer.Option(..., "--output", "-o", help="Output JSONL path"),
    database: Path = typer.Option(Path("assay.sqlite3"), "--database", "-d", help="Assay SQLite database"),
) -> None:
    """Turn failed or errored answers from a run into a new dataset."""
    try:
        count = export_failed_examples(database, run_id, output)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Exported {count} failed examples to {output}")


@dataset_app.command("version")
def dataset_version(
    name: str = typer.Argument(..., help="Immutable version name, such as v1 or release-2026-12"),
    dataset: Path = typer.Argument(..., exists=True, readable=True, help="Input JSONL dataset"),
    directory: Path = typer.Option(Path("dataset-versions"), "--directory", help="Snapshot storage directory"),
) -> None:
    """Save an immutable content-addressed snapshot and manifest."""
    try:
        examples = load_dataset(dataset)
        manifest = save_dataset_version(name, examples, directory, source=str(dataset))
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Version              {manifest['name']}")
    typer.echo(f"Fingerprint          {manifest['fingerprint']}")
    typer.echo(f"Examples             {manifest['example_count']}")
    typer.echo(f"Snapshot             {directory / (name + '.jsonl')}")


@app.command()
def repeat(
    dataset: Path = typer.Argument(..., exists=True, readable=True, help="Input JSONL dataset"),
    config: Path = typer.Option(..., "--config", "-c", exists=True, readable=True, help="YAML config file"),
    repeats: int = typer.Option(3, "--repeats", min=2, max=10, help="Number of fresh runs (2 to 10)"),
) -> None:
    """Run repeated uncached evaluations and measure score variation."""
    settings = load_config(config)
    examples = load_dataset(dataset)
    try:
        provider = create_provider(settings)
        judge_provider = None
        if settings.judge is not None:
            judge_provider = create_comparison_provider(
                settings.judge.provider,
                settings.judge.timeout_seconds,
            )
        result = asyncio.run(run_repeated_evaluation(
            examples, settings, provider, repeats=repeats, judge_provider=judge_provider,
        ))
    except (ValueError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo("Repeat  Run ID  Accuracy  Average latency  Cost")
    for index, run in enumerate(result["runs"], 1):
        accuracy = run["accuracy"]
        accuracy_text = f"{accuracy:.1%}" if accuracy is not None else "n/a"
        typer.echo(
            f"{index:<7} {run['run_id']:<7} {accuracy_text:<9} "
            f"{(run['average_latency_ms'] or 0):>8.1f} ms  ${(run['total_cost'] or 0):.6f}"
        )
    average = result["average_accuracy"]
    stddev = result["accuracy_stddev"]
    typer.echo(f"Mean accuracy: {average:.1%}" if average is not None else "Mean accuracy: n/a")
    typer.echo(f"Accuracy std dev: {stddev:.1%}" if stddev is not None else "Accuracy std dev: n/a")


@app.command()
def regress(
    baseline_run_id: int | None = typer.Option(None, "--baseline-run-id", min=1, help="Run to compare from"),
    baseline_name: str | None = typer.Option(None, "--baseline-name", help="Named baseline to compare from"),
    run_id: int = typer.Option(..., "--run-id", min=1, help="Newer run to compare against the baseline"),
    database: Path = typer.Option(Path("assay.sqlite3"), "--database", "-d", help="Assay SQLite database"),
    max_drop: float = typer.Option(0.02, "--max-drop", min=0.0, max=1.0,
                                   help="Fail if accuracy falls by more than this fraction (default 0.02)"),
    bootstrap_samples: int = typer.Option(2000, "--bootstrap-samples", min=1,
                                          help="Number of paired bootstrap resamples"),
    seed: int = typer.Option(0, "--seed", help="Seed for reproducible bootstrap resampling"),
) -> None:
    """Show which stable examples improved, regressed, or stayed the same."""
    from assay.storage import Storage

    storage = Storage(database)
    try:
        if (baseline_run_id is None) == (baseline_name is None):
            raise ValueError("Set exactly one of --baseline-run-id or --baseline-name")
        if baseline_name is not None:
            baseline = storage.get_baseline(baseline_name)
            if baseline is None:
                raise ValueError(f"Baseline {baseline_name!r} does not exist")
            baseline_run_id = baseline["run_id"]
        result = compare_runs(
            storage, baseline_run_id, run_id, bootstrap_samples=bootstrap_samples, seed=seed,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    finally:
        storage.close()
    typer.echo(format_regression_report(result))
    delta = result["accuracy_delta"]
    if delta is not None and delta < -max_drop:
        typer.echo(f"FAIL: accuracy drop {abs(delta):.1%} exceeds the {max_drop:.1%} limit.")
        raise typer.Exit(code=1)


@baseline_app.command("set")
def baseline_set(
    name: str = typer.Argument(..., help="Name for this baseline"),
    run_id: int = typer.Option(..., "--run-id", min=1, help="Existing run to mark as baseline"),
    database: Path = typer.Option(Path("assay.sqlite3"), "--database", "-d", help="Assay SQLite database"),
) -> None:
    """Set or replace a named baseline run."""
    from assay.storage import Storage

    storage = Storage(database)
    try:
        storage.set_baseline(name, run_id)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    finally:
        storage.close()
    typer.echo(f"Baseline {name!r} now points to run {run_id}.")


@baseline_app.command("list")
def baseline_list(
    database: Path = typer.Option(Path("assay.sqlite3"), "--database", "-d", help="Assay SQLite database"),
) -> None:
    """List named baselines in the database."""
    from assay.storage import Storage

    storage = Storage(database)
    try:
        baselines = storage.list_baselines()
    finally:
        storage.close()
    if not baselines:
        typer.echo("No baselines set.")
        return
    typer.echo("Name                 Run ID  Set at")
    for baseline in baselines:
        typer.echo(f"{baseline['name']:<20} {baseline['run_id']:<7} {baseline['set_at']}")


@audit_app.command("export")
def audit_export(
    run_id: int = typer.Option(..., "--run-id", min=1, help="Run id containing judge scores"),
    output: Path = typer.Option(..., "--output", "-o", help="JSONL file to fill in by hand"),
    database: Path = typer.Option(Path("assay.sqlite3"), "--database", "-d", help="Assay SQLite database"),
    limit: int = typer.Option(50, "--limit", min=30, max=50, help="Export 30 to 50 examples"),
    seed: int = typer.Option(0, "--seed", help="Seed used to reproduce the random sample"),
) -> None:
    """Export blind questions and answers for manual judge review."""
    from assay.storage import Storage

    storage = Storage(database)
    try:
        rows = storage.judge_audit_items(run_id, limit, seed=seed)
    finally:
        storage.close()
    if len(rows) < 30:
        raise typer.BadParameter(f"Run {run_id} has only {len(rows)} judge-scored answers; at least 30 are required")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps({
                "response_id": row["response_id"],
                "question": row["question"],
                "answer": row["answer"],
                "human_score": None,
            }, ensure_ascii=False) + "\n")
    typer.echo(
        f"Exported {len(rows)} blind answers to {output} (seed {seed}); "
        "fill human_score with a value from 0 to 1."
    )


@audit_app.command("agreement")
def audit_agreement(
    run_id: int = typer.Option(..., "--run-id", min=1, help="Run id containing judge scores"),
    labels: Path = typer.Option(..., "--labels", exists=True, readable=True, help="Completed audit JSONL file"),
    database: Path = typer.Option(Path("assay.sqlite3"), "--database", "-d", help="Assay SQLite database"),
) -> None:
    """Compare filled human scores with stored judge scores."""
    from assay.storage import Storage

    human_scores: dict[int, float] = {}
    try:
        with labels.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    item = json.loads(line)
                    if not isinstance(item, dict):
                        raise ValueError("each line must be a JSON object")
                    if item.get("human_score") is None:
                        continue
                    score = float(item["human_score"])
                    response_id = item.get("response_id")
                    if isinstance(response_id, bool) or not isinstance(response_id, int):
                        raise ValueError("response_id must be an integer JSON value")
                    if not 0 <= score <= 1:
                        raise ValueError("human_score must be between 0 and 1")
                    if response_id in human_scores:
                        raise ValueError(f"duplicate response_id {response_id}")
                    human_scores[response_id] = score
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                    raise typer.BadParameter(f"Invalid labels JSONL line {line_number}: {exc}") from exc
    except OSError as exc:
        raise typer.BadParameter(f"Could not read labels file: {exc}") from exc
    if not 30 <= len(human_scores) <= 50:
        raise typer.BadParameter(f"Provide 30 to 50 completed human_score labels; found {len(human_scores)}")
    storage = Storage(database)
    try:
        report = storage.judge_audit_agreement(run_id, human_scores)
    finally:
        storage.close()
    if report["count"] != len(human_scores):
        raise typer.BadParameter(f"Only {report['count']} labels match judge-scored responses in run {run_id}")
    typer.echo(f"Compared answers     {report['count']}")
    typer.echo(f"Pass/fail agreement  {report['agreement']:.1%}")
    typer.echo(f"Mean absolute error  {report['mean_absolute_error']:.3f} (0–1 scale)")


if __name__ == "__main__":
    app()
