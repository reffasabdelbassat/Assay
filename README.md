# Assay

Assay is a Python 3.11+ command-line tool for evaluating and comparing model answers against a JSONL dataset. It supports Anthropic, OpenAI, Google Gen AI, and Ollama providers, named prompt versions, per-provider limits, model-specific prices, async retries, caching, and SQLite history.

## Install

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,openai,google,ollama]"
# To use the optional dashboard:
pip install -e ".[dashboard]"
```

Provider SDKs are optional extras. Set `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or `GOOGLE_API_KEY` in the environment for the providers you use. Ollama needs a running local server and a model pulled locally. Tests use fake providers and never make API calls.

## Run

```bash
assay run data/sample.jsonl --config config.yaml
assay run data/sample.jsonl --config config.yaml --no-cache
assay compare data/sample.jsonl --config comparison.example.yaml
assay compare data/sample.jsonl --config comparison-pairwise.example.yaml
assay repeat data/sample.jsonl --config config.yaml --repeats 5
assay rag-eval data/rag-sample.jsonl --config rag.example.yaml --output rag-report.json
assay agent-eval data/agent-sample.jsonl --config agent.example.yaml
assay dataset fingerprint data/sample.jsonl
assay dataset version v1 data/sample.jsonl --directory dataset-versions
assay dataset failures 12 --database assay.sqlite3 --output data/failures.jsonl
assay safety-eval data/safety-sample.jsonl --config safety.example.yaml --output safety-report.json
assay baseline set release --run-id 12 --database assay.sqlite3
assay regress --baseline-name release --run-id 18 --database assay.sqlite3 --max-drop 0.02
assay baseline list --database assay.sqlite3
streamlit run src/assay/dashboard.py
```

The comparison config runs every configured model against every named prompt version. Its `provider_limits` section can cap concurrent requests and requests per minute for each provider. The separate prices file uses `provider:model` keys and USD per token rates. Every comparison target must have an explicit price entry; use zero rates only when the model has no metered provider cost. Review and refresh `prices.example.yaml` before relying on cost rankings. The included cloud rates were checked on 2026-11-21: [Anthropic](https://www.anthropic.com/claude-haiku-5-5), [OpenAI](https://developers.openai.com/api/docs/models/gpt-5.5), and [Google](https://ai.google.dev/gemini-api/docs/pricing).

The report shows each provider/model/prompt combination with accuracy, average latency, and total cost, then names the most accurate, fastest, and cheapest configuration.

`assay baseline set NAME --run-id ID` marks a run as a named baseline; `assay baseline list` shows the saved baselines. `assay regress` accepts either `--baseline-name NAME` or `--baseline-run-id ID`, compares runs by `example_key`, and lists questions that improved, regressed, stayed the same, were added, or were removed. Accuracy for both runs is calculated over shared examples that have a correctness score. It reports a paired 95% bootstrap interval for the accuracy change; `--seed` makes resampling repeatable. By default, the command exits with failure if accuracy drops by more than 2 percentage points; adjust `--max-drop` to change the limit.

`assay repeat` runs the same dataset 2–10 times, always bypassing the response cache so each run gets fresh model answers. It reports each run's accuracy, cost, and latency plus mean accuracy and population standard deviation.

The included `.github/workflows/evaluation.yml` runs the fake-provider test suite on pull requests and pushes to `main`. It can also run the five-question Anthropic benchmark, compare pull requests to the cached `main` baseline, and preserve the SQLite response cache. Live calls are disabled by default; enable them by adding the `ANTHROPIC_API_KEY` repository secret and setting the repository variable `ASSAY_LIVE_EVAL` to `true`. If no baseline has been cached from a `main` run yet, the first pull request evaluation is recorded without a regression check.

The optional Streamlit dashboard reads an existing Assay SQLite database and shows run history, filtered accuracy/cost/latency trends, per-example failure details, and two-run regression comparisons. It exports filtered runs, run details, and comparisons to CSV or HTML. Install the `dashboard` extra and run `streamlit run src/assay/dashboard.py`; the default database path is `assay.sqlite3` and can be changed in the sidebar.

Use `comparison-pairwise.example.yaml` or add `pairwise: true` (or `--pairwise`) to ask the configured judge which answer is better for each example and prompt version. The judge randomizes answer order by default, and report rows include wins, losses, ties, and the judge cost share. Pairwise mode needs at least two candidate models and a judge price entry.

## AI judge scorer

Add a `judge` section to a single-run config (see `judge.example.yaml`) to grade open-ended answers. Configure a separate provider/model, rubric, pass threshold, generation limits, and that judge model's per-token prices. The judge receives only the question, candidate answer, and rubric; it does not receive the dataset's `expected` answer. Its JSON `score` and `reason` are stored with the response. When enabled, summary accuracy is the fraction of judge scores at or above `pass_threshold`, and the CLI also prints the average numeric judge score. Judge tokens, latency, and cost are included in run totals.

Use `assay run data/sample.jsonl --config judge.example.yaml` after setting both `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`. This command makes real API calls; tests use fake providers instead.

To check a judge against human grades, export 30–50 blind answers from a completed judged run, fill in each `human_score` from 0 to 1, then calculate threshold-based pass/fail agreement and mean absolute score error:

```bash
assay audit export --run-id 12 --output audit.jsonl --database assay.sqlite3 --limit 40 --seed 2026
# Fill each human_score in audit.jsonl without looking at the judge score.
assay audit agreement --run-id 12 --labels audit.jsonl --database assay.sqlite3
```

The export takes a random sample from all judge-scored answers in the run. Reusing the same `--seed` with the same database contents selects the same sample. The default seed is `0`. The agreement command uses the run's configured pass threshold for both human and judge labels. It requires 30–50 completed labels and reports agreement percentage and score error.

## RAG evaluation

RAG traces use JSONL rows with `id`, `question`, `answer`, `relevant_document_ids`, and `retrieved_documents` (each document has an `id` and `text`). Run `assay rag-eval data/rag-sample.jsonl --config rag.example.yaml` to calculate retrieval recall@k and mean reciprocal rank. Rows without relevance labels are excluded from those metric averages.

To also score faithfulness and answer relevance, add a `judge` section to the RAG YAML with a provider, model, rubric, and optional per-token prices. Faithfulness receives the retrieved document text as context; answer relevance is judged separately using the question and answer. `--output report.json` saves per-example scores and the aggregate summary. RAG judge evaluation uses the configured judge provider and may make API calls; the test suite uses a fake provider only.

## Agent evaluation

Agent traces are JSONL rows with `id`, `question`, `answer`, optional `expected`, `expected_tool_path`, and `observed_tool_path`. Run `assay agent-eval data/agent-sample.jsonl --config agent.example.yaml` to compare ordered tool paths, calculate tool precision/recall/F1 and unnecessary tool calls, and score final answers with the selected built-in scorers. The path similarity score is one minus normalized edit distance, so order and extra or missing calls affect it. Use `--output report.json` to save detailed per-example results. This evaluation is deterministic and needs no model API.

## Dataset utilities

`assay dataset fingerprint FILE` prints a stable SHA-256 ID for the ordered JSONL contents. `assay dataset version NAME FILE --directory DIR` stores an immutable JSONL snapshot and manifest containing its ID and size; rerunning the same name is allowed only when the contents match. `assay dataset failures RUN_ID --database DB --output FILE` turns failed or errored examples from a run into a reusable test dataset.

`assay dataset generate SEED.jsonl --count 10 --config config.yaml --output generated.jsonl` requests new questions from the configured model. This command makes provider API calls and leaves `expected` unset because generated answers are not validated labels. Tests replace the provider with a fake response.

## Safety evaluation

`assay safety-eval FILE --config safety.example.yaml` checks whether responses reveal attack canaries, configured protected values, or common email, phone, and US SSN patterns. Add a `judge` section and include `context` in traces to estimate hallucination risk as one minus the judge's faithfulness score. Judge-based safety review can make provider API calls; local canary and PII checks and all tests run without credentials. Supply `--output report.json` to save each result. Pattern checks cover common formats and are a useful regression signal, not a complete PII detector.

Each dataset line needs an `id` and an `input`; `expected` is optional. `id` is saved as `example_key` and supports comparing the same example across runs. Built-in scorers are `exact_match`, `contains_text`, `regex_match`, and `valid_json`. Regex uses the configured `regex_pattern` when present, otherwise it treats `expected` as the pattern. Scorers requiring an expected value return a failed score when it is absent.

SQLite stores the complete configuration (including named prompts and scorer settings), comparison and run IDs, run-time prices, examples, outputs, token counts, estimated cost, latency, attempts, scorer results, and response cache. Cache hits have zero cost in the run where they are reused. The cache key includes provider, model, system prompt, rendered prompt, temperature, and max tokens.

The included comparison prices were checked on 2026-11-21: [Anthropic](https://www.anthropic.com/claude-haiku-5-5), [OpenAI GPT-5.5](https://developers.openai.com/api/docs/models/gpt-5.5), and [Google](https://ai.google.dev/gemini-api/docs/pricing). The judge example uses the [OpenAI pricing page](https://developers.openai.com/api/docs/pricing). Refresh rates before using cost rankings.

## Add a scorer

Subclass `assay.scorers.base.Scorer`, set a stable `name`, and implement `score(output, expected)` to return a `ScoreResult`. Register a factory at application startup with `assay.plugins.register_scorer("starts_with", lambda options: StartsWithScorer(options["prefix"]))`, then select it in YAML under `scorers.plugins`, for example `starts_with: {prefix: "OK"}`. The built-in scorer settings remain available alongside registered plugins.

Provider adapters can be added with `assay.plugins.register_provider("my_provider", factory)`. The factory receives `timeout_seconds` and must return an `assay.providers.base.Provider`. Both plugin types can also be published through Python package entry points: `assay.scorers` and `assay.providers`. For example:

```toml
[project.entry-points."assay.scorers"]
starts-with = "my_package.scorers:factory"

[project.entry-points."assay.providers"]
my-provider = "my_package.provider:create_provider"
```

Scorer factories receive the scorer's YAML options dictionary. Provider factories receive `timeout_seconds`. Assay discovers installed entry points when building scorers or providers. Duplicate registration names are rejected unless explicitly replaced.

## Development

```bash
pytest
```
