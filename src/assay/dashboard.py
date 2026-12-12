"""Streamlit dashboard for exploring local Assay run history."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from assay.regression import compare_runs
from assay.storage import Storage


@st.cache_data(ttl=10)
def _load_history(database_path: str) -> list[dict[str, Any]]:
    storage = Storage(database_path)
    try:
        return storage.list_run_history()
    finally:
        storage.close()


def _flatten_details(rows: list[dict[str, Any]], scorer: str) -> list[dict[str, Any]]:
    flattened = []
    for row in rows:
        score = next((item for item in row["scores"] if item["scorer"] == scorer), None) if scorer != "All" else None
        passed = score["passed"] if score is not None else row["passed"]
        flattened.append({
            "example_key": row["example_key"],
            "question": row["input"],
            "expected": row["expected"],
            "answer": row["output"],
            "result": "pass" if passed is True else "fail" if passed is False else "unscored",
            "judge_score": row["judge_score"],
            "judge_reason": row["judge_reason"],
            "error": row["response_error"],
            "latency_ms": row["latency_ms"],
            "cost_usd": row["cost"],
            "scorer_details": json.dumps(score["details"], ensure_ascii=False) if score is not None else "",
        })
    return flattened


def main() -> None:
    st.set_page_config(page_title="Assay dashboard", page_icon="📊", layout="wide")
    st.title("Assay dashboard")
    st.caption("Browse evaluation history, inspect answers, and compare runs.")

    with st.sidebar:
        st.header("Database")
        database_path = st.text_input("SQLite file", value="assay.sqlite3")
        if st.button("Refresh data"):
            _load_history.clear()
            st.rerun()

    if not Path(database_path).is_file():
        st.info("No Assay database found at this path yet. Run an evaluation, then refresh.")
        st.stop()

    try:
        history = _load_history(str(Path(database_path).resolve()))
    except (sqlite3.Error, OSError, ValueError) as exc:
        st.error(f"Could not read the Assay database: {exc}")
        st.stop()
    if not history:
        st.info("This database has no evaluation runs yet.")
        st.stop()

    runs = pd.DataFrame(history)
    history_by_id = {item["id"]: item for item in history}
    runs["started_at"] = pd.to_datetime(runs["started_at"], utc=True, errors="coerce").dt.tz_convert(None)
    run_dates = runs["started_at"].dropna().dt.date
    min_date, max_date = run_dates.min(), run_dates.max()
    if min_date is None or pd.isna(min_date):
        min_date, max_date = pd.Timestamp.now().date(), pd.Timestamp.now().date()

    with st.sidebar:
        date_range = st.date_input("Run date range", value=(min_date, max_date))
        providers = st.multiselect("Provider", sorted(runs["provider"].dropna().unique()))
        models = st.multiselect("Model", sorted(runs["model"].dropna().unique()))
        prompts = st.multiselect("Prompt version", sorted(runs["prompt_version"].dropna().unique()))
        datasets = st.multiselect("Dataset fingerprint", sorted(runs["dataset_id"].dropna().unique()))
        scorer_options = sorted({scorer for names in runs["scorers"] for scorer in names})
        scorer_filter = st.selectbox("Scorer", ["All", *scorer_options])

    filtered = runs.copy()
    if isinstance(date_range, tuple) and len(date_range) == 2:
        filtered = filtered[
            filtered["started_at"].dt.date.between(date_range[0], date_range[1])
        ]
    if providers:
        filtered = filtered[filtered["provider"].isin(providers)]
    if models:
        filtered = filtered[filtered["model"].isin(models)]
    if prompts:
        filtered = filtered[filtered["prompt_version"].isin(prompts)]
    if datasets:
        filtered = filtered[filtered["dataset_id"].isin(datasets)]
    if scorer_filter != "All":
        filtered = filtered[filtered["scorers"].map(lambda names: scorer_filter in names)]
    if filtered.empty:
        st.warning("No runs match these filters.")
        st.stop()

    accuracies = filtered["accuracy"].dropna()
    average_accuracy = float(accuracies.mean()) if not accuracies.empty else None
    average_latency = float(filtered["average_latency_ms"].dropna().mean()) if filtered["average_latency_ms"].notna().any() else 0.0
    total_cost = float(filtered["total_cost"].fillna(0).sum())
    metric_columns = st.columns(4)
    metric_columns[0].metric("Runs", len(filtered))
    metric_columns[1].metric("Mean accuracy", f"{average_accuracy:.1%}" if average_accuracy is not None else "n/a")
    metric_columns[2].metric("Mean latency", f"{average_latency:.1f} ms")
    metric_columns[3].metric("Combined cost", f"${total_cost:.6f}")

    st.subheader("Trends")
    chart_columns = st.columns(3)
    chart_data = filtered.sort_values("started_at").set_index("started_at")
    with chart_columns[0]:
        st.caption("Accuracy")
        quality = chart_data["accuracy"].dropna()
        if quality.empty:
            st.info("No accuracy scores in this selection.")
        else:
            st.line_chart(quality)
    with chart_columns[1]:
        st.caption("Average latency (ms)")
        st.line_chart(chart_data["average_latency_ms"].fillna(0))
    with chart_columns[2]:
        st.caption("Total cost (USD)")
        st.line_chart(chart_data["total_cost"].fillna(0))

    st.subheader("Run history")
    history_columns = [
        "id", "started_at", "status", "provider", "model", "prompt_version", "dataset_id",
        "example_count", "accuracy", "average_latency_ms", "total_cost",
    ]
    display_history = filtered[history_columns].rename(columns={
        "id": "run_id", "started_at": "started_at_utc", "dataset_id": "dataset",
        "example_count": "examples", "average_latency_ms": "avg_latency_ms", "total_cost": "cost_usd",
    })
    st.dataframe(display_history, hide_index=True)
    st.download_button("Download filtered runs as CSV", display_history.to_csv(index=False),
                       file_name="assay-runs.csv", mime="text/csv")
    st.download_button("Download filtered runs as HTML", display_history.to_html(index=False, escape=True),
                       file_name="assay-runs.html", mime="text/html")

    st.subheader("Failure explorer")
    filtered_ids = [int(value) for value in filtered["id"].tolist()]
    selected_run_id = st.selectbox("Run to inspect", filtered_ids, format_func=lambda value: (
        f"Run {value} · {history_by_id[value]['model']} · {history_by_id[value]['started_at']}"
    ))
    storage = Storage(str(Path(database_path).resolve()))
    try:
        detail_rows = storage.run_details(selected_run_id)
        available_scorers = sorted({score["scorer"] for row in detail_rows for score in row["scores"]})
        detail_scorer = st.selectbox("Detail scorer", ["All", *available_scorers])
        show_failures = st.checkbox("Show failures and errors only", value=True)
        detail_data = _flatten_details(detail_rows, detail_scorer)
    except (sqlite3.Error, ValueError) as exc:
        st.error(f"Could not load run details: {exc}")
        st.stop()
    finally:
        storage.close()

    details_frame = pd.DataFrame(detail_data)
    if show_failures:
        details_frame = details_frame[(details_frame["result"] == "fail") | details_frame["error"].notna()]
    if details_frame.empty:
        st.success("No failures or provider errors for this run.")
    else:
        st.dataframe(details_frame, hide_index=True)
    st.download_button("Download run details as CSV", details_frame.to_csv(index=False),
                       file_name=f"assay-run-{selected_run_id}-details.csv", mime="text/csv")
    st.download_button("Download run details as HTML", details_frame.to_html(index=False, escape=True),
                       file_name=f"assay-run-{selected_run_id}-details.html", mime="text/html")

    st.subheader("Compare two runs")
    if len(filtered_ids) < 2:
        st.info("Select filters that include at least two runs to compare them.")
    else:
        left, right = st.columns(2)
        baseline_id = left.selectbox("Baseline run", filtered_ids, index=0, key="compare_baseline")
        current_id = right.selectbox("Current run", filtered_ids, index=len(filtered_ids) - 1, key="compare_current")
        if baseline_id == current_id:
            st.info("Choose two different runs.")
        else:
            comparison_storage = Storage(str(Path(database_path).resolve()))
            try:
                regression = compare_runs(comparison_storage, baseline_id, current_id)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.write(
                    f"Accuracy change: {regression['accuracy_delta']:+.1%}"
                    if regression["accuracy_delta"] is not None else "Accuracy change: n/a"
                )
                interval = regression["accuracy_delta_ci_95"]
                if interval is not None:
                    st.caption(f"95% paired bootstrap CI: [{interval[0]:+.1%}, {interval[1]:+.1%}]")
                st.json(regression["counts"])
                changes_frame = pd.DataFrame(regression["examples"])
                st.dataframe(changes_frame, hide_index=True)
                st.download_button("Download run comparison as CSV", changes_frame.to_csv(index=False),
                                   file_name=f"assay-{baseline_id}-vs-{current_id}.csv", mime="text/csv")
                st.download_button("Download run comparison as HTML", changes_frame.to_html(index=False, escape=True),
                                   file_name=f"assay-{baseline_id}-vs-{current_id}.html", mime="text/html")
            finally:
                comparison_storage.close()


if __name__ == "__main__":
    main()
