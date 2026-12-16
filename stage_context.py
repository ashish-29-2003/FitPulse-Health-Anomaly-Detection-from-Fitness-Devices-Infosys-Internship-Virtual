"""Stage execution context storage for FitPulse AI stage chatbot."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

STAGE_CTX_KEY = "stage_ctx"
MAX_SAMPLE_ROWS = 10

# Columns/table keys associated with raw heart-rate or minute-sleep records.
_RAW_SENSITIVE_TABLE_KEYS = {"hr_raw", "sleep_raw", "raw_hr", "raw_sleep"}
_RAW_HR_COLS = {"Id", "Time", "Value"}
_RAW_SLEEP_COLS = {"Id", "date", "value", "logId"}

# Static metadata used for generic descriptions when a stage has not been run yet
# and to supply short stage context & caveats to the tutor prompt.
STAGE_METADATA: dict[str, dict[str, Any]] = {
    "m1_load": {
        "title": "Milestone 1 · Task 1-2: Load & Preview Files",
        "objective": "Load all 5 watch CSV datasets and inspect their shapes, columns, and sample structure.",
        "generic_description": (
            "Reads the 5 uploaded watch CSV files (Daily Activity, Hourly Steps, Hourly Intensities, "
            "Sleep, and Heart Rate), displays row/column counts for each, and previews the first rows."
        ),
        "depends_on": [],
        "default_caveats": [
            "Raw heart-rate and minute-level sleep rows are withheld from the AI context for privacy; only aggregate summaries and column metadata are shared."
        ],
    },
    "m1_parse": {
        "title": "Milestone 1 · Task 3-5: Parse Timestamps & Statistics",
        "objective": "Convert string timestamp columns into datetimes and compute descriptive statistics.",
        "generic_description": (
            "Parses date/time columns across all 5 datasets into datetime objects, computes the overall "
            "tracking date range in days, checks for unparsed (NaT) timestamps, and displays summary "
            "statistics (mean, std, min, max, quartiles) for numeric columns."
        ),
        "depends_on": ["m1_load"],
        "default_caveats": [
            "Timestamp parsing uses fixed watch date/time formats with errors='coerce', so non-matching formats become NaT."
        ],
    },
    "m1_resample": {
        "title": "Milestone 1 · Task 6-7: Resample & Normalize",
        "objective": "Aggregate hourly step records to daily totals and compare MinMax vs StandardScaler normalization.",
        "generic_description": (
            "Groups hourly step counts by date and user Id to verify daily step totals, then scales numeric "
            "daily activity columns using both MinMaxScaler (0 to 1 range) and StandardScaler (mean 0, std 1)."
        ),
        "depends_on": ["m1_load", "m1_parse"],
        "default_caveats": [
            "MinMaxScaler compresses values into [0, 1] and is sensitive to extreme outliers; StandardScaler assumes centering around the mean and unit variance."
        ],
    },
    "m1_master": {
        "title": "Milestone 1 · Task 8-9: Master DataFrame",
        "objective": "Merge daily activity, hourly steps, daily sleep minutes, and daily heart-rate aggregates into one table.",
        "generic_description": (
            "Left-joins hourly step totals, aggregated daily sleep minutes, and daily heart-rate summaries "
            "(mean, max, min) onto the daily activity dataframe by (Id, date), then imputes zeros and missing values."
        ),
        "depends_on": ["m1_load", "m1_parse"],
        "default_caveats": [
            "Zeros are converted to NaN and forward/back-filled across all rows rather than per user (Id), so values can bleed between users."
        ],
    },
    "m2_tsfresh": {
        "title": "Milestone 2 · Task 10-12: TSFresh Feature Extraction",
        "objective": "Extract summary time-series features from each user's heart-rate series using TSFresh.",
        "generic_description": (
            "Formats heart-rate readings as (id, time, value), runs TSFresh extract_features with "
            "MinimalFCParameters, computes feature statistics and top-variance correlations, and applies "
            "MinMax scaling for heatmap analysis."
        ),
        "depends_on": ["m1_load", "m1_parse"],
        "default_caveats": [
            "MinimalFCParameters produces only a small baseline set of summary features per user."
        ],
    },
    "m2_prophet": {
        "title": "Milestone 2 · Task 13-17: Prophet Forecasting",
        "objective": "Forecast daily steps, calories, active minutes, sleep duration, and average heart rate for 30 days.",
        "generic_description": (
            "Aggregates daily totals/averages for steps, calories, very active minutes, sleep minutes, and "
            "heart rate, fits separate Prophet models, and generates 30-day forward forecasts with uncertainty intervals."
        ),
        "depends_on": ["m1_load", "m1_parse"],
        "default_caveats": [
            "Sleep and heart-rate forecasts require at least 8 historical days and are skipped otherwise; daily sums aggregate across all users present on each date."
        ],
    },
    "m2_cluster_prep": {
        "title": "Milestone 2 · Task 18-20: Clustering Preparation",
        "objective": "Build per-user mean activity profiles and standardize them with StandardScaler.",
        "generic_description": (
            "Aggregates 6 daily activity metrics (TotalSteps, Calories, VeryActiveMinutes, FairlyActiveMinutes, "
            "LightlyActiveMinutes, SedentaryMinutes) per user Id and standardizes them to zero mean and unit variance."
        ),
        "depends_on": ["m1_load", "m1_parse"],
        "default_caveats": [
            "Aggregating by user mean collapses day-to-day variability into a single profile per user."
        ],
    },
    "m2_kmeans_dbscan": {
        "title": "Milestone 2 · Task 21-22: KMeans & DBSCAN Clustering",
        "objective": "Segment users with KMeans (k=3) and DBSCAN, evaluate k via elbow/silhouette, and compare algorithms.",
        "generic_description": (
            "Runs KMeans (k=3) and DBSCAN (eps=1.5, min_samples=2) on the 6 standardized per-user features, "
            "sweeps k=2..9 for inertia and silhouette score, projects clusters into 2D/3D PCA space, and measures algorithm agreement."
        ),
        "depends_on": ["m2_cluster_prep"],
        "default_caveats": [
            "The dataset has very few users, so clusters, DBSCAN noise points (-1), and silhouette scores are sensitive to settings; KMeans uses a fixed k=3."
        ],
    },
    "m2_dimred": {
        "title": "Milestone 2 · Task 23-26: Dimensionality Reduction (PCA & t-SNE)",
        "objective": "Project the 6D standardized user profiles into 2D using linear PCA and non-linear t-SNE.",
        "generic_description": (
            "Applies 2-component PCA (measuring explained variance) and 2D t-SNE on the 6 standardized user "
            "features, coloring points by KMeans (k=3) cluster assignments."
        ),
        "depends_on": ["m2_cluster_prep", "m2_kmeans_dbscan"],
        "default_caveats": [
            "The dataset has very few users, so t-SNE embeddings are sensitive to perplexity and random initialization, and colors reflect fixed k=3 KMeans."
        ],
    },
    "m2_profiling": {
        "title": "Milestone 2 · Task 27: Cluster Profiling",
        "objective": "Summarize activity levels per KMeans cluster and assign human-readable activity group labels.",
        "generic_description": (
            "Groups users by their KMeans (k=3) cluster, computes per-cluster averages for steps, calories, and "
            "activity minutes, and labels each cluster as Very Active, Moderately Active, or Sedentary using step and active-minute rules."
        ),
        "depends_on": ["m2_cluster_prep", "m2_kmeans_dbscan"],
        "default_caveats": [
            "The dataset has very few users and uses a fixed k=3, so cluster profiles are sensitive to sample size and clustering settings."
        ],
    },
}


def _to_json_safe(value: Any) -> Any:
    """Recursively convert pandas/numpy/date objects into plain JSON-serializable values."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if np.isnan(value) or np.isinf(value):
            return None
        return round(value, 4)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        f_val = float(value)
        if np.isnan(f_val) or np.isinf(f_val):
            return None
        return round(f_val, 4)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, pd.Timedelta):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, pd.Series):
        return [_to_json_safe(v) for v in value.head(MAX_SAMPLE_ROWS).tolist()]
    if isinstance(value, pd.Index):
        return [_to_json_safe(v) for v in value.tolist()]
    if isinstance(value, np.ndarray):
        return _to_json_safe(value.tolist())
    if isinstance(value, pd.DataFrame):
        return _serialize_table(value)
    return str(value)


def _is_raw_sensitive_table(name: str, df_or_rows: Any) -> bool:
    """Block raw heart-rate or minute-level sleep row tables from being stored/sent."""
    if name.lower() in _RAW_SENSITIVE_TABLE_KEYS:
        return True
    cols: set[str] = set()
    if isinstance(df_or_rows, pd.DataFrame):
        cols = set(map(str, df_or_rows.columns))
    elif isinstance(df_or_rows, list) and df_or_rows and isinstance(df_or_rows[0], dict):
        cols = set(map(str, df_or_rows[0].keys()))
    elif isinstance(df_or_rows, dict) and "columns" in df_or_rows:
        cols = set(map(str, df_or_rows["columns"]))
    if _RAW_HR_COLS.issubset(cols) and len(cols) <= 4:
        return True
    if _RAW_SLEEP_COLS.issubset(cols) and len(cols) <= 5:
        return True
    return False


def _serialize_table(table: Any) -> list[dict[str, Any]]:
    """Convert a DataFrame or list of row dicts to at most MAX_SAMPLE_ROWS JSON-safe dicts."""
    if isinstance(table, pd.DataFrame):
        if table.empty:
            return []
        sample = table.head(MAX_SAMPLE_ROWS).copy()
        records = sample.to_dict(orient="records")
        return [_to_json_safe(row) for row in records]
    if isinstance(table, list):
        return [_to_json_safe(row) for row in table[:MAX_SAMPLE_ROWS]]
    if isinstance(table, dict):
        return [_to_json_safe(table)]
    return []


def _sanitize_tables(tables: dict[str, Any] | None) -> dict[str, Any]:
    """Ensure all recorded tables contain <=10 sample rows and no raw HR/sleep rows."""
    if not tables:
        return {}
    clean: dict[str, Any] = {}
    for name, value in tables.items():
        if _is_raw_sensitive_table(name, value):
            continue
        clean[str(name)] = _serialize_table(value)
    return clean


def init_stage_context_store() -> dict[str, dict[str, Any]]:
    """Ensure st.session_state['stage_ctx'] exists and return it."""
    if STAGE_CTX_KEY not in st.session_state or not isinstance(st.session_state[STAGE_CTX_KEY], dict):
        st.session_state[STAGE_CTX_KEY] = {}
    return st.session_state[STAGE_CTX_KEY]


def record_stage(
    stage_id: str,
    title: str,
    objective: str,
    method: str,
    params: dict[str, Any],
    metrics: dict[str, Any],
    observations: list[str] | str,
    tables: dict[str, Any] | None = None,
    caveats: list[str] | str | None = None,
) -> dict[str, Any]:
    """Record compact, JSON-safe stage execution results into st.session_state['stage_ctx'][stage_id]."""
    store = init_stage_context_store()
    meta = STAGE_METADATA.get(stage_id, {})

    if isinstance(observations, str):
        obs_list = [observations] if observations.strip() else []
    else:
        obs_list = [str(o) for o in (observations or []) if str(o).strip()]

    default_caveats = list(meta.get("default_caveats", []))
    if isinstance(caveats, str):
        extra_caveats = [caveats] if caveats.strip() else []
    elif caveats:
        extra_caveats = [str(c) for c in caveats if str(c).strip()]
    else:
        extra_caveats = []

    merged_caveats = list(dict.fromkeys(default_caveats + extra_caveats))

    entry = {
        "stage_id": stage_id,
        "status": "run",
        "title": str(title),
        "objective": str(objective),
        "method": str(method),
        "params": _to_json_safe(params or {}),
        "metrics": _to_json_safe(metrics or {}),
        "observations": obs_list,
        "tables": _sanitize_tables(tables),
        "caveats": merged_caveats,
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
    }
    store[stage_id] = entry
    return entry


def get_stage_context(stage_id: str) -> dict[str, Any]:
    """Return the recorded context for stage_id, or a structured not_run placeholder."""
    store = init_stage_context_store()
    if stage_id in store and isinstance(store[stage_id], dict):
        return store[stage_id]
    meta = STAGE_METADATA.get(stage_id, {})
    return {
        "stage_id": stage_id,
        "status": "not_run",
        "title": meta.get("title", stage_id),
        "objective": meta.get("objective", ""),
        "generic_description": meta.get("generic_description", "No description available for this stage."),
        "caveats": list(meta.get("default_caveats", [])),
    }


def get_dependent_stage_contexts(stage_id: str) -> list[dict[str, Any]]:
    """Return compact summaries for earlier stages that stage_id depends on, only if they were run."""
    meta = STAGE_METADATA.get(stage_id, {})
    deps = meta.get("depends_on", [])
    store = init_stage_context_store()
    results: list[dict[str, Any]] = []
    for dep_id in deps:
        dep_ctx = store.get(dep_id)
        if dep_ctx and dep_ctx.get("status") == "run":
            results.append(
                {
                    "stage_id": dep_id,
                    "title": dep_ctx.get("title", dep_id),
                    "metrics": dep_ctx.get("metrics", {}),
                    "params": dep_ctx.get("params", {}),
                }
            )
    return results
