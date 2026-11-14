"""Temporal edge splitting utilities for link prediction."""

from __future__ import annotations

import ast
import re
from typing import Tuple, cast

import pandas as pd


CUTOFF_TIMESTAMP = pd.Timestamp("2026-02-07T23:59:59+00:00")


def _normalize_pair(source: object, target: object) -> tuple[str, str]:
    source_text = str(source)
    target_text = str(target)
    if source_text > target_text:
        return target_text, source_text
    return source_text, target_text


def _aggregate_events_to_edges(
    events_df: pd.DataFrame,
    source_col: str = "source",
    target_col: str = "target",
) -> pd.DataFrame:
    if events_df.empty:
        return pd.DataFrame({"from": [], "to": [], "interactions": []})

    pairs = []
    for source, target in zip(events_df[source_col], events_df[target_col]):
        if pd.isna(source) or pd.isna(target) or source == target:
            continue
        pairs.append(_normalize_pair(source, target))
    if not pairs:
        return pd.DataFrame({"from": [], "to": [], "interactions": []})

    edges = pd.DataFrame(pairs, columns=["from", "to"])
    edges["interactions"] = 1
    return edges.groupby(["from", "to"], as_index=False)["interactions"].sum()


def split_interaction_events_by_time(
    events_df: pd.DataFrame,
    train_fraction: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Split timestamped interaction events into train edges and future new links."""
    empty_edges = pd.DataFrame({"from": [], "to": [], "interactions": []})
    if events_df.empty:
        return empty_edges.copy(), empty_edges.copy(), {
            "status": "no_interaction_events",
            "train_events": 0,
            "test_events": 0,
            "train_edges": 0,
            "test_new_edges": 0,
            "dropped_cold_start_edges": 0,
        }

    events = events_df.copy()
    events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True, errors="coerce")
    events = events[pd.notna(events["timestamp"])].sort_values("timestamp").reset_index(drop=True)
    if events.empty:
        return empty_edges.copy(), empty_edges.copy(), {
            "status": "no_valid_timestamps",
            "train_events": 0,
            "test_events": 0,
            "train_edges": 0,
            "test_new_edges": 0,
            "dropped_cold_start_edges": 0,
        }

    split_index = int(len(events) * train_fraction)
    split_index = min(max(split_index, 1), len(events) - 1) if len(events) > 1 else len(events)
    train_events = events.iloc[:split_index].copy()
    test_events = events.iloc[split_index:].copy()
    train_edges = _aggregate_events_to_edges(train_events)
    train_pairs = {
        _normalize_pair(source, target)
        for source, target in zip(train_edges["from"], train_edges["to"])
    }
    train_nodes = set(train_edges["from"].astype(str)) | set(train_edges["to"].astype(str))

    if test_events.empty:
        test_edges = empty_edges.copy()
        dropped_cold_start = 0
        raw_new_edges = 0
    else:
        test_events["_pair"] = [
            _normalize_pair(source, target)
            for source, target in zip(test_events["source"], test_events["target"])
        ]
        new_events = test_events[~test_events["_pair"].isin(train_pairs)].copy()
        raw_new_edges = int(new_events["_pair"].nunique())
        warm_mask = (
            new_events["source"].astype(str).isin(train_nodes)
            & new_events["target"].astype(str).isin(train_nodes)
        )
        dropped_cold_start = int(new_events.loc[~warm_mask, "_pair"].nunique())
        warm_events = new_events.loc[warm_mask].drop(columns=["_pair"])
        test_edges = _aggregate_events_to_edges(warm_events)

    cutoff_timestamp = (
        test_events["timestamp"].min()
        if not test_events.empty
        else train_events["timestamp"].max()
    )
    summary = {
        "status": "ready",
        "train_fraction": float(train_fraction),
        "cutoff_timestamp": cutoff_timestamp.isoformat() if pd.notna(cutoff_timestamp) else None,
        "train_events": int(len(train_events)),
        "test_events": int(len(test_events)),
        "train_edges": int(len(train_edges)),
        "test_new_edges": int(len(test_edges)),
        "raw_test_new_edges": raw_new_edges,
        "dropped_cold_start_edges": dropped_cold_start,
    }
    return train_edges, test_edges, summary


def _extract_author_name(author_value: object) -> str | None:
    if author_value is None:
        return None

    if not isinstance(author_value, (str, dict)):
        try:
            if author_value != author_value:
                return None
        except Exception:
            pass

    if isinstance(author_value, dict):
        name = author_value.get("name")
        if isinstance(name, str):
            name = name.strip()
            if name:
                return name

    if isinstance(author_value, str):
        text = author_value.strip()
        if not text:
            return None

        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            parsed = None

        if isinstance(parsed, dict):
            name = parsed.get("name")
            if isinstance(name, str):
                name = name.strip()
                if name:
                    return name

        match = re.search(r"['\"]name['\"]\s*:\s*['\"]([^'\"]+)['\"]", text)
        if match:
            name = match.group(1).strip()
            if name:
                return name

        return text

    text = str(author_value).strip()
    return text or None


def _resolve_time_col(posts_df: pd.DataFrame, preferred: str = "created_at") -> str:
    if preferred in posts_df.columns:
        return preferred
    if "updated_at" in posts_df.columns:
        return "updated_at"
    raise KeyError("No supported time column found; expected created_at or updated_at")


def _build_node_first_post_time(
    posts_df: pd.DataFrame,
    author_col: str = "author",
    time_col: str = "created_at",
) -> pd.Series:
    time_col = _resolve_time_col(posts_df, preferred=time_col)
    posts: pd.DataFrame = posts_df.loc[:, [author_col, time_col]].copy()  # type: ignore[assignment]
    posts[author_col] = posts[author_col].map(_extract_author_name)
    posts = posts[pd.notna(posts[author_col]) & pd.notna(posts[time_col])]  # type: ignore[assignment]
    posts[time_col] = pd.to_datetime(posts[time_col], utc=True, errors="coerce")
    posts = posts[pd.notna(posts[time_col])]  # type: ignore[assignment]
    result = posts.groupby(author_col, sort=False)[time_col].min()
    return cast(pd.Series, result)


def _build_node_last_post_time(
    posts_df: pd.DataFrame,
    author_col: str = "author",
    time_col: str = "created_at",
) -> pd.Series:
    time_col = _resolve_time_col(posts_df, preferred=time_col)
    posts: pd.DataFrame = posts_df.loc[:, [author_col, time_col]].copy()  # type: ignore[assignment]
    posts[author_col] = posts[author_col].map(_extract_author_name)
    posts = posts[pd.notna(posts[author_col]) & pd.notna(posts[time_col])]  # type: ignore[assignment]
    posts[time_col] = pd.to_datetime(posts[time_col], utc=True, errors="coerce")
    posts = posts[pd.notna(posts[time_col])]  # type: ignore[assignment]
    result = posts.groupby(author_col, sort=False)[time_col].max()
    return cast(pd.Series, result)


def split_social_graph_by_time(
    social_df: pd.DataFrame,
    posts_df: pd.DataFrame,
    cutoff: pd.Timestamp | None = None,
    source_col: str = "from",
    target_col: str = "to",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split social graph edges into train/test using post timestamps."""
    cutoff_ts = cutoff if cutoff is not None else CUTOFF_TIMESTAMP
    if pd.isna(cutoff_ts):  # type: ignore[arg-type]
        cutoff_ts = CUTOFF_TIMESTAMP
    cutoff_ts = cast(pd.Timestamp, pd.Timestamp(cutoff_ts))  # type: ignore[arg-type]
    if cutoff_ts.tzinfo is None:
        cutoff_ts = cutoff_ts.tz_localize("UTC")
    else:
        cutoff_ts = cutoff_ts.tz_convert("UTC")
    node_first_time = _build_node_first_post_time(posts_df)
    node_last_time = _build_node_last_post_time(posts_df)

    edges = social_df.copy()
    first_time_map = {str(node): time for node, time in node_first_time.items()}
    last_time_map = {str(node): time for node, time in node_last_time.items()}
    source_nodes = edges[source_col].astype(str)
    target_nodes = edges[target_col].astype(str)
    source_first_times = pd.to_datetime(source_nodes.map(first_time_map.get), utc=True, errors="coerce")
    target_first_times = pd.to_datetime(target_nodes.map(first_time_map.get), utc=True, errors="coerce")
    source_last_times = pd.to_datetime(source_nodes.map(last_time_map.get), utc=True, errors="coerce")
    target_last_times = pd.to_datetime(target_nodes.map(last_time_map.get), utc=True, errors="coerce")
    has_first_times = source_first_times.notna() & target_first_times.notna()
    has_last_times = source_last_times.notna() & target_last_times.notna()
    first_edge_time = pd.Series(pd.NaT, index=edges.index, dtype="datetime64[ns, UTC]")
    first_edge_time.loc[has_first_times] = pd.DataFrame(
        {
            "source_time": source_first_times[has_first_times],
            "target_time": target_first_times[has_first_times],
        }
    ).max(axis=1)
    first_edge_time = pd.to_datetime(first_edge_time, utc=True)

    last_edge_time = pd.Series(pd.NaT, index=edges.index, dtype="datetime64[ns, UTC]")
    last_edge_time.loc[has_last_times] = pd.DataFrame(
        {
            "source_time": source_last_times[has_last_times],
            "target_time": target_last_times[has_last_times],
        }
    ).max(axis=1)
    last_edge_time = pd.to_datetime(last_edge_time, utc=True)

    train_mask = first_edge_time <= cutoff_ts
    test_mask = last_edge_time > cutoff_ts

    train_edges = edges.loc[train_mask].copy()
    train_nodes = {str(node) for node, node_time in node_first_time.items() if node_time <= cutoff_ts}
    test_edges = edges.loc[test_mask].copy()
    if train_nodes:
        in_train_source = source_nodes.loc[test_mask].isin(train_nodes)
        in_train_target = target_nodes.loc[test_mask].isin(train_nodes)
        test_edges = test_edges.loc[in_train_source & in_train_target].copy()

    return train_edges, test_edges
