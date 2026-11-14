"""Advanced, train-only link prediction features and comparisons."""

from __future__ import annotations

import ast
from dataclasses import replace
import os
import time
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from .. import compute, link_prediction
from .common import (
    AnalysisContext,
    empty_metrics,
    first_available_community_column,
    normalize_pair,
    write_module_outputs,
)


MODULE_NAME = "advanced_link_prediction"
DEFAULT_MAX_TRAIN_POSITIVES = 50_000
DEFAULT_MAX_TEST_POSITIVES = 20_000
DEFAULT_FAST_MODE = True
ADVANCED_FEATURE_COLUMNS = [
    "truncated_katz",
    "same_primary_community",
    "community_pair_frequency",
    "pair_train_event_count",
    "source_train_event_count",
    "target_train_event_count",
    "source_recency_days",
    "target_recency_days",
    "submolt_overlap",
]


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return int(value)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _cap_edges(edges: pd.DataFrame, cap: int, seed: int) -> tuple[pd.DataFrame, bool]:
    if cap <= 0 or len(edges) <= cap:
        return edges.copy(), False
    sampled = edges.sample(n=cap, random_state=seed).sort_index().reset_index(drop=True)
    return sampled, True


def _parse_mapping(value: object) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value.strip():
        return {}
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _extract_name(value: object) -> str | None:
    mapping = _parse_mapping(value)
    for key in ("name", "display_name", "displayName"):
        result = mapping.get(key)
        if isinstance(result, str) and result.strip():
            return result.strip()
    return None


def _node_submolts_from_train_posts(
    posts_df: pd.DataFrame,
    train_events: pd.DataFrame,
) -> dict[str, set[str]]:
    if posts_df.empty or train_events.empty or "post_id" not in train_events.columns:
        return {}
    if "id" not in posts_df.columns or "author" not in posts_df.columns or "submolt" not in posts_df.columns:
        return {}

    train_post_ids = set(train_events["post_id"].dropna().astype(str))
    if not train_post_ids:
        return {}

    train_posts = posts_df[posts_df["id"].astype(str).isin(train_post_ids)].copy()
    node_submolts: dict[str, set[str]] = {}
    for _, row in train_posts.iterrows():
        author = _extract_name(row.get("author"))
        submolt = _extract_name(row.get("submolt"))
        if author and submolt:
            node_submolts.setdefault(author, set()).add(submolt)
    return node_submolts


def _community_lookup(assignments: pd.DataFrame) -> dict[str, int]:
    if assignments.empty or "node_id" not in assignments.columns:
        return {}
    community_col = first_available_community_column(assignments)
    if community_col is None:
        return {}
    lookup: dict[str, int] = {}
    for _, row in assignments[["node_id", community_col]].dropna().iterrows():
        try:
            lookup[str(row["node_id"])] = int(row[community_col])
        except (TypeError, ValueError):
            continue
    return lookup


def _community_pair_counts(
    graph: nx.Graph,
    lookup: dict[str, int],
) -> dict[tuple[int, int], int]:
    counts: dict[tuple[int, int], int] = {}
    if not lookup:
        return counts
    for source, target in graph.edges():
        source_community = lookup.get(str(source))
        target_community = lookup.get(str(target))
        if source_community is None or target_community is None:
            continue
        pair = tuple(sorted((source_community, target_community)))
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def _train_event_stats(train_events: pd.DataFrame) -> tuple[dict[tuple[str, str], int], dict[str, int], dict[str, float]]:
    if train_events.empty or "source" not in train_events.columns or "target" not in train_events.columns:
        return {}, {}, {}

    events = train_events.copy()
    pair_counts: dict[tuple[str, str], int] = {}
    node_counts: dict[str, int] = {}
    recency_days: dict[str, float] = {}
    timestamps = pd.to_datetime(events.get("timestamp"), utc=True, errors="coerce")
    max_timestamp = timestamps.max()

    for position, (_, row) in enumerate(events.iterrows()):
        source = str(row.get("source"))
        target = str(row.get("target"))
        if not source or not target or source == "nan" or target == "nan":
            continue
        pair = normalize_pair(source, target)
        pair_counts[pair] = pair_counts.get(pair, 0) + 1
        node_counts[source] = node_counts.get(source, 0) + 1
        node_counts[target] = node_counts.get(target, 0) + 1

        timestamp = timestamps.iloc[position] if position < len(timestamps) else pd.NaT
        if pd.notna(timestamp) and pd.notna(max_timestamp):
            days = max((max_timestamp - timestamp).total_seconds() / 86400.0, 0.0)
            recency_days[source] = min(recency_days.get(source, days), days)
            recency_days[target] = min(recency_days.get(target, days), days)
    return pair_counts, node_counts, recency_days


def _truncated_katz_score(
    graph: nx.Graph,
    source: object,
    target: object,
    beta: float = 0.05,
) -> float:
    if not graph.has_node(source) or not graph.has_node(target) or source == target:
        return 0.0
    source_neighbors = set(graph.neighbors(source))
    target_neighbors = set(graph.neighbors(target))
    paths_len_2 = len(source_neighbors & target_neighbors)
    paths_len_3 = 0
    for middle_1 in source_neighbors:
        if middle_1 == target:
            continue
        for middle_2 in graph.neighbors(middle_1):
            if middle_2 in {source, target, middle_1}:
                continue
            if graph.has_edge(middle_2, target):
                paths_len_3 += 1
    return float((beta**2 * paths_len_2) + (beta**3 * paths_len_3))


def build_advanced_features(
    graph: nx.Graph,
    candidates_df: pd.DataFrame,
    community_assignments: pd.DataFrame | None = None,
    posts_df: pd.DataFrame | None = None,
    train_events: pd.DataFrame | None = None,
    enable_katz: bool = True,
    source_col: str = "from",
    target_col: str = "to",
) -> pd.DataFrame:
    """Build leakage-safe optional features from training-only inputs."""
    community_assignments = community_assignments if community_assignments is not None else pd.DataFrame()
    posts_df = posts_df if posts_df is not None else pd.DataFrame()
    train_events = train_events if train_events is not None else pd.DataFrame()

    lookup = _community_lookup(community_assignments)
    community_pair_counts = _community_pair_counts(graph, lookup)
    pair_counts, node_counts, recency_days = _train_event_stats(train_events)
    node_submolts = _node_submolts_from_train_posts(posts_df, train_events)

    rows = []
    for source, target in zip(candidates_df[source_col], candidates_df[target_col]):
        source_key = str(source)
        target_key = str(target)
        source_community = lookup.get(source_key)
        target_community = lookup.get(target_key)
        community_pair = (
            tuple(sorted((source_community, target_community)))
            if source_community is not None and target_community is not None
            else None
        )
        source_submolts = node_submolts.get(source_key, set())
        target_submolts = node_submolts.get(target_key, set())
        rows.append(
            {
                source_col: source,
                target_col: target,
                "truncated_katz": (
                    _truncated_katz_score(graph, source, target) if enable_katz else 0.0
                ),
                "same_primary_community": int(
                    source_community is not None
                    and target_community is not None
                    and source_community == target_community
                ),
                "community_pair_frequency": (
                    community_pair_counts.get(community_pair, 0) if community_pair else 0
                ),
                "pair_train_event_count": pair_counts.get(normalize_pair(source_key, target_key), 0),
                "source_train_event_count": node_counts.get(source_key, 0),
                "target_train_event_count": node_counts.get(target_key, 0),
                "source_recency_days": recency_days.get(source_key, 0.0),
                "target_recency_days": recency_days.get(target_key, 0.0),
                "submolt_overlap": len(source_submolts & target_submolts),
            }
        )
    return pd.DataFrame(rows)


def _mean_normalized_score(features: pd.DataFrame, columns: list[str]) -> np.ndarray:
    if features.empty:
        return np.array([], dtype=float)
    values = features[columns].to_numpy(dtype=float)
    if values.size == 0:
        return np.zeros(len(features), dtype=float)
    max_values = np.nanmax(np.abs(values), axis=0)
    max_values[max_values == 0] = 1.0
    normalized = values / max_values
    return np.nan_to_num(normalized.mean(axis=1))


def _advanced_score(features: pd.DataFrame) -> np.ndarray:
    return _mean_normalized_score(features, ADVANCED_FEATURE_COLUMNS)


def _labeled_advanced_features(
    graph: nx.Graph,
    edges: pd.DataFrame,
    label: int,
    context: AnalysisContext,
    *,
    include_structural: bool,
    enable_katz: bool,
) -> pd.DataFrame:
    advanced = build_advanced_features(
        graph,
        edges,
        community_assignments=context.community_assignments,
        posts_df=context.posts_df,
        train_events=context.train_events,
        enable_katz=enable_katz,
    )
    if include_structural:
        structural = compute.compute_link_prediction_features(graph, edges)
        result = structural.merge(advanced, on=["from", "to"], how="left")
    else:
        result = advanced.copy()
    result[ADVANCED_FEATURE_COLUMNS] = result[ADVANCED_FEATURE_COLUMNS].fillna(0.0)
    result["label"] = label
    return result


def _train_graph_community_assignments(graph: nx.Graph) -> pd.DataFrame:
    if graph.number_of_nodes() == 0:
        return pd.DataFrame({"node_id": []})
    try:
        communities = compute.detect_communities(graph, method=compute.PRIMARY_COMMUNITY_METHOD)
        return compute.community_assignments(graph, {compute.PRIMARY_COMMUNITY_METHOD: communities})
    except ImportError:
        communities = compute.detect_communities(graph, method="louvain")
        return compute.community_assignments(graph, {"louvain": communities})


def _empty_artifacts(status: str, output_dir: Path, runtime: float) -> dict[str, Any]:
    summary = {
        "module": MODULE_NAME,
        "status": status,
        "runtime_seconds": runtime,
        "train_only_features": True,
        "evaluation_rows": 0,
    }
    metrics = empty_metrics(["model", "roc_auc", "precision_at_k", "recall_at_k", "map"])
    extras = {
        "feature_importance.csv": pd.DataFrame({"feature": ADVANCED_FEATURE_COLUMNS, "importance": [0.0] * len(ADVANCED_FEATURE_COLUMNS)}),
        "ablation_metrics.csv": metrics.copy(),
    }
    return write_module_outputs(output_dir, summary, metrics, extras)


def run(context: AnalysisContext, output_dir: Path) -> dict[str, Any]:
    start = time.perf_counter()
    if context.train_edges.empty or context.test_edges.empty:
        return _empty_artifacts("missing_temporal_edges", output_dir, time.perf_counter() - start)
    graph = compute.build_train_graph(context.train_edges)
    if graph.number_of_nodes() == 0:
        return _empty_artifacts("no_train_graph", output_dir, time.perf_counter() - start)

    feature_context = replace(
        context,
        social_graph=graph,
        community_assignments=_train_graph_community_assignments(graph),
    )

    train_positive_cap = _env_int("SNA_ADVANCED_LP_MAX_TRAIN_POSITIVES", DEFAULT_MAX_TRAIN_POSITIVES)
    test_positive_cap = _env_int("SNA_ADVANCED_LP_MAX_TEST_POSITIVES", DEFAULT_MAX_TEST_POSITIVES)
    fast_mode = _env_bool("SNA_ADVANCED_LP_FAST", DEFAULT_FAST_MODE)
    include_structural = not fast_mode
    enable_katz = not fast_mode
    train_positive_edges, train_capped = _cap_edges(
        context.train_edges,
        train_positive_cap,
        seed=context.seed,
    )
    test_positive_edges, test_capped = _cap_edges(
        context.test_edges,
        test_positive_cap,
        seed=context.seed + 1,
    )

    train_excluded = {
        normalize_pair(source, target)
        for source, target in zip(context.train_edges["from"], context.train_edges["to"])
    }
    test_excluded = set(train_excluded)
    test_excluded.update(
        normalize_pair(source, target)
        for source, target in zip(context.test_edges["from"], context.test_edges["to"])
    )

    train_negatives = link_prediction._sample_mixed_negative_edges(
        graph,
        len(train_positive_edges),
        train_excluded,
        seed=context.seed,
    )
    test_negatives = link_prediction._sample_mixed_negative_edges(
        graph,
        len(test_positive_edges),
        test_excluded,
        seed=context.seed + 1,
    )

    if train_negatives.empty or test_negatives.empty:
        return _empty_artifacts("insufficient_negative_edges", output_dir, time.perf_counter() - start)

    labeled_train = pd.concat(
        [
            _labeled_advanced_features(
                graph,
                train_positive_edges,
                1,
                feature_context,
                include_structural=include_structural,
                enable_katz=enable_katz,
            ),
            _labeled_advanced_features(
                graph,
                train_negatives,
                0,
                feature_context,
                include_structural=include_structural,
                enable_katz=enable_katz,
            ),
        ],
        ignore_index=True,
    )
    labeled_test = pd.concat(
        [
            _labeled_advanced_features(
                graph,
                test_positive_edges,
                1,
                feature_context,
                include_structural=include_structural,
                enable_katz=enable_katz,
            ),
            _labeled_advanced_features(
                graph,
                test_negatives,
                0,
                feature_context,
                include_structural=include_structural,
                enable_katz=enable_katz,
            ),
        ],
        ignore_index=True,
    )

    y_true = labeled_test["label"].to_numpy(dtype=int)
    advanced_scores = _advanced_score(labeled_test)
    advanced_metrics = link_prediction.evaluate_link_prediction(y_true, advanced_scores)
    rows = [{"model": "Advanced Heuristic", **advanced_metrics}]
    if include_structural:
        baseline_rows = link_prediction.evaluate_baseline_metrics(labeled_test)
        rows = baseline_rows.to_dict("records") + rows

    feature_importance = pd.DataFrame(
        {"feature": ADVANCED_FEATURE_COLUMNS, "importance": [1.0 / len(ADVANCED_FEATURE_COLUMNS)] * len(ADVANCED_FEATURE_COLUMNS)}
    )
    model_status = "heuristic_only"
    model_metrics = advanced_metrics

    model_features = (
        link_prediction.FEATURE_COLUMNS + ADVANCED_FEATURE_COLUMNS
        if include_structural
        else ADVANCED_FEATURE_COLUMNS
    )
    if (
        not context.skip_xgboost
        and link_prediction.xgb is not None
        and labeled_train["label"].nunique() == 2
        and labeled_test["label"].nunique() == 2
    ):
        model = link_prediction.xgb.XGBClassifier(
            objective="binary:logistic",
            random_state=context.seed,
            eval_metric="logloss",
        )
        model.fit(labeled_train[model_features], labeled_train["label"])
        model_scores = model.predict_proba(labeled_test[model_features])[:, 1]
        model_metrics = link_prediction.evaluate_link_prediction(y_true, model_scores)
        rows.append({"model": "Advanced XGBoost", **model_metrics})
        feature_importance = pd.DataFrame(
            {
                "feature": model_features,
                "importance": [float(value) for value in model.feature_importances_],
            }
        )
        model_status = "advanced_xgboost"

    ablation_rows = [{"feature_set": "advanced_only", **advanced_metrics}]
    if include_structural:
        structural_score = _mean_normalized_score(labeled_test, link_prediction.FEATURE_COLUMNS)
        combined_score = _mean_normalized_score(
            labeled_test,
            link_prediction.FEATURE_COLUMNS + ADVANCED_FEATURE_COLUMNS,
        )
        ablation_rows = [
            {
                "feature_set": "structural_only",
                **link_prediction.evaluate_link_prediction(y_true, structural_score),
            },
            *ablation_rows,
            {
                "feature_set": "structural_plus_advanced_heuristic",
                **link_prediction.evaluate_link_prediction(y_true, combined_score),
            },
        ]
    ablation_rows.append({"feature_set": model_status, **model_metrics})
    ablation_metrics = pd.DataFrame(ablation_rows)
    metrics = pd.DataFrame(rows)
    summary = {
        "module": MODULE_NAME,
        "status": "ready",
        "model_status": model_status,
        "runtime_seconds": time.perf_counter() - start,
        "train_only_features": True,
        "fast_mode": bool(fast_mode),
        "structural_baselines": bool(include_structural),
        "truncated_katz_enabled": bool(enable_katz),
        "capped": bool(train_capped or test_capped),
        "original_train_positive_edges": int(len(context.train_edges)),
        "original_test_positive_edges": int(len(context.test_edges)),
        "train_positive_edges": int(len(train_positive_edges)),
        "test_positive_edges": int(len(test_positive_edges)),
        "train_positive_cap": int(train_positive_cap),
        "test_positive_cap": int(test_positive_cap),
        "train_rows": int(len(labeled_train)),
        "evaluation_rows": int(len(labeled_test)),
        "advanced_feature_count": len(ADVANCED_FEATURE_COLUMNS),
        "model_feature_count": len(model_features),
    }
    return write_module_outputs(
        output_dir,
        summary,
        metrics,
        {
            "feature_importance.csv": feature_importance,
            "ablation_metrics.csv": ablation_metrics,
        },
    )
