"""Shared types and helpers for optional analysis modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd

from .. import export


def _empty_edges() -> pd.DataFrame:
    return pd.DataFrame({"from": [], "to": [], "interactions": []})


def _empty_events() -> pd.DataFrame:
    return pd.DataFrame({"source": [], "target": [], "timestamp": [], "post_id": []})


@dataclass
class AnalysisContext:
    """In-memory inputs shared by optional analysis modules."""

    social_graph: nx.Graph
    train_edges: pd.DataFrame = field(default_factory=_empty_edges)
    test_edges: pd.DataFrame = field(default_factory=_empty_edges)
    train_events: pd.DataFrame = field(default_factory=_empty_events)
    events_df: pd.DataFrame = field(default_factory=_empty_events)
    posts_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    community_assignments: pd.DataFrame = field(default_factory=pd.DataFrame)
    nodes_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    community_metrics: dict[str, Any] = field(default_factory=dict)
    sample_mode: bool = False
    skip_xgboost: bool = False
    seed: int = 42


def write_module_outputs(
    output_dir: Path,
    summary: dict[str, Any],
    metrics: pd.DataFrame,
    extra_tables: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Write the standard optional-module artifact bundle."""
    output_dir.mkdir(parents=True, exist_ok=True)
    export.export_temporal_summary(output_dir, summary, filename="summary.json")
    export.export_edge_split(output_dir, metrics, filename="metrics.csv")
    for filename, table in (extra_tables or {}).items():
        export.export_edge_split(output_dir, table, filename=filename)
    return summary


def empty_metrics(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame({column: [] for column in columns})


def normalize_pair(source: object, target: object) -> tuple[str, str]:
    source_text = str(source)
    target_text = str(target)
    if source_text > target_text:
        return target_text, source_text
    return source_text, target_text


def top_degree_subgraph(graph: nx.Graph, node_cap: int) -> tuple[nx.Graph, bool]:
    """Return a degree-ranked induced subgraph when a cap is needed."""
    if node_cap <= 0 or graph.number_of_nodes() <= node_cap:
        return graph.copy(), False
    ranked_nodes = sorted(
        graph.degree,
        key=lambda item: (-item[1], str(item[0])),
    )[:node_cap]
    nodes = [node for node, _ in ranked_nodes]
    return graph.subgraph(nodes).copy(), True


def first_available_community_column(assignments: pd.DataFrame) -> str | None:
    preferred = ["community_leiden", "community_louvain", "community_label_propagation"]
    for column in preferred:
        if column in assignments.columns:
            return column
    for column in assignments.columns:
        if column.startswith("community_"):
            return column
    return None
