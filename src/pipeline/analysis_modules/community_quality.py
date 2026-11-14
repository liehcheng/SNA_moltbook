"""Community quality diagnostics for optional reporting artifacts."""

from __future__ import annotations

import os
import time
from pathlib import Path

import networkx as nx
import pandas as pd

from .. import compute
from .common import (
    AnalysisContext,
    empty_metrics,
    first_available_community_column,
    write_module_outputs,
)


MODULE_NAME = "community_quality"


def _resolution_values() -> list[float]:
    value = os.getenv("SNA_COMMUNITY_RESOLUTIONS", "0.5,0.75,1.0,1.25,1.5")
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def _communities_from_assignments(assignments: pd.DataFrame) -> list[set[object]]:
    if assignments.empty or "node_id" not in assignments.columns:
        return []
    community_col = first_available_community_column(assignments)
    if community_col is None:
        return []
    communities = []
    for _, group in assignments.dropna(subset=[community_col]).groupby(community_col):
        communities.append(set(group["node_id"]))
    return sorted(communities, key=lambda community: (-len(community), ",".join(sorted(map(str, community)))))


def _community_quality_rows(
    graph: nx.Graph,
    communities: list[set[object]],
) -> list[dict[str, object]]:
    rows = []
    total_volume = sum(dict(graph.degree()).values())
    node_count = graph.number_of_nodes()
    for community_id, community in enumerate(communities, start=1):
        size = len(community)
        internal_edges = 0
        external_edges = 0
        boundary_nodes = set()
        volume = 0
        for node in community:
            if not graph.has_node(node):
                continue
            volume += graph.degree(node)
            for neighbor in graph.neighbors(node):
                if neighbor in community:
                    internal_edges += 1
                else:
                    external_edges += 1
                    boundary_nodes.add(node)
        internal_edges //= 2
        denominator = min(volume, max(total_volume - volume, 0))
        possible_cut_edges = size * max(node_count - size, 0)
        rows.append(
            {
                "community": community_id,
                "size": int(size),
                "internal_edges": int(internal_edges),
                "external_edges": int(external_edges),
                "conductance": float(external_edges / denominator) if denominator else 0.0,
                "cut_ratio": float(external_edges / possible_cut_edges) if possible_cut_edges else 0.0,
                "expansion": float(external_edges / size) if size else 0.0,
                "boundary_node_ratio": float(len(boundary_nodes) / size) if size else 0.0,
            }
        )
    return rows


def _resolution_sweep(graph: nx.Graph) -> pd.DataFrame:
    rows = []
    if graph.number_of_nodes() == 0:
        return empty_metrics(
            [
                "method",
                "resolution",
                "community_count",
                "modularity",
                "coverage",
                "performance",
                "largest_community_size",
                "singleton_communities",
                "median_community_size",
                "runtime_seconds",
            ]
        )
    for method in ["leiden", "louvain"]:
        for resolution in _resolution_values():
            start = time.perf_counter()
            communities = compute.detect_communities(
                graph,
                method=method,
                resolution=resolution,
            )
            values = compute.community_metrics(graph, communities)
            rows.append(
                {
                    "method": method,
                    "resolution": resolution,
                    **values,
                    "runtime_seconds": time.perf_counter() - start,
                }
            )
    return pd.DataFrame(rows)


def _empty_artifacts(status: str, output_dir: Path, runtime: float) -> dict[str, object]:
    summary = {"module": MODULE_NAME, "status": status, "runtime_seconds": runtime, "community_count": 0}
    metrics = empty_metrics(["metric", "value"])
    return write_module_outputs(
        output_dir,
        summary,
        metrics,
        {
            "community_quality.csv": empty_metrics(
                [
                    "community",
                    "size",
                    "internal_edges",
                    "external_edges",
                    "conductance",
                    "cut_ratio",
                    "expansion",
                    "boundary_node_ratio",
                ]
            ),
            "resolution_sweep.csv": _resolution_sweep(nx.Graph()),
        },
    )


def run(context: AnalysisContext, output_dir: Path) -> dict[str, object]:
    start = time.perf_counter()
    graph = context.social_graph
    if graph.number_of_nodes() == 0:
        return _empty_artifacts("no_graph", output_dir, time.perf_counter() - start)

    communities = _communities_from_assignments(context.community_assignments)
    if not communities:
        communities = compute.detect_communities(graph, method=compute.PRIMARY_COMMUNITY_METHOD)

    quality = pd.DataFrame(_community_quality_rows(graph, communities))
    sweep = _resolution_sweep(graph)
    metrics = pd.DataFrame(
        [
            {
                "metric": "mean_conductance",
                "value": float(quality["conductance"].mean()) if not quality.empty else 0.0,
            },
            {
                "metric": "mean_boundary_node_ratio",
                "value": float(quality["boundary_node_ratio"].mean()) if not quality.empty else 0.0,
            },
            {
                "metric": "community_count",
                "value": float(len(communities)),
            },
        ]
    )
    summary = {
        "module": MODULE_NAME,
        "status": "ready",
        "runtime_seconds": time.perf_counter() - start,
        "community_count": int(len(communities)),
        "graph_nodes": int(graph.number_of_nodes()),
        "graph_edges": int(graph.number_of_edges()),
        "resolution_values": ",".join(str(value) for value in _resolution_values()),
    }
    return write_module_outputs(
        output_dir,
        summary,
        metrics,
        {
            "community_quality.csv": quality,
            "resolution_sweep.csv": sweep,
        },
    )
