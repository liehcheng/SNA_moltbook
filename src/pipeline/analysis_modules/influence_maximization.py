"""Approximate influence maximization for optional reporting artifacts."""

from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path
from typing import Iterable

import networkx as nx
import pandas as pd

from .common import (
    AnalysisContext,
    empty_metrics,
    first_available_community_column,
    top_degree_subgraph,
    write_module_outputs,
)


MODULE_NAME = "influence_maximization"
DEFAULT_FAST_MODE = True
DEFAULT_NODE_CAP = 2000
DEFAULT_SEED_COUNT = 5
DEFAULT_SIMULATIONS = 5
DEFAULT_CANDIDATE_POOL = 40


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value else default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"", "0", "false", "no", "off"}


def _edge_probability(weight: float, base_probability: float = 0.05) -> float:
    return min(0.5, base_probability * max(math.log1p(weight), 1.0))


def _simulate_independent_cascade(
    graph: nx.Graph,
    seeds: Iterable[object],
    rng: random.Random,
) -> int:
    active = set(seeds)
    frontier = list(active)
    while frontier:
        source = frontier.pop()
        for target, edge_data in graph[source].items():
            if target in active:
                continue
            probability = _edge_probability(float(edge_data.get("interactions", 1.0)))
            if rng.random() <= probability:
                active.add(target)
                frontier.append(target)
    return len(active)


def _simulate_linear_threshold(
    graph: nx.Graph,
    seeds: Iterable[object],
    rng: random.Random,
) -> int:
    active = set(seeds)
    thresholds = {node: rng.random() for node in graph.nodes}
    total_incident_weight = {
        node: sum(float(data.get("interactions", 1.0)) for _, _, data in graph.edges(node, data=True)) or 1.0
        for node in graph.nodes
    }
    changed = True
    while changed:
        changed = False
        for node in graph.nodes:
            if node in active:
                continue
            influence = sum(
                float(graph[node][neighbor].get("interactions", 1.0))
                for neighbor in graph.neighbors(node)
                if neighbor in active
            ) / total_incident_weight[node]
            if influence >= thresholds[node]:
                active.add(node)
                changed = True
    return len(active)


def _estimate_spread(
    graph: nx.Graph,
    seeds: list[object],
    cascade_model: str,
    simulations: int,
    seed: int,
) -> float:
    if graph.number_of_nodes() == 0:
        return 0.0
    values = []
    for idx in range(max(simulations, 1)):
        rng = random.Random(seed + idx)
        if cascade_model == "linear_threshold":
            values.append(_simulate_linear_threshold(graph, seeds, rng))
        else:
            values.append(_simulate_independent_cascade(graph, seeds, rng))
    return float(sum(values) / len(values))


def _candidate_pool(graph: nx.Graph, pool_size: int) -> list[object]:
    if graph.number_of_nodes() == 0:
        return []
    pagerank = nx.pagerank(graph, weight="interactions")
    ranked = sorted(
        graph.nodes,
        key=lambda node: (-pagerank.get(node, 0.0), -graph.degree(node), str(node)),
    )
    return ranked[: min(pool_size, len(ranked))]


def _greedy_seeds(
    graph: nx.Graph,
    candidates: list[object],
    cascade_model: str,
    seed_count: int,
    simulations: int,
    seed: int,
) -> tuple[list[object], float]:
    selected: list[object] = []
    remaining = list(candidates)
    current_spread = 0.0
    for _ in range(min(seed_count, len(remaining))):
        best_node = None
        best_spread = -1.0
        for node in remaining:
            spread = _estimate_spread(
                graph,
                selected + [node],
                cascade_model,
                simulations=simulations,
                seed=seed,
            )
            if spread > best_spread or (spread == best_spread and str(node) < str(best_node)):
                best_node = node
                best_spread = spread
        if best_node is None:
            break
        selected.append(best_node)
        remaining.remove(best_node)
        current_spread = best_spread
    return selected, float(current_spread)


def _community_aware_seeds(context: AnalysisContext, graph: nx.Graph, seed_count: int) -> list[object]:
    assignments = context.community_assignments
    if assignments.empty or "node_id" not in assignments.columns:
        return _candidate_pool(graph, seed_count)
    community_col = first_available_community_column(assignments)
    if community_col is None:
        return _candidate_pool(graph, seed_count)
    pagerank = nx.pagerank(graph, weight="interactions")
    candidates = assignments[assignments["node_id"].isin(graph.nodes)].copy()
    if candidates.empty:
        return _candidate_pool(graph, seed_count)
    candidates["pagerank"] = candidates["node_id"].map(pagerank).fillna(0.0)
    candidates["degree"] = candidates["node_id"].map(dict(graph.degree())).fillna(0)
    ranked = (
        candidates.sort_values([community_col, "pagerank", "degree", "node_id"], ascending=[True, False, False, True])
        .groupby(community_col, dropna=True)
        .head(1)
        .sort_values(["pagerank", "degree", "node_id"], ascending=[False, False, True])
    )
    return ranked["node_id"].head(seed_count).tolist()


def _seed_rows(model: str, seeds: list[object], spread: float) -> list[dict[str, object]]:
    return [
        {"model": model, "rank": rank, "node_id": node, "estimated_spread": spread}
        for rank, node in enumerate(seeds, start=1)
    ]


def _empty_artifacts(status: str, output_dir: Path, runtime: float) -> dict[str, object]:
    summary = {"module": MODULE_NAME, "status": status, "runtime_seconds": runtime, "node_count": 0}
    metrics = empty_metrics(["model", "cascade_model", "estimated_spread", "seed_count"])
    return write_module_outputs(
        output_dir,
        summary,
        metrics,
        {
            "seed_sets.csv": empty_metrics(["model", "rank", "node_id", "estimated_spread"]),
            "baseline_seed_comparison.csv": metrics.copy(),
        },
    )


def run(context: AnalysisContext, output_dir: Path) -> dict[str, object]:
    start = time.perf_counter()
    graph = context.social_graph
    if graph.number_of_nodes() == 0:
        return _empty_artifacts("no_graph", output_dir, time.perf_counter() - start)

    fast_mode = _env_bool("SNA_INFLUENCE_FAST", DEFAULT_FAST_MODE)
    node_cap = _env_int("SNA_INFLUENCE_NODE_CAP", DEFAULT_NODE_CAP)
    seed_count = _env_int("SNA_INFLUENCE_SEED_COUNT", DEFAULT_SEED_COUNT)
    simulations = _env_int("SNA_INFLUENCE_SIMULATIONS", DEFAULT_SIMULATIONS)
    pool_size = _env_int("SNA_INFLUENCE_CANDIDATE_POOL", DEFAULT_CANDIDATE_POOL)
    subgraph, capped = top_degree_subgraph(graph, node_cap)
    candidates = _candidate_pool(subgraph, pool_size)

    degree_seeds = [
        node for node, _ in sorted(subgraph.degree, key=lambda item: (-item[1], str(item[0])))[:seed_count]
    ]
    pagerank_seeds = candidates[:seed_count]
    community_seeds = _community_aware_seeds(context, subgraph, seed_count)

    comparison_rows = []
    seed_rows = []
    baseline_sets = {
        "Degree": degree_seeds,
        "PageRank": pagerank_seeds,
        "Community Aware": community_seeds,
    }
    for model, seeds in baseline_sets.items():
        for cascade_model in ["independent_cascade", "linear_threshold"]:
            spread = _estimate_spread(subgraph, seeds, cascade_model, simulations, context.seed)
            comparison_rows.append(
                {
                    "model": model,
                    "cascade_model": cascade_model,
                    "estimated_spread": spread,
                    "seed_count": len(seeds),
                }
            )
        seed_rows.extend(_seed_rows(model, seeds, comparison_rows[-2]["estimated_spread"]))

    greedy_cascade_models = ["independent_cascade"] if fast_mode else ["independent_cascade", "linear_threshold"]
    for cascade_model in greedy_cascade_models:
        seeds, spread = _greedy_seeds(
            subgraph,
            candidates,
            cascade_model,
            seed_count,
            simulations,
            context.seed,
        )
        model = f"Greedy {cascade_model.replace('_', ' ').title()}"
        comparison_rows.append(
            {
                "model": model,
                "cascade_model": cascade_model,
                "estimated_spread": spread,
                "seed_count": len(seeds),
            }
        )
        seed_rows.extend(_seed_rows(model, seeds, spread))

    metrics = pd.DataFrame(comparison_rows)
    seed_sets = pd.DataFrame(seed_rows)
    summary = {
        "module": MODULE_NAME,
        "status": "ready",
        "runtime_seconds": time.perf_counter() - start,
        "node_count": int(subgraph.number_of_nodes()),
        "edge_count": int(subgraph.number_of_edges()),
        "capped": bool(capped),
        "node_cap": int(node_cap),
        "candidate_pool": int(len(candidates)),
        "seed_count": int(seed_count),
        "simulations": int(simulations),
        "fast_mode": bool(fast_mode),
        "greedy_cascade_models": ",".join(greedy_cascade_models),
    }
    return write_module_outputs(
        output_dir,
        summary,
        metrics,
        {
            "seed_sets.csv": seed_sets,
            "baseline_seed_comparison.csv": metrics,
        },
    )
