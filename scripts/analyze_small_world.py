"""Estimate whether the Moltbook social graph has small-world structure."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

# NetworkX 2.x imports deprecated NumPy aliases that were removed in NumPy 2.x.
import numpy as np

if not hasattr(np, "float_"):
    np.float_ = np.float64  # type: ignore[attr-defined]
if not hasattr(np, "complex_"):
    np.complex_ = np.complex128  # type: ignore[attr-defined]

import networkx as nx
import pandas as pd


def _standard_error(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance / len(values))


def estimate_average_clustering(
    graph: nx.Graph,
    samples: int,
    seed: int,
) -> dict[str, float | int | str]:
    """Compute exact or sampled average local clustering."""
    nodes = list(graph.nodes())
    if not nodes:
        return {
            "average_clustering": 0.0,
            "clustering_standard_error": 0.0,
            "clustering_samples": 0,
            "clustering_method": "empty_graph",
        }

    if samples <= 0 or samples >= len(nodes):
        value = nx.average_clustering(graph)
        return {
            "average_clustering": float(value),
            "clustering_standard_error": 0.0,
            "clustering_samples": len(nodes),
            "clustering_method": "exact",
        }

    rng = random.Random(seed)
    sampled_nodes = rng.sample(nodes, samples)
    coefficients = list(nx.clustering(graph, nodes=sampled_nodes).values())
    return {
        "average_clustering": float(sum(coefficients) / len(coefficients)),
        "clustering_standard_error": float(_standard_error(coefficients)),
        "clustering_samples": len(coefficients),
        "clustering_method": "sampled_nodes",
    }


def sample_average_shortest_path_length(
    graph: nx.Graph,
    samples: int,
    seed: int,
) -> tuple[float, float, int]:
    """Estimate characteristic path length by BFS from sampled source nodes."""
    nodes = list(graph.nodes())
    if not nodes:
        return 0.0, 0.0, 0

    rng = random.Random(seed)
    sources = nodes if samples <= 0 or len(nodes) <= samples else rng.sample(nodes, samples)

    total_distance = 0
    total_pairs = 0
    source_means: list[float] = []
    for source in sources:
        lengths = nx.single_source_shortest_path_length(graph, source)
        distances = [distance for target, distance in lengths.items() if target != source]
        total_distance += sum(distances)
        total_pairs += len(distances)
        source_means.append(sum(distances) / len(distances))

    mean = total_distance / total_pairs if total_pairs else 0.0
    if len(source_means) < 2:
        return mean, 0.0, len(sources)

    return mean, _standard_error(source_means), len(sources)


def largest_component(graph: nx.Graph) -> nx.Graph:
    """Return the largest connected component as a copied graph."""
    components = nx.connected_components(graph)
    largest_nodes = max(components, key=len)
    return graph.subgraph(largest_nodes).copy()


def _small_world_sigma(
    observed_clustering: float,
    observed_path: float,
    null_clustering: float,
    null_path: float,
) -> float:
    if not null_clustering or not null_path or not observed_path:
        return math.inf
    return (observed_clustering / null_clustering) / (observed_path / null_path)


def _course_model_graphs(graph: nx.Graph, seed: int) -> dict[str, tuple[str, nx.Graph, dict[str, Any]]]:
    """Generate the three course network models at a comparable scale."""
    node_count = graph.number_of_nodes()
    edge_count = graph.number_of_edges()
    if node_count == 0:
        return {}

    average_degree = (2 * edge_count / node_count) if node_count else 0.0
    ba_m = max(1, min(int(round(average_degree / 2)), node_count - 1))
    ws_k = max(2, int(round(average_degree)))
    if ws_k % 2:
        ws_k += 1
    ws_k = min(ws_k, node_count - 1)
    if ws_k % 2 and ws_k > 1:
        ws_k -= 1

    return {
        "random_graph_model": (
            "Erdos-Renyi random graph",
            nx.gnm_random_graph(node_count, edge_count, seed=seed),
            {"target_nodes": node_count, "target_edges": edge_count},
        ),
        "preferential_attachment_model": (
            "Barabasi-Albert preferential attachment",
            nx.barabasi_albert_graph(node_count, ba_m, seed=seed + 1)
            if node_count > ba_m
            else nx.Graph(),
            {"m": ba_m},
        ),
        "small_world_model": (
            "Watts-Strogatz small-world",
            nx.watts_strogatz_graph(node_count, ws_k, 0.1, seed=seed + 2)
            if node_count > ws_k and ws_k >= 2
            else nx.Graph(),
            {"k": ws_k, "rewiring_probability": 0.1},
        ),
    }


def _evaluate_model_graph(
    graph: nx.Graph,
    model_type: str,
    parameters: dict[str, Any],
    path_samples: int,
    clustering_samples: int,
    seed: int,
) -> dict[str, Any]:
    """Compute small-world metrics for one generated model graph."""
    if graph.number_of_nodes() == 0:
        return {
            "model_type": model_type,
            **parameters,
            "largest_component_nodes": 0,
            "largest_component_edges": 0,
            "average_clustering": 0.0,
            "clustering_standard_error": 0.0,
            "clustering_samples": 0,
            "clustering_method": "empty_graph",
            "transitivity": 0.0,
            "sample_average_shortest_path_length": 0.0,
            "sample_average_shortest_path_standard_error": 0.0,
            "path_samples": 0,
        }

    component = largest_component(graph)
    clustering_result = estimate_average_clustering(
        component,
        samples=clustering_samples,
        seed=seed,
    )
    path, path_se, actual_path_samples = sample_average_shortest_path_length(
        component,
        samples=path_samples,
        seed=seed,
    )
    return {
        "model_type": model_type,
        **parameters,
        "largest_component_nodes": component.number_of_nodes(),
        "largest_component_edges": component.number_of_edges(),
        **clustering_result,
        "transitivity": nx.transitivity(component),
        "sample_average_shortest_path_length": path,
        "sample_average_shortest_path_standard_error": path_se,
        "path_samples": actual_path_samples,
    }


def analyze(
    edge_path: Path,
    path_samples: int,
    clustering_samples: int,
    seed: int,
    degree_preserving_swaps: int | None = None,
) -> dict[str, Any]:
    started = time.time()
    edges = pd.read_csv(edge_path, usecols=["from", "to", "interactions"])
    graph = nx.from_pandas_edgelist(
        edges,
        source="from",
        target="to",
        edge_attr="interactions",
        create_using=nx.Graph(),
    )
    graph.remove_edges_from(nx.selfloop_edges(graph))

    component_sizes = sorted((len(component) for component in nx.connected_components(graph)), reverse=True)
    observed = largest_component(graph)
    n = observed.number_of_nodes()
    m = observed.number_of_edges()
    average_degree = (2 * m / n) if n else 0.0
    density = nx.density(observed) if n else 0.0

    clustering_started = time.time()
    observed_clustering_result = estimate_average_clustering(
        observed,
        samples=clustering_samples,
        seed=seed,
    )
    observed_clustering = float(observed_clustering_result["average_clustering"])
    observed_transitivity = nx.transitivity(observed)
    clustering_seconds = time.time() - clustering_started

    path_started = time.time()
    observed_path, observed_path_se, observed_path_samples = sample_average_shortest_path_length(
        observed,
        samples=path_samples,
        seed=seed,
    )
    observed_path_seconds = time.time() - path_started

    course_started = time.time()
    course_models: dict[str, Any] = {}
    course_timings: dict[str, float] = {}
    for index, (key, (model_type, model_graph, parameters)) in enumerate(
        _course_model_graphs(observed, seed).items(),
        start=1,
    ):
        model_started = time.time()
        course_models[key] = _evaluate_model_graph(
            model_graph,
            model_type=model_type,
            parameters=parameters,
            path_samples=path_samples,
            clustering_samples=clustering_samples,
            seed=seed + index,
        )
        course_timings[key] = time.time() - model_started

    sigma_values = {
        f"sigma_vs_{key}": _small_world_sigma(
            observed_clustering,
            observed_path,
            float(model["average_clustering"]),
            float(model["sample_average_shortest_path_length"]),
        )
        for key, model in course_models.items()
    }
    random_sigma = sigma_values.get("sigma_vs_random_graph_model", math.inf)

    return {
        "source": str(edge_path),
        "analysis_parameters": {
            "seed": seed,
            "path_samples": path_samples,
            "clustering_samples": clustering_samples,
            "course_models": [
                "random_graph_model",
                "preferential_attachment_model",
                "small_world_model",
            ],
            "deprecated_degree_preserving_swaps": degree_preserving_swaps,
            "notes": [
                "The graph is treated as undirected and unweighted for small-world metrics.",
                "Path length is estimated on the largest connected component from sampled BFS sources.",
                "Set clustering_samples=0 to compute exact average clustering.",
                "Course model comparisons use Erdos-Renyi, Barabasi-Albert, and Watts-Strogatz graphs at comparable graph scale.",
            ],
        },
        "graph": {
            "nodes": graph.number_of_nodes(),
            "edges": graph.number_of_edges(),
            "components": len(component_sizes),
            "largest_component_nodes": n,
            "largest_component_edges": m,
            "largest_component_share": n / graph.number_of_nodes() if graph.number_of_nodes() else 0.0,
            "average_degree_lcc": average_degree,
            "density_lcc": density,
        },
        "observed": {
            **observed_clustering_result,
            "transitivity": observed_transitivity,
            "sample_average_shortest_path_length": observed_path,
            "sample_average_shortest_path_standard_error": observed_path_se,
            "path_samples": observed_path_samples,
        },
        "course_models": course_models,
        "small_world": {
            **sigma_values,
            "supported": bool(random_sigma > 1),
            "interpretation": (
                "Small-world evidence is strongest when Moltbook has much higher clustering "
                "than the random graph model while retaining short average path lengths. "
                "Preferential attachment and Watts-Strogatz are included as course-model references."
            ),
        },
        "timing_seconds": {
            "total": time.time() - started,
            "observed_clustering": clustering_seconds,
            "observed_path_sampling": observed_path_seconds,
            "course_models_total": time.time() - course_started,
            **course_timings,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--edge-path",
        type=Path,
        default=Path("data/raw/social_graph_train.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/small_world_metrics.json"),
    )
    parser.add_argument("--samples", type=int, default=512, help="BFS source samples for path length.")
    parser.add_argument(
        "--clustering-samples",
        type=int,
        default=4096,
        help="Node samples for average clustering; 0 computes exact average clustering.",
    )
    parser.add_argument(
        "--degree-preserving-swaps",
        type=int,
        default=100_000,
        help="Deprecated; retained for backward CLI compatibility and ignored.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = analyze(
        args.edge_path,
        path_samples=args.samples,
        clustering_samples=args.clustering_samples,
        seed=args.seed,
        degree_preserving_swaps=args.degree_preserving_swaps,
    )
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
