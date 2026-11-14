"""Generative network model comparisons for optional SNA artifacts."""

from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path

import networkx as nx
import pandas as pd

from .common import AnalysisContext, empty_metrics, top_degree_subgraph, write_module_outputs


MODULE_NAME = "generative_models"


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value else default


def _sample_average_shortest_path(graph: nx.Graph, samples: int, seed: int) -> float:
    if graph.number_of_nodes() <= 1:
        return 0.0
    components = list(nx.connected_components(graph))
    if not components:
        return 0.0
    lcc = graph.subgraph(max(components, key=len)).copy()
    nodes = list(lcc.nodes())
    rng = random.Random(seed)
    sampled_nodes = rng.sample(nodes, min(samples, len(nodes)))
    distances = []
    for node in sampled_nodes:
        lengths = nx.single_source_shortest_path_length(lcc, node)
        distances.extend(length for target, length in lengths.items() if target != node)
    return float(sum(distances) / len(distances)) if distances else 0.0


def _degree_distribution(graph: nx.Graph) -> dict[int, float]:
    if graph.number_of_nodes() == 0:
        return {}
    counts: dict[int, int] = {}
    for _, degree in graph.degree():
        counts[int(degree)] = counts.get(int(degree), 0) + 1
    total = graph.number_of_nodes()
    return {degree: count / total for degree, count in counts.items()}


def _distribution_distance(
    observed: dict[int, float],
    generated: dict[int, float],
) -> float:
    degrees = set(observed) | set(generated)
    return float(0.5 * sum(abs(observed.get(degree, 0.0) - generated.get(degree, 0.0)) for degree in degrees))


def _largest_component_ratio(graph: nx.Graph) -> float:
    if graph.number_of_nodes() == 0:
        return 0.0
    largest = max((len(component) for component in nx.connected_components(graph)), default=0)
    return float(largest / graph.number_of_nodes())


def _graph_metrics(
    graph: nx.Graph,
    model: str,
    observed_distribution: dict[int, float],
    path_samples: int,
    seed: int,
) -> dict[str, object]:
    if graph.number_of_nodes() == 0:
        return {
            "model": model,
            "nodes": 0,
            "edges": 0,
            "average_clustering": 0.0,
            "transitivity": 0.0,
            "sample_average_shortest_path": 0.0,
            "assortativity": 0.0,
            "largest_component_ratio": 0.0,
            "degree_distribution_distance": 0.0,
        }
    try:
        assortativity = nx.degree_assortativity_coefficient(graph)
    except Exception:
        assortativity = 0.0
    if math.isnan(float(assortativity)):
        assortativity = 0.0
    distribution = _degree_distribution(graph)
    return {
        "model": model,
        "nodes": int(graph.number_of_nodes()),
        "edges": int(graph.number_of_edges()),
        "average_clustering": float(nx.average_clustering(graph)),
        "transitivity": float(nx.transitivity(graph)),
        "sample_average_shortest_path": _sample_average_shortest_path(graph, path_samples, seed),
        "assortativity": float(assortativity),
        "largest_component_ratio": _largest_component_ratio(graph),
        "degree_distribution_distance": _distribution_distance(observed_distribution, distribution),
    }


def _generate_models(graph: nx.Graph, seed: int) -> dict[str, nx.Graph]:
    node_count = graph.number_of_nodes()
    edge_count = graph.number_of_edges()
    if node_count == 0:
        return {}
    avg_degree = max(int(round((2 * edge_count) / node_count)), 1)
    ba_m = max(1, min(avg_degree // 2, node_count - 1))
    ws_k = max(2, min(avg_degree if avg_degree % 2 == 0 else avg_degree + 1, node_count - 1))
    if ws_k >= node_count:
        ws_k = max(1, node_count - 1)
    models = {
        "erdos_renyi": nx.gnm_random_graph(node_count, edge_count, seed=seed),
        "barabasi_albert": nx.barabasi_albert_graph(node_count, ba_m, seed=seed) if node_count > ba_m else nx.Graph(),
        "watts_strogatz": nx.watts_strogatz_graph(node_count, ws_k, 0.1, seed=seed) if node_count > ws_k else nx.Graph(),
    }
    degree_preserving = nx.convert_node_labels_to_integers(graph.copy())
    if degree_preserving.number_of_edges() > 2:
        swaps = min(_env_int("SNA_GENERATIVE_SWAPS", 10000), degree_preserving.number_of_edges() * 2)
        try:
            nx.double_edge_swap(
                degree_preserving,
                nswap=swaps,
                max_tries=max(swaps * 20, 100),
                seed=seed,
            )
        except nx.NetworkXError:
            pass
    models["degree_preserving"] = degree_preserving
    return models


def _degree_distribution_table(distributions: dict[str, dict[int, float]]) -> pd.DataFrame:
    degrees = sorted({degree for distribution in distributions.values() for degree in distribution})
    records = []
    for degree in degrees:
        record: dict[str, object] = {"degree": degree}
        for model, distribution in distributions.items():
            record[model] = distribution.get(degree, 0.0)
        records.append(record)
    return pd.DataFrame(records)


def _empty_artifacts(status: str, output_dir: Path, runtime: float) -> dict[str, object]:
    summary = {"module": MODULE_NAME, "status": status, "runtime_seconds": runtime, "node_count": 0}
    metrics = empty_metrics(
        [
            "model",
            "nodes",
            "edges",
            "average_clustering",
            "transitivity",
            "sample_average_shortest_path",
            "assortativity",
            "largest_component_ratio",
            "degree_distribution_distance",
        ]
    )
    return write_module_outputs(
        output_dir,
        summary,
        metrics,
        {"model_comparison.csv": metrics.copy(), "degree_distribution_comparison.csv": empty_metrics(["degree"])},
    )


def run(context: AnalysisContext, output_dir: Path) -> dict[str, object]:
    start = time.perf_counter()
    graph = context.social_graph
    if graph.number_of_nodes() == 0:
        return _empty_artifacts("no_graph", output_dir, time.perf_counter() - start)

    node_cap = _env_int("SNA_GENERATIVE_NODE_CAP", 5000)
    path_samples = _env_int("SNA_GENERATIVE_PATH_SAMPLES", 32)
    observed_graph, capped = top_degree_subgraph(graph, node_cap)
    observed_distribution = _degree_distribution(observed_graph)
    generated_models = _generate_models(observed_graph, context.seed)
    distributions = {"observed": observed_distribution}
    rows = [_graph_metrics(observed_graph, "observed", observed_distribution, path_samples, context.seed)]
    for model_name, model_graph in generated_models.items():
        distribution = _degree_distribution(model_graph)
        distributions[model_name] = distribution
        rows.append(
            _graph_metrics(
                model_graph,
                model_name,
                observed_distribution,
                path_samples,
                context.seed,
            )
        )

    metrics = pd.DataFrame(rows)
    distribution_table = _degree_distribution_table(distributions)
    summary = {
        "module": MODULE_NAME,
        "status": "ready",
        "runtime_seconds": time.perf_counter() - start,
        "node_count": int(observed_graph.number_of_nodes()),
        "edge_count": int(observed_graph.number_of_edges()),
        "capped": bool(capped),
        "node_cap": int(node_cap),
        "path_samples": int(path_samples),
    }
    return write_module_outputs(
        output_dir,
        summary,
        metrics,
        {
            "model_comparison.csv": metrics,
            "degree_distribution_comparison.csv": distribution_table,
        },
    )
