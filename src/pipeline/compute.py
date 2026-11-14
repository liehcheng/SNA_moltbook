"""Compute graphs and metrics for the SNA pipeline."""

from __future__ import annotations

from typing import Any
import heapq
import importlib
import random
import time

import pandas as pd
import networkx as nx
from tqdm import tqdm


PRIMARY_COMMUNITY_METHOD = "leiden"
COMMUNITY_METHODS = ("louvain", "leiden", "label_propagation")
COMMUNITY_STABILITY_METHODS = ("louvain", "leiden")
COMMUNITY_STABILITY_SEEDS = (11, 23, 42, 77, 101)
COMMUNITY_PRIMARY_SEED = 42
COMMUNITY_RESOLUTION = 1.0


def build_social_graph(
    social_df: pd.DataFrame,
    source_col: str = "from",
    target_col: str = "to",
    weight_col: str = "interactions",
) -> nx.Graph:
    """Build an undirected weighted social graph from an edge list."""
    graph = nx.Graph()
    print(f"Building social graph with {len(social_df)} edges...")
    for source, target, weight in tqdm(zip(
        social_df[source_col],
        social_df[target_col],
        social_df[weight_col],
    ), total=len(social_df), desc="Adding edges"):
        graph.add_edge(source, target, **{weight_col: weight})
    return graph


def build_reply_graph(
    reply_df: pd.DataFrame,
    source_col: str = "from",
    target_col: str = "to",
    weight_col: str = "replies",
) -> nx.DiGraph:
    """Build a directed weighted reply graph from an edge list."""
    graph = nx.DiGraph()
    print(f"Building reply graph with {len(reply_df)} edges...")
    for source, target, weight in tqdm(zip(
        reply_df[source_col],
        reply_df[target_col],
        reply_df[weight_col],
    ), total=len(reply_df), desc="Adding edges"):
        graph.add_edge(source, target, **{weight_col: weight})
    return graph


def build_train_graph(
    train_edges_df: pd.DataFrame,
    source_col: str = "from",
    target_col: str = "to",
    weight_col: str = "interactions",
) -> nx.Graph:
    """Build an undirected weighted training graph from an edge list."""
    graph = nx.Graph()
    print(f"Building training graph with {len(train_edges_df)} edges...")
    for source, target, weight in tqdm(zip(
        train_edges_df[source_col],
        train_edges_df[target_col],
        train_edges_df[weight_col],
    ), total=len(train_edges_df), desc="Adding edges"):
        graph.add_edge(source, target, **{weight_col: weight})
    return graph


def aggregate_interaction_events_to_edges(
    events_df: pd.DataFrame,
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str = "interactions",
) -> pd.DataFrame:
    """Aggregate timestamped interactions into an undirected weighted edge list."""
    if events_df.empty or source_col not in events_df.columns or target_col not in events_df.columns:
        return pd.DataFrame({"from": [], "to": [], weight_col: []})

    pairs = []
    for source, target in zip(events_df[source_col], events_df[target_col]):
        if pd.isna(source) or pd.isna(target) or source == target:
            continue
        pair = (source, target)
        if str(pair[0]) > str(pair[1]):
            pair = (pair[1], pair[0])
        pairs.append(pair)

    if not pairs:
        return pd.DataFrame({"from": [], "to": [], weight_col: []})

    return (
        pd.DataFrame(pairs, columns=["from", "to"])
        .groupby(["from", "to"], as_index=False)
        .size()
        .rename(columns={"size": weight_col})
    )


def generate_two_hop_candidates(
    graph: nx.Graph,
    max_per_node: int | None = None,
) -> pd.DataFrame:
    """Generate non-edge candidates ranked by shared-neighbor signal."""
    candidates: set[tuple[Any, Any]] = set()
    degrees = dict(graph.degree())

    print("Generating 2-hop link candidates...")
    for node in tqdm(graph.nodes, desc="Scanning nodes"):
        neighbors = set(graph.neighbors(node))
        if not neighbors:
            continue

        two_hop_counts: dict[Any, int] = {}
        for neighbor in neighbors:
            for other in graph.neighbors(neighbor):
                two_hop_counts[other] = two_hop_counts.get(other, 0) + 1

        two_hop_counts.pop(node, None)
        for neighbor in neighbors:
            two_hop_counts.pop(neighbor, None)

        if max_per_node is not None:
            limited = [
                other
                for other, _ in heapq.nsmallest(
                    max_per_node,
                    two_hop_counts.items(),
                    key=lambda item: (
                        -item[1],
                        -degrees.get(item[0], 0),
                        str(item[0]),
                    ),
                )
            ]
        else:
            limited = two_hop_counts

        for other in limited:
            if graph.has_edge(node, other):
                continue
            pair = (node, other)
            if str(pair[0]) > str(pair[1]):
                pair = (pair[1], pair[0])
            candidates.add(pair)

    if not candidates:
        return pd.DataFrame({"from": [], "to": []})

    from_nodes, to_nodes = zip(*sorted(candidates))
    return pd.DataFrame({"from": from_nodes, "to": to_nodes})


def sample_negative_edges(
    graph: nx.Graph,
    num_samples: int,
    seed: int = 42,
) -> pd.DataFrame:
    """Sample non-edges with probability proportional to degree(u)*degree(v)."""
    if num_samples <= 0:
        return pd.DataFrame({"from": [], "to": []})

    nodes = list(graph.nodes)
    if not nodes:
        return pd.DataFrame({"from": [], "to": []})

    degrees = dict(graph.degree())
    weights = [float(degrees.get(node, 0)) for node in nodes]
    total_weight = sum(weights)
    if total_weight == 0:
        weights = None

    rng = random.Random(seed)
    sampled: set[tuple[Any, Any]] = set()
    max_attempts = max(num_samples * 20, 100)
    attempts = 0

    while len(sampled) < num_samples and attempts < max_attempts:
        attempts += 1
        if weights is None:
            source = rng.choice(nodes)
            target = rng.choice(nodes)
        else:
            source = rng.choices(nodes, weights=weights, k=1)[0]
            target = rng.choices(nodes, weights=weights, k=1)[0]

        if source == target or graph.has_edge(source, target):
            continue

        pair = (source, target)
        if pair[0] > pair[1]:
            pair = (pair[1], pair[0])
        sampled.add(pair)

    from_nodes, to_nodes = zip(*sorted(sampled)) if sampled else ([], [])
    return pd.DataFrame({"from": from_nodes, "to": to_nodes})


def compute_social_stats(graph: nx.Graph) -> dict[str, float]:
    """Compute basic statistics for an undirected graph."""
    node_count = graph.number_of_nodes()
    edge_count = graph.number_of_edges()
    avg_degree = 0.0
    if node_count:
        avg_degree = sum(dict(graph.degree()).values()) / node_count
    return {
        "nodes": float(node_count),
        "edges": float(edge_count),
        "average_degree": float(avg_degree),
        "density": float(nx.density(graph)) if node_count else 0.0,
    }


def compute_social_centralities(
    graph: nx.Graph,
    betweenness_k: int = 500,
    seed: int = 42,
    weight_col: str = "interactions",
) -> dict[str, dict[Any, float]]:
    """Compute centrality measures for the social graph."""
    node_count = graph.number_of_nodes()
    k = min(betweenness_k, node_count) if node_count else 0

    if node_count == 0:
        return {"degree": {}, "betweenness": {}, "pagerank": {}}

    pbar = tqdm(total=3, desc="Centrality Measures")

    pbar.set_postfix_str("Degree")
    degree = nx.degree_centrality(graph)
    pbar.update(1)

    pbar.set_postfix_str(f"Betweenness (k={k})")
    betweenness = nx.betweenness_centrality(graph, k=k, seed=seed) if k else {}
    pbar.update(1)

    pbar.set_postfix_str("PageRank")
    pagerank = nx.pagerank(graph, weight=weight_col)
    pbar.update(1)

    pbar.close()
    return {
        "degree": degree,
        "betweenness": betweenness,
        "pagerank": pagerank,
    }


def compute_reply_degrees(graph: nx.DiGraph) -> dict[str, dict[Any, int]]:
    """Compute in/out degree counts for the reply graph."""
    return {
        "in_degree": dict(graph.in_degree()),
        "out_degree": dict(graph.out_degree()),
    }


def _safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _node_feature_cache(graph: nx.Graph) -> dict[str, dict[Any, float | int]]:
    """Compute reusable node-level features once per graph instance."""
    cache = graph.graph.setdefault("_node_feature_cache", {})
    if not cache:
        cache["pagerank"] = nx.pagerank(graph, weight="interactions")
        cache["clustering"] = nx.clustering(graph)
        try:
            cache["core_number"] = nx.core_number(graph)
        except nx.NetworkXError:
            cache["core_number"] = {node: 0 for node in graph.nodes}
    return cache


def compute_link_prediction_features(
    graph: nx.Graph,
    candidates_df: pd.DataFrame,
    source_col: str = "from",
    target_col: str = "to",
) -> pd.DataFrame:
    """Compute link prediction features for candidate edges."""
    pairs = list(zip(candidates_df[source_col], candidates_df[target_col]))
    missing_mask = [
        not graph.has_node(source) or not graph.has_node(target)
        for source, target in pairs
    ]
    common_neighbors = [0] * len(pairs)
    jaccard = [0.0] * len(pairs)
    adamic_adar = [0.0] * len(pairs)
    resource_allocation = [0.0] * len(pairs)
    preferential_attachment = [0.0] * len(pairs)
    salton_index = [0.0] * len(pairs)
    sorensen_index = [0.0] * len(pairs)
    hpi = [0.0] * len(pairs)
    hdi = [0.0] * len(pairs)
    lhn_index = [0.0] * len(pairs)
    source_degree = [0.0] * len(pairs)
    target_degree = [0.0] * len(pairs)
    degree_sum = [0.0] * len(pairs)
    degree_abs_diff = [0.0] * len(pairs)
    source_pagerank = [0.0] * len(pairs)
    target_pagerank = [0.0] * len(pairs)
    pagerank_diff = [0.0] * len(pairs)
    source_clustering = [0.0] * len(pairs)
    target_clustering = [0.0] * len(pairs)
    source_core = [0.0] * len(pairs)
    target_core = [0.0] * len(pairs)

    valid_pairs = [pair for pair, missing in zip(pairs, missing_mask) if not missing]
    valid_indices = [
        index for index, missing in enumerate(missing_mask) if not missing
    ]
    degrees = dict(graph.degree())
    node_features = _node_feature_cache(graph) if valid_pairs else {}

    if valid_pairs:
        print(f"Computing heuristics for {len(valid_pairs)} candidate pairs...")

        valid_common_neighbors = [
            len(list(nx.common_neighbors(graph, source, target)))
            for source, target in tqdm(valid_pairs, desc="Common Neighbors")
        ]

        # Jaccard, Adamic-Adar, and Preferential Attachment use generators, so we wrap the output collection
        valid_jaccard = [
            score for _, _, score in tqdm(nx.jaccard_coefficient(graph, valid_pairs),
                                          total=len(valid_pairs), desc="Jaccard")
        ]
        valid_adamic_adar = [
            score for _, _, score in tqdm(nx.adamic_adar_index(graph, valid_pairs),
                                          total=len(valid_pairs), desc="Adamic-Adar")
        ]
        valid_resource_allocation = [
            score for _, _, score in tqdm(
                nx.resource_allocation_index(graph, valid_pairs),
                total=len(valid_pairs),
                desc="Resource Allocation",
            )
        ]
        valid_preferential = [
            score
            for _, _, score in tqdm(nx.preferential_attachment(graph, valid_pairs),
                                    total=len(valid_pairs), desc="Pref. Attachment")
        ]

        for index, value in zip(valid_indices, valid_common_neighbors):
            common_neighbors[index] = value
        for index, value in zip(valid_indices, valid_jaccard):
            jaccard[index] = value
        for index, value in zip(valid_indices, valid_adamic_adar):
            adamic_adar[index] = value
        for index, value in zip(valid_indices, valid_resource_allocation):
            resource_allocation[index] = value
        for index, value in zip(valid_indices, valid_preferential):
            preferential_attachment[index] = value
        for index, (source, target) in zip(valid_indices, valid_pairs):
            source_deg = float(degrees.get(source, 0))
            target_deg = float(degrees.get(target, 0))
            common = float(common_neighbors[index])
            pr_source = float(node_features["pagerank"].get(source, 0.0))
            pr_target = float(node_features["pagerank"].get(target, 0.0))
            source_degree[index] = source_deg
            target_degree[index] = target_deg
            degree_sum[index] = source_deg + target_deg
            degree_abs_diff[index] = abs(source_deg - target_deg)
            salton_index[index] = _safe_divide(common, (source_deg * target_deg) ** 0.5)
            sorensen_index[index] = _safe_divide(2 * common, source_deg + target_deg)
            hpi[index] = _safe_divide(common, min(source_deg, target_deg))
            hdi[index] = _safe_divide(common, max(source_deg, target_deg))
            lhn_index[index] = _safe_divide(common, source_deg * target_deg)
            source_pagerank[index] = pr_source
            target_pagerank[index] = pr_target
            pagerank_diff[index] = abs(pr_source - pr_target)
            source_clustering[index] = float(node_features["clustering"].get(source, 0.0))
            target_clustering[index] = float(node_features["clustering"].get(target, 0.0))
            source_core[index] = float(node_features["core_number"].get(source, 0))
            target_core[index] = float(node_features["core_number"].get(target, 0))

    return pd.DataFrame(
        {
            source_col: candidates_df[source_col],
            target_col: candidates_df[target_col],
            "common_neighbors": common_neighbors,
            "jaccard": jaccard,
            "adamic_adar": adamic_adar,
            "resource_allocation": resource_allocation,
            "preferential_attachment": preferential_attachment,
            "salton_index": salton_index,
            "sorensen_index": sorensen_index,
            "hpi": hpi,
            "hdi": hdi,
            "lhn_index": lhn_index,
            "source_degree": source_degree,
            "target_degree": target_degree,
            "degree_sum": degree_sum,
            "degree_abs_diff": degree_abs_diff,
            "source_pagerank": source_pagerank,
            "target_pagerank": target_pagerank,
            "pagerank_diff": pagerank_diff,
            "source_clustering": source_clustering,
            "target_clustering": target_clustering,
            "source_core": source_core,
            "target_core": target_core,
        }
    )


def _normalize_communities(communities: list[set[Any]] | Any) -> list[set[Any]]:
    normalized = [set(community) for community in communities if community]
    return sorted(
        normalized,
        key=lambda community: (
            -len(community),
            ",".join(sorted(str(node) for node in community)),
        ),
    )


def _detect_louvain_communities(
    graph: nx.Graph,
    weight_col: str,
    seed: int,
    resolution: float,
) -> list[set[Any]]:
    try:
        communities = nx.community.louvain_communities(
            graph,
            weight=weight_col,
            seed=seed,
            resolution=resolution,
        )
    except TypeError:
        communities = nx.community.louvain_communities(
            graph,
            weight=weight_col,
            seed=seed,
        )
    return _normalize_communities(communities)


def _detect_label_propagation_communities(
    graph: nx.Graph,
    weight_col: str,
    seed: int,
) -> list[set[Any]]:
    try:
        communities = nx.community.asyn_lpa_communities(
            graph,
            weight=weight_col,
            seed=seed,
        )
    except TypeError:
        communities = nx.community.asyn_lpa_communities(graph, seed=seed)
    return _normalize_communities(communities)


def _detect_leiden_communities(
    graph: nx.Graph,
    weight_col: str,
    seed: int,
    resolution: float,
) -> list[set[Any]]:
    try:
        igraph = importlib.import_module("igraph")
        leidenalg = importlib.import_module("leidenalg")
    except ImportError as exc:
        raise ImportError(
            "Leiden community detection requires igraph and leidenalg. "
            "Install project dependencies with `python -m pip install -r requirements.txt`."
        ) from exc

    nodes = list(graph.nodes())
    node_to_index = {node: index for index, node in enumerate(nodes)}
    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    for source, target, data in graph.edges(data=True):
        edges.append((node_to_index[source], node_to_index[target]))
        weights.append(float(data.get(weight_col, 1.0)))

    ig_graph = igraph.Graph(n=len(nodes), edges=edges, directed=False)
    if weights:
        ig_graph.es["weight"] = weights

    partition = leidenalg.find_partition(
        ig_graph,
        leidenalg.RBConfigurationVertexPartition,
        weights="weight" if weights else None,
        seed=seed,
        resolution_parameter=resolution,
    )
    communities = [
        {nodes[index] for index in community}
        for community in partition
    ]
    return _normalize_communities(communities)


def detect_communities(
    graph: nx.Graph,
    method: str = PRIMARY_COMMUNITY_METHOD,
    weight_col: str = "interactions",
    seed: int = COMMUNITY_PRIMARY_SEED,
    resolution: float = COMMUNITY_RESOLUTION,
) -> list[set[Any]]:
    """Detect communities with a named method and normalize community IDs."""
    if graph.number_of_nodes() == 0:
        return []

    method_key = method.lower().replace("-", "_")
    if method_key == "louvain":
        return _detect_louvain_communities(graph, weight_col, seed, resolution)
    if method_key == "leiden":
        return _detect_leiden_communities(graph, weight_col, seed, resolution)
    if method_key in {"label_propagation", "labelprop", "lpa"}:
        return _detect_label_propagation_communities(graph, weight_col, seed)
    raise ValueError(f"Unknown community detection method: {method}")


def compute_louvain_communities(
    graph: nx.Graph,
    weight_col: str = "interactions",
    seed: int = COMMUNITY_PRIMARY_SEED,
) -> list[set[Any]]:
    """Detect Louvain communities for the social graph."""
    pbar = tqdm(total=1, desc="Louvain Communities")
    communities = detect_communities(
        graph,
        method="louvain",
        weight_col=weight_col,
        seed=seed,
    )
    pbar.update(1)
    pbar.close()
    return communities


def detect_community_methods(
    graph: nx.Graph,
    methods: tuple[str, ...] = COMMUNITY_METHODS,
    weight_col: str = "interactions",
    seed: int = COMMUNITY_PRIMARY_SEED,
    resolution: float = COMMUNITY_RESOLUTION,
) -> tuple[dict[str, list[set[Any]]], dict[str, float]]:
    """Run all configured community detection methods and record runtimes."""
    results: dict[str, list[set[Any]]] = {}
    runtimes: dict[str, float] = {}
    for method in methods:
        method_key = method.lower().replace("-", "_")
        start = time.perf_counter()
        print(f"Detecting Communities: {method_key}...")
        results[method_key] = detect_communities(
            graph,
            method=method_key,
            weight_col=weight_col,
            seed=seed,
            resolution=resolution,
        )
        runtimes[method_key] = time.perf_counter() - start
    return results, runtimes


def community_membership_map(communities: list[set[Any]]) -> dict[Any, int]:
    """Map each node to a stable one-based community ID."""
    membership: dict[Any, int] = {}
    for community_id, community in enumerate(communities, start=1):
        for node in community:
            membership[node] = community_id
    return membership


def community_labels_for_nodes(
    nodes: list[Any],
    communities: list[set[Any]],
) -> list[int]:
    membership = community_membership_map(communities)
    return [int(membership.get(node, 0)) for node in nodes]


def community_assignments(
    graph: nx.Graph,
    method_results: dict[str, list[set[Any]]],
) -> pd.DataFrame:
    """Build a node-by-method community assignment table."""
    nodes = sorted(graph.nodes(), key=lambda node: str(node))
    records: dict[str, list[Any]] = {"node_id": nodes}
    for method, communities in sorted(method_results.items()):
        records[f"community_{method}"] = community_labels_for_nodes(nodes, communities)
    return pd.DataFrame(records)


def _community_edge_counts(
    graph: nx.Graph,
    communities: list[set[Any]],
) -> tuple[int, int, int]:
    membership = community_membership_map(communities)
    internal_edges = 0
    external_edges = 0
    for source, target in graph.edges():
        source_community = membership.get(source)
        target_community = membership.get(target)
        if source_community is None or target_community is None:
            continue
        if source_community == target_community:
            internal_edges += 1
        else:
            external_edges += 1
    possible_internal_edges = sum(
        len(community) * (len(community) - 1) // 2
        for community in communities
    )
    return internal_edges, external_edges, possible_internal_edges


def _community_quality_values(
    graph: nx.Graph,
    communities: list[set[Any]],
    weight_col: str = "interactions",
) -> dict[str, float | int]:
    sizes = [len(community) for community in communities]
    internal_edges, external_edges, possible_internal_edges = _community_edge_counts(
        graph,
        communities,
    )
    edge_count = graph.number_of_edges()
    node_count = graph.number_of_nodes()
    total_possible_edges = node_count * (node_count - 1) // 2
    cross_possible_edges = total_possible_edges - possible_internal_edges
    inter_non_edges = cross_possible_edges - external_edges

    modularity = 0.0
    if edge_count and communities:
        modularity = float(nx.community.modularity(graph, communities, weight=weight_col))

    coverage = internal_edges / edge_count if edge_count else 0.0
    performance = (
        (internal_edges + inter_non_edges) / total_possible_edges
        if total_possible_edges
        else 0.0
    )
    median_size = float(pd.Series(sizes).median()) if sizes else 0.0
    return {
        "community_count": len(communities),
        "modularity": modularity,
        "coverage": float(coverage),
        "performance": float(performance),
        "largest_community_size": max(sizes) if sizes else 0,
        "singleton_communities": sum(1 for size in sizes if size == 1),
        "median_community_size": median_size,
    }


def community_method_metrics(
    graph: nx.Graph,
    method_results: dict[str, list[set[Any]]],
    runtimes: dict[str, float],
    primary_method: str = PRIMARY_COMMUNITY_METHOD,
    weight_col: str = "interactions",
) -> pd.DataFrame:
    """Compare community quality metrics across detection methods."""
    rows = []
    for method, communities in sorted(method_results.items()):
        values = _community_quality_values(graph, communities, weight_col=weight_col)
        rows.append(
            {
                "method": method,
                "is_primary": method == primary_method,
                **values,
                "runtime_seconds": float(runtimes.get(method, 0.0)),
            }
        )
    return pd.DataFrame(rows)


def community_stability_metrics(
    graph: nx.Graph,
    methods: tuple[str, ...] = COMMUNITY_STABILITY_METHODS,
    seeds: tuple[int, ...] = COMMUNITY_STABILITY_SEEDS,
    baseline_seed: int = COMMUNITY_PRIMARY_SEED,
    weight_col: str = "interactions",
    resolution: float = COMMUNITY_RESOLUTION,
    cached_results: dict[str, list[set[Any]]] | None = None,
) -> pd.DataFrame:
    """Measure seed stability with ARI/NMI against the baseline seed."""
    try:
        metrics_module = importlib.import_module("sklearn.metrics")
    except ImportError as exc:
        raise ImportError(
            "Community stability metrics require scikit-learn. "
            "Install project dependencies with `python -m pip install -r requirements.txt`."
        ) from exc

    nodes = sorted(graph.nodes(), key=lambda node: str(node))
    rows = []
    cached_results = cached_results or {}
    for method in methods:
        baseline_communities = cached_results.get(method)
        if baseline_communities is None:
            baseline_communities = detect_communities(
                graph,
                method=method,
                weight_col=weight_col,
                seed=baseline_seed,
                resolution=resolution,
            )
        baseline_labels = community_labels_for_nodes(nodes, baseline_communities)
        for seed in seeds:
            start = time.perf_counter()
            if seed == baseline_seed:
                communities = baseline_communities
            else:
                communities = detect_communities(
                    graph,
                    method=method,
                    weight_col=weight_col,
                    seed=seed,
                    resolution=resolution,
                )
            runtime = time.perf_counter() - start
            labels = community_labels_for_nodes(nodes, communities)
            values = _community_quality_values(graph, communities, weight_col=weight_col)
            rows.append(
                {
                    "method": method,
                    "seed": seed,
                    "baseline_seed": baseline_seed,
                    "ari_vs_baseline": float(
                        metrics_module.adjusted_rand_score(baseline_labels, labels)
                    ),
                    "nmi_vs_baseline": float(
                        metrics_module.normalized_mutual_info_score(baseline_labels, labels)
                    ),
                    **values,
                    "runtime_seconds": float(runtime),
                }
            )
    return pd.DataFrame(rows)


def summarize_communities(communities: list[set[Any]]) -> pd.DataFrame:
    """Summarize community sizes in a dataframe."""
    sizes = [len(community) for community in communities]
    return pd.DataFrame({"community": range(1, len(sizes) + 1), "size": sizes})


def community_metrics(
    graph: nx.Graph,
    communities: list[set[Any]],
    weight_col: str = "interactions",
) -> dict[str, float | int]:
    """Compute high-level quality and size metrics for detected communities."""
    return _community_quality_values(graph, communities, weight_col=weight_col)


def community_summary(
    graph: nx.Graph,
    nodes_df: pd.DataFrame,
    communities: list[set[Any]],
) -> pd.DataFrame:
    """Build a per-community summary table for reporting and dashboards."""
    community_map = community_membership_map(communities)

    internal_edges = {idx: 0 for idx in range(1, len(communities) + 1)}
    external_edges = {idx: 0 for idx in range(1, len(communities) + 1)}
    for source, target in graph.edges():
        source_community = community_map.get(source)
        target_community = community_map.get(target)
        if source_community is None or target_community is None:
            continue
        if source_community == target_community:
            internal_edges[source_community] += 1
        else:
            external_edges[source_community] += 1
            external_edges[target_community] += 1

    node_metrics = nodes_df.copy()
    records = []
    for community_id, community in enumerate(communities, start=1):
        size = len(community)
        community_nodes = node_metrics[node_metrics["community"] == community_id]
        if community_nodes.empty:
            avg_pagerank = 0.0
            top_node = None
        else:
            avg_pagerank = float(community_nodes["pagerank"].mean())
            top_node = community_nodes.sort_values(
                "pagerank", ascending=False
            ).iloc[0]["node_id"]

        possible_internal_edges = size * (size - 1) / 2
        density = (
            internal_edges[community_id] / possible_internal_edges
            if possible_internal_edges
            else 0.0
        )
        records.append(
            {
                "community": community_id,
                "size": size,
                "internal_edges": internal_edges[community_id],
                "external_edges": external_edges[community_id],
                "density": float(density),
                "avg_pagerank": avg_pagerank,
                "top_node": top_node,
            }
        )

    return pd.DataFrame(records).sort_values("size", ascending=False, ignore_index=True)


def top_community_nodes(nodes_df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Return the top PageRank nodes inside each community."""
    if nodes_df.empty:
        return pd.DataFrame({"community": [], "rank": [], "node_id": [], "pagerank": []})

    records = []
    for community_id, community_nodes in nodes_df.groupby("community", dropna=True):
        ranked = community_nodes.sort_values("pagerank", ascending=False).head(top_n)
        for rank, (_, row) in enumerate(ranked.iterrows(), start=1):
            records.append(
                {
                    "community": int(community_id),
                    "rank": rank,
                    "node_id": row["node_id"],
                    "pagerank": float(row["pagerank"]),
                }
            )
    return pd.DataFrame(records)


def summarize_activity_timeline(
    timeline_df: pd.DataFrame,
    date_col: str = "date",
) -> dict[str, Any]:
    """Summarize temporal activity statistics by date."""
    daily = timeline_df.copy()
    daily[date_col] = pd.to_datetime(daily[date_col])
    group_cols = [col for col in daily.columns if col != date_col]
    daily = daily.groupby(date_col, as_index=False)[group_cols].sum()

    summary = {
        "start_date": daily[date_col].min(),
        "end_date": daily[date_col].max(),
        "total_posts": float(daily["posts"].sum()) if "posts" in daily.columns else 0.0,
        "total_comments": float(daily["comments"].sum()) if "comments" in daily.columns else 0.0,
        "mean_posts": float(daily["posts"].mean()) if "posts" in daily.columns else 0.0,
        "mean_comments": float(daily["comments"].mean()) if "comments" in daily.columns else 0.0,
    }

    if "posts" in daily.columns and not daily.empty:
        posts_series = pd.Series(daily["posts"])
        max_posts_idx = posts_series.idxmax()
        summary["peak_posts_date"] = daily.loc[max_posts_idx, date_col]
        summary["peak_posts"] = float(daily.loc[max_posts_idx, "posts"])

    if "comments" in daily.columns and not daily.empty:
        comments_series = pd.Series(daily["comments"])
        max_comments_idx = comments_series.idxmax()
        summary["peak_comments_date"] = daily.loc[max_comments_idx, date_col]
        summary["peak_comments"] = float(daily.loc[max_comments_idx, "comments"])

    return {"daily": daily, "summary": summary}
