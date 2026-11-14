"""Pipeline entrypoint for computing and exporting SNA artifacts."""

from __future__ import annotations

import os
import json
from pathlib import Path

import networkx as nx
import pandas as pd
from tqdm import tqdm

from . import compute, export, interaction_events, load, reddit_reply, split
from . import link_prediction
from .analysis_modules import AnalysisContext
from .analysis_modules import registry as analysis_registry


def _is_sample_mode() -> bool:
    return os.getenv("SNA_SAMPLE") == "1"


def _skip_xgboost() -> bool:
    return os.getenv("SNA_SKIP_XGB") == "1"


def _build_events() -> bool:
    return os.getenv("SNA_BUILD_EVENTS") == "1"


def _build_reddit() -> bool:
    return os.getenv("SNA_BUILD_REDDIT") == "1"


def _only_optional_modules() -> bool:
    return os.getenv("SNA_ONLY_OPTIONAL_MODULES") == "1"


def _dataset_mode() -> str:
    return os.getenv("SNA_DATASET", "moltbook").lower()


def _max_link_candidates_per_node() -> int | None:
    value = os.getenv("SNA_MAX_LINK_CANDIDATES_PER_NODE", "50")
    if value.lower() in {"", "none", "all"}:
        return None
    return int(value)


def _negative_ratio() -> float:
    return float(os.getenv("SNA_NEGATIVE_RATIO", "1"))


def _hard_negative_fraction() -> float:
    return float(os.getenv("SNA_HARD_NEGATIVE_FRACTION", "0"))


def _extra_module_names() -> list[str]:
    return analysis_registry.resolve_module_names(os.getenv("SNA_EXTRA_MODULES", "none"))


OPTIONAL_MODULE_DATASET_ALLOWLIST = {
    "moltbook": set(analysis_registry.MODULE_RUNNERS),
    reddit_reply.REDDIT_REPLY_DATASET_NAME: {
        "advanced_link_prediction",
        "community_quality",
    },
}


def _extra_module_names_for_dataset(dataset_name: str) -> list[str]:
    module_names = _extra_module_names()
    if not module_names:
        return []
    allowed = OPTIONAL_MODULE_DATASET_ALLOWLIST.get(dataset_name, set())
    return [module_name for module_name in module_names if module_name in allowed]


def _apply_sample_mode(
    social_df: pd.DataFrame,
    timeline_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not _is_sample_mode():
        return social_df, timeline_df

    return social_df.head(5000).copy(), timeline_df.head(1000).copy()


def _read_json(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv_if_exists(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _derive_train_events(
    events_df: pd.DataFrame | None,
    link_summary: dict[str, object],
) -> pd.DataFrame:
    if events_df is None or events_df.empty:
        return pd.DataFrame({"source": [], "target": [], "timestamp": [], "post_id": []})
    train_count = int(link_summary.get("train_events", 0) or 0)
    if train_count <= 0:
        return pd.DataFrame({"source": [], "target": [], "timestamp": [], "post_id": []})
    events = events_df.copy()
    if "timestamp" in events.columns:
        events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True, errors="coerce")
        events = events[pd.notna(events["timestamp"])].sort_values("timestamp")
    return events.head(train_count).copy()


def _load_posts_for_optional_modules(
    data_dir: Path | None,
    module_names: list[str],
    *,
    include_posts: bool,
) -> pd.DataFrame:
    if not include_posts or "advanced_link_prediction" not in module_names:
        return pd.DataFrame()
    try:
        posts_df = load.load_posts(data_dir=data_dir)
    except FileNotFoundError:
        return pd.DataFrame()
    return posts_df.head(5000).copy() if _is_sample_mode() else posts_df


def _comparison_row(
    dataset: str,
    metrics: dict[str, object],
    summary: dict[str, object],
) -> dict[str, object]:
    return {
        "dataset": dataset,
        "roc_auc": metrics.get("roc_auc"),
        "precision_at_k": metrics.get("precision_at_k"),
        "recall_at_k": metrics.get("recall_at_k"),
        "map": metrics.get("map"),
        "train_edges": summary.get("train_edges"),
        "test_new_edges": summary.get("test_new_edges"),
        "candidate_count": summary.get("candidate_count"),
        "evaluation_rows": summary.get("evaluation_rows"),
    }


def _row_from_artifacts(dataset: str, output_path: Path) -> dict[str, object] | None:
    metrics = _read_json(output_path / "link_metrics.json")
    summary = _read_json(output_path / "link_prediction_summary.json")
    if not metrics or not summary:
        return None
    return _comparison_row(dataset, metrics, summary)


def _export_comparison_metrics(
    base_output_path: Path,
    rows: list[dict[str, object]],
) -> None:
    existing_rows = []
    for dataset, path in [
        ("moltbook", base_output_path),
        (reddit_reply.REDDIT_REPLY_DATASET_NAME, base_output_path / "reddit_reply"),
    ]:
        row = _row_from_artifacts(dataset, path)
        if row is not None:
            existing_rows.append(row)

    by_dataset = {str(row["dataset"]): row for row in existing_rows}
    by_dataset.update({str(row["dataset"]): row for row in rows})
    if by_dataset:
        export.export_edge_split(
            base_output_path,
            pd.DataFrame(by_dataset.values()),
            filename="comparison_metrics.csv",
        )


def _community_rows_from_artifacts(dataset: str, output_path: Path) -> list[dict[str, object]]:
    metrics = _read_json(output_path / "community_metrics.json")
    method_path = output_path / "community_method_metrics.csv"
    if method_path.exists():
        method_metrics = pd.read_csv(method_path)
        rows = []
        for record in method_metrics.to_dict("records"):
            rows.append(
                {
                    "dataset": dataset,
                    "primary_method": metrics.get("primary_method"),
                    "graph_nodes": metrics.get("graph_nodes"),
                    "graph_edges": metrics.get("graph_edges"),
                    **record,
                    "largest_community_ratio": (
                        record.get("largest_community_size", 0) / metrics.get("graph_nodes", 0)
                        if metrics.get("graph_nodes")
                        else 0.0
                    ),
                }
            )
        return rows

    if not metrics:
        return []
    return [
        {
            "dataset": dataset,
            "method": metrics.get("primary_method", "unknown"),
            "is_primary": True,
            "graph_nodes": metrics.get("graph_nodes"),
            "graph_edges": metrics.get("graph_edges"),
            "community_count": metrics.get("community_count"),
            "modularity": metrics.get("modularity"),
            "coverage": metrics.get("coverage"),
            "performance": metrics.get("performance"),
            "largest_community_size": metrics.get("largest_community_size"),
            "largest_community_ratio": (
                metrics.get("largest_community_size", 0) / metrics.get("graph_nodes", 0)
                if metrics.get("graph_nodes")
                else 0.0
            ),
            "singleton_communities": metrics.get("singleton_communities"),
            "median_community_size": metrics.get("median_community_size"),
            "runtime_seconds": None,
        }
    ]


def _export_community_comparison_metrics(base_output_path: Path) -> None:
    rows = []
    for dataset, path in [
        ("moltbook", base_output_path),
        (reddit_reply.REDDIT_REPLY_DATASET_NAME, base_output_path / "reddit_reply"),
    ]:
        rows.extend(_community_rows_from_artifacts(dataset, path))

    if rows:
        export.export_edge_split(
            base_output_path,
            pd.DataFrame(rows),
            filename="community_comparison_metrics.csv",
        )


def _build_nodes_with_metrics(
    graph: nx.Graph,
    centralities: dict[str, dict[object, float]],
    eigenvector: dict[object, float],
    communities: list[set[object]],
) -> pd.DataFrame:
    community_map = compute.community_membership_map(communities)

    nodes = list(graph.nodes())
    records = []
    for node in nodes:
        records.append(
            {
                "node_id": node,
                "degree": centralities.get("degree", {}).get(node, 0.0),
                "pagerank": centralities.get("pagerank", {}).get(node, 0.0),
                "eigenvector": eigenvector.get(node, 0.0),
                "betweenness": centralities.get("betweenness", {}).get(node, 0.0),
                "community": community_map.get(node),
            }
        )

    return pd.DataFrame(records)


def _compute_eigenvector_centrality(
    graph: nx.Graph,
    weight_col: str = "interactions",
) -> dict[object, float]:
    if graph.number_of_nodes() == 0:
        return {}

    pbar = tqdm(total=1, desc="Eigenvector Centrality")
    try:
        result = nx.eigenvector_centrality(graph, weight=weight_col, max_iter=1000)
        pbar.update(1)
        pbar.close()
        return result
    except nx.PowerIterationFailedConvergence:
        pbar.close()
        return {}


def _compute_basic_social_centralities(
    graph: nx.Graph,
    weight_col: str = "interactions",
) -> dict[str, dict[object, float]]:
    if graph.number_of_nodes() == 0:
        return {"degree": {}, "betweenness": {}, "pagerank": {}}
    return {
        "degree": nx.degree_centrality(graph),
        "betweenness": {},
        "pagerank": nx.pagerank(graph, weight=weight_col),
    }


def _export_community_artifacts(
    output_path: Path,
    graph: nx.Graph,
    centralities: dict[str, dict[object, float]] | None = None,
    eigenvector: dict[object, float] | None = None,
) -> dict[str, object]:
    if graph.number_of_nodes() == 0:
        empty_nodes = pd.DataFrame(
            {"node_id": [], "degree": [], "pagerank": [], "eigenvector": [], "betweenness": [], "community": []}
        )
        empty_summary = pd.DataFrame(
            {"community": [], "size": [], "internal_edges": [], "external_edges": [], "density": [], "avg_pagerank": [], "top_node": []}
        )
        empty_top_nodes = pd.DataFrame({"community": [], "rank": [], "node_id": [], "pagerank": []})
        empty_methods = pd.DataFrame(
            {
                "method": [],
                "is_primary": [],
                "community_count": [],
                "modularity": [],
                "coverage": [],
                "performance": [],
                "largest_community_size": [],
                "singleton_communities": [],
                "median_community_size": [],
                "runtime_seconds": [],
            }
        )
        empty_assignments = pd.DataFrame({"node_id": []})
        empty_stability = pd.DataFrame(
            {
                "method": [],
                "seed": [],
                "baseline_seed": [],
                "ari_vs_baseline": [],
                "nmi_vs_baseline": [],
                "community_count": [],
                "modularity": [],
                "coverage": [],
                "performance": [],
                "largest_community_size": [],
                "singleton_communities": [],
                "median_community_size": [],
                "runtime_seconds": [],
            }
        )
        community_metrics = {
            "primary_method": compute.PRIMARY_COMMUNITY_METHOD,
            "primary_seed": compute.COMMUNITY_PRIMARY_SEED,
            "resolution": compute.COMMUNITY_RESOLUTION,
            "graph_nodes": 0,
            "graph_edges": 0,
            "community_count": 0,
            "modularity": 0.0,
            "coverage": 0.0,
            "performance": 0.0,
            "largest_community_size": 0,
            "singleton_communities": 0,
            "median_community_size": 0.0,
        }
        export.export_nodes_with_metrics(output_path, empty_nodes)
        export.export_edge_split(output_path, empty_summary, filename="community_summary.csv")
        export.export_temporal_summary(output_path, community_metrics, filename="community_metrics.json")
        export.export_edge_split(output_path, empty_methods, filename="community_method_metrics.csv")
        export.export_edge_split(output_path, empty_assignments, filename="community_assignments.csv")
        export.export_edge_split(output_path, empty_stability, filename="community_stability.csv")
        export.export_edge_split(output_path, empty_top_nodes, filename="top_community_nodes.csv")
        return community_metrics

    print("Detecting Communities: multi-method comparison...")
    community_results, community_runtimes = compute.detect_community_methods(graph)
    primary_method = compute.PRIMARY_COMMUNITY_METHOD
    communities = community_results[primary_method]
    community_assignments = compute.community_assignments(graph, community_results)
    community_method_metrics = compute.community_method_metrics(
        graph,
        community_results,
        community_runtimes,
        primary_method=primary_method,
    )
    community_stability = compute.community_stability_metrics(
        graph,
        cached_results=community_results,
    )

    if centralities is None:
        centralities = _compute_basic_social_centralities(graph)
    if eigenvector is None:
        eigenvector = {}

    print("Building nodes with community metrics...")
    nodes_with_metrics = _build_nodes_with_metrics(
        graph,
        centralities,
        eigenvector,
        communities,
    )
    community_summary = compute.community_summary(graph, nodes_with_metrics, communities)
    community_metrics = {
        "primary_method": primary_method,
        "primary_seed": compute.COMMUNITY_PRIMARY_SEED,
        "resolution": compute.COMMUNITY_RESOLUTION,
        "graph_nodes": graph.number_of_nodes(),
        "graph_edges": graph.number_of_edges(),
        **compute.community_metrics(graph, communities),
    }
    top_community_nodes = compute.top_community_nodes(nodes_with_metrics)

    export.export_nodes_with_metrics(output_path, nodes_with_metrics)
    export.export_edge_split(output_path, community_summary, filename="community_summary.csv")
    export.export_temporal_summary(output_path, community_metrics, filename="community_metrics.json")
    export.export_edge_split(output_path, community_method_metrics, filename="community_method_metrics.csv")
    export.export_edge_split(output_path, community_assignments, filename="community_assignments.csv")
    export.export_edge_split(output_path, community_stability, filename="community_stability.csv")
    export.export_edge_split(output_path, top_community_nodes, filename="top_community_nodes.csv")
    return community_metrics


def _run_link_prediction_artifacts(
    output_path: Path,
    events_df: pd.DataFrame | None,
    missing_message: str,
    extra_summary: dict[str, object] | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    top_k = 100
    if events_df is not None and not events_df.empty:
        print("Running temporal link prediction...")
        if _is_sample_mode():
            events_df = events_df.head(5000).copy()
        train_edges, test_edges, split_summary = split.split_interaction_events_by_time(events_df)
        (
            eval_scores,
            link_scores,
            link_metrics,
            model_summary,
            baseline_metrics,
            feature_importance,
        ) = (
            link_prediction.run_temporal_link_prediction(
                train_edges=train_edges,
                test_edges=test_edges,
                skip_xgboost=_skip_xgboost(),
                max_candidates_per_node=_max_link_candidates_per_node(),
                negative_ratio=_negative_ratio(),
                hard_negative_fraction=_hard_negative_fraction(),
            )
        )
        link_summary = {
            **split_summary,
            **model_summary,
            **(extra_summary or {}),
        }
    else:
        print(missing_message)
        train_edges = pd.DataFrame({"from": [], "to": [], "interactions": []})
        test_edges = pd.DataFrame({"from": [], "to": [], "interactions": []})
        eval_scores = pd.DataFrame({"from": [], "to": [], "label": [], "score": []})
        link_scores = pd.DataFrame({"from": [], "to": [], "label": [], "score": []})
        baseline_metrics = link_prediction._empty_baseline_metrics()
        feature_importance = link_prediction.empty_feature_importance()
        link_metrics = {
            "roc_auc": float("nan"),
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "map": 0.0,
        }
        link_summary = {
            "status": "missing_interaction_events",
            "model_status": "not_run",
            "message": missing_message,
            **(extra_summary or {}),
        }

    print("Exporting link prediction artifacts...")
    export.export_edge_split(output_path, train_edges, filename="edges_train.csv")
    export.export_edge_split(output_path, test_edges, filename="edges_test.csv")
    export.export_edge_split(output_path, eval_scores, filename="link_scores.csv")
    export.export_edge_split(output_path, baseline_metrics, filename="baseline_metrics.csv")
    export.export_edge_split(output_path, feature_importance, filename="feature_importance.csv")
    export.export_temporal_summary(output_path, link_metrics, filename="link_metrics.json")
    export.export_top_k_link_predictions(output_path, link_scores, top_k=top_k)
    export.export_temporal_summary(
        output_path,
        link_summary,
        filename="link_prediction_summary.json",
    )
    return link_metrics, link_summary


def _run_optional_analysis_modules(
    data_dir: Path | None,
    output_path: Path,
    social_graph: nx.Graph,
    events_df: pd.DataFrame | None,
    link_summary: dict[str, object],
    community_metrics: dict[str, object],
    dataset_name: str,
    modules_root: Path,
) -> dict[str, dict[str, object]]:
    module_names = _extra_module_names_for_dataset(dataset_name)
    if not module_names:
        return {}

    print(f"Running optional analysis modules for {dataset_name}: {', '.join(module_names)}")
    context = AnalysisContext(
        social_graph=social_graph,
        train_edges=_read_csv_if_exists(output_path / "edges_train.csv"),
        test_edges=_read_csv_if_exists(output_path / "edges_test.csv"),
        train_events=_derive_train_events(events_df, link_summary),
        events_df=events_df if events_df is not None else pd.DataFrame(),
        posts_df=_load_posts_for_optional_modules(
            data_dir,
            module_names,
            include_posts=dataset_name == "moltbook",
        ),
        community_assignments=_read_csv_if_exists(output_path / "community_assignments.csv"),
        nodes_df=_read_csv_if_exists(output_path / "nodes_with_metrics.csv"),
        community_metrics=community_metrics,
        sample_mode=_is_sample_mode(),
        skip_xgboost=_skip_xgboost(),
    )
    return analysis_registry.run_selected_modules(
        context,
        modules_root / dataset_name,
        selection=",".join(module_names),
    )


def _run_moltbook_optional_modules_from_artifacts(data_dir: Path | None, output_path: Path) -> dict[str, dict[str, object]]:
    print(f"Running Moltbook optional modules from existing artifacts. Output path: {output_path}")
    print("Loading Moltbook social graph for optional modules...")
    social_df = load.load_social_graph(data_dir=data_dir)
    if _is_sample_mode():
        social_df = social_df.head(5000).copy()
    social_graph = compute.build_social_graph(social_df)
    events_path = output_path / "interaction_events.csv"
    events_df = pd.read_csv(events_path) if events_path.exists() else None
    return _run_optional_analysis_modules(
        data_dir,
        output_path,
        social_graph,
        events_df,
        _read_json(output_path / "link_prediction_summary.json"),
        _read_json(output_path / "community_metrics.json"),
        "moltbook",
        output_path / "modules",
    )


def _run_reddit_optional_modules_from_artifacts(data_dir: Path | None, output_path: Path) -> dict[str, dict[str, object]]:
    print(f"Running Reddit Reply optional modules from existing artifacts. Output path: {output_path}")
    events_path = output_path / "interaction_events.csv"
    events_df = pd.read_csv(events_path) if events_path.exists() else None
    if events_df is not None and not events_df.empty:
        community_events = events_df.head(5000).copy() if _is_sample_mode() else events_df
        reddit_edges = compute.aggregate_interaction_events_to_edges(community_events)
        reddit_graph = compute.build_social_graph(reddit_edges)
    else:
        reddit_graph = nx.Graph()
    return _run_optional_analysis_modules(
        data_dir,
        output_path,
        reddit_graph,
        events_df,
        _read_json(output_path / "link_prediction_summary.json"),
        _read_json(output_path / "community_metrics.json"),
        reddit_reply.REDDIT_REPLY_DATASET_NAME,
        output_path.parent / "modules",
    )


def _run_moltbook_pipeline(data_dir: Path | None, output_path: Path) -> dict[str, object]:
    print(f"Starting Moltbook pipeline. Output path: {output_path}")

    print("Loading data...")
    social_df = load.load_social_graph(data_dir=data_dir)
    timeline_df = load.load_activity_timeline(data_dir=data_dir)
    social_df, timeline_df = _apply_sample_mode(social_df, timeline_df)

    print(f"Computing graph metrics for {len(social_df)} edges...")
    social_graph = compute.build_social_graph(social_df)

    print("Computing Centrality: Degree, Betweenness (sampled), PageRank...")
    centralities = compute.compute_social_centralities(social_graph)

    print("Computing Centrality: Eigenvector...")
    eigenvector = _compute_eigenvector_centrality(social_graph)

    community_metrics = _export_community_artifacts(
        output_path,
        social_graph,
        centralities=centralities,
        eigenvector=eigenvector,
    )
    top_edges = social_df.copy()

    print("Computing temporal stats...")
    temporal_stats = compute.summarize_activity_timeline(timeline_df)
    daily_stats = temporal_stats["daily"]
    temporal_summary = temporal_stats["summary"]

    print("Exporting core artifacts...")
    export.export_top_edges(output_path, top_edges)
    export.export_temporal_stats(output_path, daily_stats)
    export.export_temporal_summary(output_path, temporal_summary)

    interaction_path = output_path / "interaction_events.csv"
    event_build_summary: dict[str, object] = {}
    if _build_events() and not interaction_path.exists():
        print(f"Building interaction events (max_posts={os.getenv('SNA_EVENTS_MAX_POSTS')})...")
        max_posts_env = os.getenv("SNA_EVENTS_MAX_POSTS")
        max_posts = int(max_posts_env) if max_posts_env else None
        _, event_build_summary = interaction_events.build_interaction_events_from_huggingface(
            output_path,
            max_posts=max_posts,
        )

    events_df = pd.read_csv(interaction_path) if interaction_path.exists() else None
    link_metrics, link_summary = _run_link_prediction_artifacts(
        output_path,
        events_df,
        "Build data/processed/interaction_events.csv from posts_full before running temporal link prediction.",
        event_build_summary,
    )
    _run_optional_analysis_modules(
        data_dir,
        output_path,
        social_graph,
        events_df,
        link_summary,
        community_metrics,
        "moltbook",
        output_path / "modules",
    )
    return _comparison_row("moltbook", link_metrics, link_summary)


def _run_reddit_pipeline(data_dir: Path | None, output_path: Path) -> dict[str, object]:
    print(f"Starting Reddit Reply pipeline. Output path: {output_path}")
    output_path.mkdir(parents=True, exist_ok=True)
    download_summary: dict[str, object] = {}
    if _build_reddit():
        print("Ensuring Reddit Reply archive is downloaded...")
        download_summary = reddit_reply.download_reddit_reply(data_dir=data_dir)

    interaction_path = output_path / "interaction_events.csv"
    build_summary: dict[str, object] = {}
    days_env = os.getenv("SNA_REDDIT_REPLY_DAYS")
    days = int(days_env) if days_env else None
    start_time = os.getenv("SNA_REDDIT_REPLY_START")
    end_time = os.getenv("SNA_REDDIT_REPLY_END")
    desired_start, desired_end = reddit_reply.resolve_window(
        start_time=start_time,
        end_time=end_time,
        days=days,
    )
    existing_summary = _read_json(output_path / "link_prediction_summary.json")
    window_matches = (
        existing_summary.get("window_start") == desired_start.isoformat()
        and existing_summary.get("window_end") == desired_end.isoformat()
    )
    if not interaction_path.exists() or _build_reddit() or not window_matches:
        print("Building Reddit Reply interaction events...")
        _, build_summary = reddit_reply.build_reddit_reply_interaction_events(
            data_dir=data_dir,
            output_dir=output_path,
            days=days,
            start_time=start_time,
            end_time=end_time,
        )

    events_df = pd.read_csv(interaction_path) if interaction_path.exists() else None
    if events_df is not None and not events_df.empty:
        print("Building Reddit Reply aggregate graph for community detection...")
        community_events = events_df.head(5000).copy() if _is_sample_mode() else events_df
        reddit_edges = compute.aggregate_interaction_events_to_edges(community_events)
        reddit_graph = compute.build_social_graph(reddit_edges)
        community_metrics = _export_community_artifacts(output_path, reddit_graph)
        export.export_top_edges(output_path, reddit_edges)
    else:
        print("No Reddit Reply interaction events available for community detection.")
        reddit_graph = nx.Graph()
        community_metrics = _export_community_artifacts(output_path, reddit_graph)

    summary = {**download_summary, **build_summary}
    link_metrics, link_summary = _run_link_prediction_artifacts(
        output_path,
        events_df,
        "Reddit Reply raw files are missing. Set SNA_BUILD_REDDIT=1 or place temporal-reddit-reply.tar.gz under data/reddit_reply/.",
        summary,
    )
    _run_optional_analysis_modules(
        data_dir,
        output_path,
        reddit_graph,
        events_df,
        link_summary,
        community_metrics,
        reddit_reply.REDDIT_REPLY_DATASET_NAME,
        output_path.parent / "modules",
    )
    return _comparison_row(reddit_reply.REDDIT_REPLY_DATASET_NAME, link_metrics, link_summary)


def main(data_dir: Path | None = None, output_dir: Path | None = None) -> None:
    base_dir = Path(__file__).resolve().parents[2]
    output_path = output_dir if output_dir is not None else base_dir / "data" / "processed"
    mode = _dataset_mode()
    rows: list[dict[str, object]] = []
    if mode not in {"moltbook", "reddit", "all"}:
        raise ValueError("SNA_DATASET must be one of: moltbook, reddit, all")

    if _only_optional_modules():
        if mode in {"moltbook", "all"}:
            _run_moltbook_optional_modules_from_artifacts(data_dir, output_path)
        if mode in {"reddit", "all"}:
            _run_reddit_optional_modules_from_artifacts(data_dir, output_path / "reddit_reply")
        print("Optional module resume complete.")
        return

    if mode in {"moltbook", "all"}:
        rows.append(_run_moltbook_pipeline(data_dir, output_path))
    if mode in {"reddit", "all"}:
        rows.append(_run_reddit_pipeline(data_dir, output_path / "reddit_reply"))

    _export_comparison_metrics(output_path, rows)
    _export_community_comparison_metrics(output_path)
    print("Pipeline complete.")


if __name__ == "__main__":
    main()
