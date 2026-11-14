from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import networkx as nx
import pandas as pd
import pytest

from src.pipeline import compute, export, load
from src.pipeline import run as pipeline_run


def _workspace_tmp(name: str) -> Path:
    root = Path(__file__).resolve().parents[1] / "codex-temp-pipeline-tests" / f"{name}-{uuid.uuid4().hex}"
    root.mkdir(parents=True)
    return root


def test_nodes_with_metrics_columns_with_tiny_graph() -> None:
    social_df = pd.DataFrame(
        {
            "from": ["a", "b", "c"],
            "to": ["b", "c", "a"],
            "interactions": [3, 2, 1],
        }
    )

    graph = compute.build_social_graph(social_df)
    assert isinstance(graph, nx.Graph)

    centralities = compute.compute_social_centralities(graph)
    communities = compute.compute_louvain_communities(graph)
    eigenvector = pipeline_run._compute_eigenvector_centrality(graph)
    nodes_with_metrics = pipeline_run._build_nodes_with_metrics(
        graph, centralities, eigenvector, communities
    )

    expected_columns = {
        "node_id",
        "degree",
        "pagerank",
        "eigenvector",
        "betweenness",
        "community",
    }
    assert expected_columns.issubset(nodes_with_metrics.columns)
    assert len(nodes_with_metrics) == 3


def test_community_summary_and_metrics_with_tiny_graph() -> None:
    social_df = pd.DataFrame(
        {
            "from": ["a", "b", "c", "d"],
            "to": ["b", "c", "d", "a"],
            "interactions": [3, 2, 1, 1],
        }
    )
    graph = compute.build_social_graph(social_df)
    communities = [{"a", "b"}, {"c", "d"}]
    nodes_df = pd.DataFrame(
        {
            "node_id": ["a", "b", "c", "d"],
            "pagerank": [0.4, 0.2, 0.3, 0.1],
            "community": [1, 1, 2, 2],
        }
    )

    summary = compute.community_summary(graph, nodes_df, communities)
    metrics = compute.community_metrics(graph, communities)
    top_nodes = compute.top_community_nodes(nodes_df, top_n=1)

    assert {
        "community",
        "size",
        "internal_edges",
        "external_edges",
        "density",
        "avg_pagerank",
        "top_node",
    }.issubset(summary.columns)
    assert metrics["community_count"] == 2
    assert "modularity" in metrics
    assert top_nodes["node_id"].tolist() == ["a", "c"]


def test_multi_method_community_detection_covers_each_node_once() -> None:
    social_df = pd.DataFrame(
        {
            "from": ["a", "b", "c", "d", "e", "f"],
            "to": ["b", "c", "a", "e", "f", "d"],
            "interactions": [3, 2, 2, 5, 4, 4],
        }
    )
    graph = compute.build_social_graph(social_df)

    results, runtimes = compute.detect_community_methods(graph)
    assignments = compute.community_assignments(graph, results)

    assert set(results) == {"label_propagation", "leiden", "louvain"}
    assert set(assignments["node_id"]) == set(graph.nodes())
    for method, communities in results.items():
        covered_nodes = set().union(*communities)
        assert covered_nodes == set(graph.nodes())
        assert f"community_{method}" in assignments.columns
        assert runtimes[method] >= 0


def test_leiden_missing_dependency_has_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = compute.build_social_graph(
        pd.DataFrame({"from": ["a"], "to": ["b"], "interactions": [1]})
    )
    original_import_module = compute.importlib.import_module

    def fake_import_module(name: str):
        if name == "igraph":
            raise ImportError("missing igraph")
        return original_import_module(name)

    monkeypatch.setattr(compute.importlib, "import_module", fake_import_module)

    with pytest.raises(ImportError, match="requires igraph and leidenalg"):
        compute.detect_communities(graph, method="leiden")


def test_community_method_metrics_schema_and_assignment_export(tmp_path: Path) -> None:
    social_df = pd.DataFrame(
        {
            "from": ["a", "b", "c", "d"],
            "to": ["b", "c", "a", "e"],
            "interactions": [3, 2, 1, 1],
        }
    )
    graph = compute.build_social_graph(social_df)
    results, runtimes = compute.detect_community_methods(graph)
    metrics = compute.community_method_metrics(graph, results, runtimes)
    assignments = compute.community_assignments(graph, results)
    assignments_path = export.export_edge_split(
        tmp_path,
        assignments,
        filename="community_assignments.csv",
    )

    assert {
        "method",
        "is_primary",
        "community_count",
        "modularity",
        "coverage",
        "performance",
        "largest_community_size",
        "singleton_communities",
        "median_community_size",
        "runtime_seconds",
    }.issubset(metrics.columns)
    assert pd.read_csv(assignments_path).shape[0] == graph.number_of_nodes()


def test_moltbook_pipeline_exports_multi_method_community_artifacts(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "from": ["a", "b", "c", "d", "e", "f"],
            "to": ["b", "c", "a", "e", "f", "d"],
            "interactions": [3, 2, 2, 5, 4, 4],
        }
    ).to_csv(raw_dir / "social_graph_train.csv", index=False)
    pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=3, freq="D"),
            "posts": [10, 11, 12],
            "comments": [30, 31, 32],
        }
    ).to_csv(raw_dir / "activity_timeline_train.csv", index=False)

    output_dir = tmp_path / "processed"
    pipeline_run._run_moltbook_pipeline(tmp_path / "data", output_dir)

    assert (output_dir / "community_method_metrics.csv").exists()
    assert (output_dir / "community_assignments.csv").exists()
    assert (output_dir / "community_stability.csv").exists()
    metrics = pd.read_csv(output_dir / "community_method_metrics.csv")
    assert {"louvain", "leiden", "label_propagation"}.issubset(set(metrics["method"]))
    community_metrics = pd.read_json(output_dir / "community_metrics.json", typ="series")
    assert community_metrics["primary_method"] == "leiden"


def test_moltbook_pipeline_exports_selected_optional_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    root = _workspace_tmp("optional_modules")
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "from": ["a", "a", "b", "c", "d", "e"],
            "to": ["b", "c", "c", "d", "e", "f"],
            "interactions": [3, 2, 1, 2, 1, 1],
        }
    ).to_csv(raw_dir / "social_graph_train.csv", index=False)
    pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=3, freq="D"),
            "posts": [10, 11, 12],
            "comments": [30, 31, 32],
        }
    ).to_csv(raw_dir / "activity_timeline_train.csv", index=False)
    pd.DataFrame(
        {
            "id": ["p1", "p2", "p3", "p4", "p5", "p6"],
            "author": ["{'name': 'a'}", "{'name': 'b'}", "{'name': 'c'}", "{'name': 'd'}", "{'name': 'e'}", "{'name': 'f'}"],
            "submolt": ["{'name': 'alpha'}", "{'name': 'alpha'}", "{'name': 'beta'}", "{'name': 'beta'}", "{'name': 'gamma'}", "{'name': 'gamma'}"],
            "created_at": pd.date_range("2026-01-01", periods=6, freq="h", tz="UTC"),
        }
    ).to_csv(raw_dir / "posts_train.csv", index=False)
    output_dir = root / "processed"
    output_dir.mkdir()
    pd.DataFrame(
        {
            "source": ["a", "b", "c", "d", "a", "b", "c", "e"],
            "target": ["b", "c", "d", "e", "c", "e", "f", "a"],
            "timestamp": pd.date_range("2026-01-01", periods=8, freq="h", tz="UTC"),
            "post_id": ["p1", "p2", "p3", "p4", "p1", "p2", "p3", "p5"],
        }
    ).to_csv(output_dir / "interaction_events.csv", index=False)

    monkeypatch.setenv("SNA_SAMPLE", "1")
    monkeypatch.setenv("SNA_EXTRA_MODULES", "all")
    monkeypatch.setenv("SNA_SKIP_XGB", "1")
    monkeypatch.setenv("SNA_INFLUENCE_NODE_CAP", "20")
    monkeypatch.setenv("SNA_INFLUENCE_CANDIDATE_POOL", "6")
    monkeypatch.setenv("SNA_INFLUENCE_SIMULATIONS", "2")
    monkeypatch.setenv("SNA_GENERATIVE_NODE_CAP", "20")
    monkeypatch.setenv("SNA_GENERATIVE_PATH_SAMPLES", "4")
    monkeypatch.setenv("SNA_GENERATIVE_SWAPS", "2")

    pipeline_run._run_moltbook_pipeline(root / "data", output_dir)

    for module_name in [
        "advanced_link_prediction",
        "influence_maximization",
        "community_quality",
        "generative_models",
    ]:
        summary_path = output_dir / "modules" / "moltbook" / module_name / "summary.json"
        assert summary_path.exists()
        assert json.loads(summary_path.read_text())["module"] == module_name


def test_reddit_optional_modules_export_only_comparable_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _workspace_tmp("reddit_optional_modules")
    output_dir = root / "processed" / "reddit_reply"
    output_dir.mkdir(parents=True)
    modules_root = root / "processed" / "modules"

    reddit_graph = nx.Graph()
    reddit_graph.add_edges_from(
        [
            ("u1", "u2"),
            ("u2", "u3"),
            ("u3", "u4"),
            ("u4", "u1"),
            ("u2", "u4"),
        ]
    )
    pd.DataFrame(
        {
            "from": ["u1", "u2", "u3"],
            "to": ["u2", "u3", "u4"],
            "interactions": [2, 2, 1],
        }
    ).to_csv(output_dir / "edges_train.csv", index=False)
    pd.DataFrame(
        {
            "from": ["u4", "u1"],
            "to": ["u1", "u3"],
            "interactions": [1, 1],
        }
    ).to_csv(output_dir / "edges_test.csv", index=False)
    pd.DataFrame(
        {
            "node_id": ["u1", "u2", "u3", "u4"],
            "community_leiden": [0, 0, 1, 1],
            "community_louvain": [0, 0, 1, 1],
        }
    ).to_csv(output_dir / "community_assignments.csv", index=False)
    pd.DataFrame(
        {
            "node_id": ["u1", "u2", "u3", "u4"],
            "degree": [2, 3, 2, 3],
            "pagerank": [0.2, 0.3, 0.2, 0.3],
            "community": [0, 0, 1, 1],
        }
    ).to_csv(output_dir / "nodes_with_metrics.csv", index=False)
    events_df = pd.DataFrame(
        {
            "source": ["u1", "u2", "u3", "u4"],
            "target": ["u2", "u3", "u4", "u1"],
            "timestamp": pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC"),
            "post_id": ["r1", "r2", "r3", "r4"],
        }
    )

    monkeypatch.setenv("SNA_SAMPLE", "1")
    monkeypatch.setenv("SNA_EXTRA_MODULES", "all")
    monkeypatch.setenv("SNA_SKIP_XGB", "1")

    pipeline_run._run_optional_analysis_modules(
        data_dir=None,
        output_path=output_dir,
        social_graph=reddit_graph,
        events_df=events_df,
        link_summary={"train_events": 3},
        community_metrics={"primary_method": "leiden"},
        dataset_name="reddit_reply",
        modules_root=modules_root,
    )

    assert (modules_root / "reddit_reply" / "advanced_link_prediction" / "summary.json").exists()
    assert (modules_root / "reddit_reply" / "community_quality" / "summary.json").exists()
    assert not (modules_root / "reddit_reply" / "influence_maximization").exists()
    assert not (modules_root / "reddit_reply" / "generative_models").exists()


def test_main_only_optional_modules_skips_core_pipelines(monkeypatch: pytest.MonkeyPatch) -> None:
    root = _workspace_tmp("only_optional")
    output_dir = root / "processed"
    calls: list[str] = []

    def fail_core(*args, **kwargs):
        raise AssertionError("core pipeline should not run in optional-only mode")

    def record_moltbook_optional(data_dir, output_path):
        calls.append(f"moltbook:{output_path.name}")
        return {}

    def record_reddit_optional(data_dir, output_path):
        calls.append(f"reddit:{output_path.name}")
        return {}

    monkeypatch.setenv("SNA_DATASET", "all")
    monkeypatch.setenv("SNA_ONLY_OPTIONAL_MODULES", "1")
    monkeypatch.setattr(pipeline_run, "_run_moltbook_pipeline", fail_core)
    monkeypatch.setattr(pipeline_run, "_run_reddit_pipeline", fail_core)
    monkeypatch.setattr(pipeline_run, "_run_moltbook_optional_modules_from_artifacts", record_moltbook_optional)
    monkeypatch.setattr(pipeline_run, "_run_reddit_optional_modules_from_artifacts", record_reddit_optional)

    pipeline_run.main(root / "data", output_dir)

    assert calls == ["moltbook:processed", "reddit:reddit_reply"]


def test_load_csv_prefers_raw_but_falls_back_to_data(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True)
    fallback_path = data_dir / "agents_train.csv"
    raw_path = raw_dir / "agents_train.csv"

    fallback_path.write_text("id,name\n1,fallback\n", encoding="utf-8")
    raw_path.write_text("id,name\n2,raw\n", encoding="utf-8")

    preferred = load.load_agents(data_dir)
    assert preferred["name"].tolist() == ["raw"]

    raw_path.unlink()
    fallback = load.load_agents(data_dir)
    assert fallback["name"].tolist() == ["fallback"]


def test_export_helpers_write_outputs_and_cap_top_edges(tmp_path: Path) -> None:
    output_dir = tmp_path / "export_helpers"
    nodes_df = pd.DataFrame(
        {
            "node_id": ["a", "b"],
            "degree": [0.5, 0.5],
            "pagerank": [0.4, 0.6],
            "eigenvector": [0.2, 0.3],
            "betweenness": [0.1, 0.2],
            "community": [1, 1],
        }
    )
    nodes_path = export.export_nodes_with_metrics(output_dir, nodes_df)
    assert nodes_path.exists()
    assert pd.read_csv(nodes_path).shape[0] == len(nodes_df)

    edges_df = pd.DataFrame(
        {
            "from": ["a", "a", "b", "c", "d"],
            "to": ["b", "c", "c", "d", "e"],
            "interactions": [10, 5, 8, 2, 7],
        }
    )
    top_edges_path = export.export_top_edges(output_dir, edges_df, cap=3)
    assert top_edges_path.exists()
    top_edges = pd.read_csv(top_edges_path)
    assert len(top_edges) == 3
    assert top_edges["interactions"].tolist() == sorted(
        edges_df["interactions"], reverse=True
    )[:3]

    scores_df = pd.DataFrame(
        {
            "from": ["a", "b", "c"],
            "to": ["b", "c", "d"],
            "label": [1, 0, 1],
            "score": [0.2, 0.9, 0.5],
        }
    )
    top_k_path = export.export_top_k_link_predictions(output_dir, scores_df, top_k=2)
    assert top_k_path.exists()
    top_k = pd.read_csv(top_k_path)
    assert len(top_k) <= 2
    assert top_k["score"].tolist() == [0.9, 0.5]
