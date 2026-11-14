from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import networkx as nx
import pandas as pd

from src.pipeline import compute, export, interaction_events, link_prediction, split


def test_extract_interaction_events_from_nested_posts_full_records() -> None:
    posts = [
        {
            "id": "post-1",
            "author": {"name": "post_author"},
            "comments": [
                {
                    "id": "comment-1",
                    "post_id": "post-1",
                    "author": {"name": "alice"},
                    "parent_id": None,
                    "created_at": "2026-02-01T00:00:00+00:00",
                    "replies": [
                        {
                            "id": "comment-2",
                            "post_id": "post-1",
                            "author": {"name": "bob"},
                            "parent_id": "comment-1",
                            "created_at": "2026-02-01T00:01:00+00:00",
                        },
                        {
                            "id": "comment-3",
                            "post_id": "post-1",
                            "author": {"name": "bob"},
                            "parent_id": "comment-2",
                            "created_at": "2026-02-01T00:02:00+00:00",
                        },
                    ],
                },
                {
                    "id": "comment-4",
                    "post_id": "post-1",
                    "author": {"name": "post_author"},
                    "parent_id": None,
                    "created_at": "2026-02-01T00:03:00+00:00",
                },
            ],
        }
    ]

    events, summary = interaction_events.extract_interaction_events(posts)

    assert summary["comments_seen"] == 4
    assert summary["dropped_self_loop"] == 2
    assert len(events) == 2
    assert events[["source", "target", "interaction_type"]].to_dict("records") == [
        {"source": "alice", "target": "post_author", "interaction_type": "comment_on_post"},
        {"source": "bob", "target": "alice", "interaction_type": "reply_to_comment"},
    ]
    assert events["post_id"].tolist() == ["post-1", "post-1"]


def test_event_temporal_split_keeps_only_future_new_warm_links() -> None:
    events_df = pd.DataFrame(
        {
            "source": ["a", "b", "c", "a", "b", "d", "a", "x"],
            "target": ["b", "c", "a", "b", "a", "e", "d", "a"],
            "timestamp": pd.date_range("2026-02-01", periods=8, freq="h", tz="UTC"),
            "interaction_type": ["comment_on_post"] * 8,
            "post_id": [f"p{i}" for i in range(8)],
            "comment_id": [f"c{i}" for i in range(8)],
        }
    )

    train_edges, test_edges, summary = split.split_interaction_events_by_time(
        events_df,
        train_fraction=0.75,
    )
    train_graph = compute.build_train_graph(train_edges)

    assert summary["train_events"] == 6
    assert summary["test_events"] == 2
    assert summary["raw_test_new_edges"] == 2
    assert summary["dropped_cold_start_edges"] == 1
    assert len(test_edges) == 1
    for source, target in zip(test_edges["from"], test_edges["to"]):
        assert not train_graph.has_edge(source, target)


def test_event_temporal_split_drops_events_with_missing_endpoints() -> None:
    events_df = pd.DataFrame(
        {
            "source": ["a", "missing_target", None, "c", "a", "c"],
            "target": ["b", np.nan, "d", "d", "c", "b"],
            "timestamp": pd.date_range("2026-02-01", periods=6, freq="h", tz="UTC"),
            "interaction_type": ["comment_on_post"] * 6,
            "post_id": [f"p{i}" for i in range(6)],
            "comment_id": [f"c{i}" for i in range(6)],
        }
    )

    train_edges, _, summary = split.split_interaction_events_by_time(
        events_df,
        train_fraction=0.67,
    )
    train_graph = compute.build_train_graph(train_edges)
    negatives = compute.sample_negative_edges(train_graph, num_samples=1, seed=3)

    assert summary["train_edges"] == 2
    assert train_edges[["from", "to"]].isna().sum().sum() == 0
    assert set(train_graph.nodes()) == {"a", "b", "c", "d"}
    assert len(negatives) == 1


def test_negative_sampling_returns_only_non_edges_with_fixed_seed() -> None:
    graph = compute.build_train_graph(
        pd.DataFrame(
            {
                "from": ["a", "b", "c"],
                "to": ["b", "c", "d"],
                "interactions": [5, 2, 1],
            }
        )
    )

    sampled_first = compute.sample_negative_edges(graph, num_samples=1, seed=11)
    sampled_second = compute.sample_negative_edges(graph, num_samples=1, seed=11)

    assert len(sampled_first) == 1
    assert sampled_first.equals(sampled_second)

    existing_edges = {tuple(sorted(edge)) for edge in graph.edges()}
    sampled_edges = {tuple(sorted(edge)) for edge in zip(sampled_first["from"], sampled_first["to"])}

    assert sampled_edges.isdisjoint(existing_edges)


def test_two_hop_candidates_prefer_shared_neighbor_signal_before_name_order() -> None:
    graph = compute.build_train_graph(
        pd.DataFrame(
            {
                "from": ["root", "root", "left", "right", "left"],
                "to": ["left", "right", "z_high_signal", "z_high_signal", "a_low_signal"],
                "interactions": [1, 1, 1, 1, 1],
            }
        )
    )

    candidates = compute.generate_two_hop_candidates(graph, max_per_node=1)
    sampled_edges = {
        tuple(sorted(edge)) for edge in zip(candidates["from"], candidates["to"])
    }

    assert ("root", "z_high_signal") in sampled_edges


def test_mixed_negative_sampling_uses_three_to_one_with_hard_negatives() -> None:
    graph = compute.build_train_graph(
        pd.DataFrame(
            {
                "from": ["a", "b", "c", "d", "e"],
                "to": ["b", "c", "d", "e", "f"],
                "interactions": [1, 1, 1, 1, 1],
            }
        )
    )
    excluded = {tuple(sorted(edge)) for edge in graph.edges()}

    negatives = link_prediction._sample_mixed_negative_edges(
        graph,
        positive_count=2,
        exclude_edges=excluded,
        seed=7,
        negative_ratio=3,
        hard_negative_fraction=0.5,
    )

    assert len(negatives) == 6
    sampled_edges = {
        tuple(sorted(edge)) for edge in zip(negatives["from"], negatives["to"])
    }
    assert sampled_edges.isdisjoint(excluded)
    assert all(source != target for source, target in sampled_edges)
    assert any(
        nx.shortest_path_length(graph, source, target) == 2
        for source, target in sampled_edges
    )


def test_link_metrics_json_contains_required_keys(tmp_path: Path) -> None:
    metrics = link_prediction.evaluate_link_prediction(
        np.array([1, 0, 1, 0], dtype=int),
        np.array([0.9, 0.2, 0.8, 0.1], dtype=float),
        k=2,
    )

    output_dir = tmp_path / "link_metrics"
    output_path = export.export_temporal_summary(output_dir, metrics, filename="link_metrics.json")
    assert output_path is not None

    payload = json.loads(output_path.read_text())
    assert set(payload.keys()) == {"roc_auc", "precision_at_k", "recall_at_k", "map"}


def test_temporal_link_prediction_exports_baselines_when_xgboost_skipped() -> None:
    train_edges = pd.DataFrame(
        {
            "from": ["a", "b", "c"],
            "to": ["b", "c", "d"],
            "interactions": [3, 2, 1],
        }
    )
    test_edges = pd.DataFrame(
        {
            "from": ["a"],
            "to": ["d"],
            "interactions": [1],
        }
    )

    _, _, metrics, summary, baseline_metrics, feature_importance = (
        link_prediction.run_temporal_link_prediction(
            train_edges=train_edges,
            test_edges=test_edges,
            skip_xgboost=True,
        )
    )

    assert summary["model_status"] == "skipped_by_env"
    assert set(baseline_metrics["model"]) == {
        "Common Neighbors",
        "Jaccard",
        "Adamic-Adar",
        "Resource Allocation",
        "Preferential Attachment",
        "Salton Index",
        "Sorensen Index",
        "Hub Promoted Index",
        "Hub Depressed Index",
        "Leicht-Holme-Newman",
        "XGBoost",
    }
    assert set(baseline_metrics.columns) == {
        "model",
        "roc_auc",
        "precision_at_k",
        "recall_at_k",
        "map",
    }
    assert metrics["precision_at_k"] == 0.0
    assert list(feature_importance.columns) == ["feature", "importance"]
    assert feature_importance.empty


def test_feature_importance_from_model_uses_stable_schema() -> None:
    class DummyModel:
        feature_importances_ = np.linspace(0.1, 0.9, len(link_prediction.FEATURE_COLUMNS))

    feature_importance = link_prediction.feature_importance_from_model(DummyModel())

    assert feature_importance["feature"].tolist() == link_prediction.FEATURE_COLUMNS
    assert len(feature_importance) == len(link_prediction.FEATURE_COLUMNS)


def test_link_prediction_feature_columns_include_degree_features() -> None:
    graph = compute.build_train_graph(
        pd.DataFrame(
            {
                "from": ["a", "a", "b", "c"],
                "to": ["b", "c", "d", "d"],
                "interactions": [1, 1, 1, 1],
            }
        )
    )
    candidates = pd.DataFrame({"from": ["a"], "to": ["d"]})

    features = compute.compute_link_prediction_features(graph, candidates)

    expected_columns = {
        "resource_allocation",
        "salton_index",
        "sorensen_index",
        "hpi",
        "hdi",
        "lhn_index",
        "source_degree",
        "target_degree",
        "degree_sum",
        "degree_abs_diff",
        "source_pagerank",
        "target_pagerank",
        "pagerank_diff",
        "source_clustering",
        "target_clustering",
        "source_core",
        "target_core",
    }
    assert expected_columns.issubset(features.columns)
    assert features.loc[0, "source_degree"] == 2
    assert features.loc[0, "target_degree"] == 2
    assert features.loc[0, "degree_sum"] == 4
    assert features.loc[0, "degree_abs_diff"] == 0
    assert features.loc[0, "salton_index"] == 1
    assert features.loc[0, "sorensen_index"] == 1
    assert features.loc[0, "hpi"] == 1
    assert features.loc[0, "hdi"] == 1
    assert features.loc[0, "lhn_index"] == 0.5
    assert features.loc[0, "source_core"] >= 0
    assert features.loc[0, "target_core"] >= 0
