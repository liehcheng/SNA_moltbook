from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import networkx as nx
import pandas as pd

from src.pipeline.analysis_modules import AnalysisContext
from src.pipeline.analysis_modules import registry
from src.pipeline.analysis_modules import advanced_link_prediction
from src.pipeline.analysis_modules import influence_maximization


def _workspace_tmp(name: str) -> Path:
    root = Path(__file__).resolve().parents[1] / "codex-temp-analysis-tests" / f"{name}-{uuid.uuid4().hex}"
    root.mkdir(parents=True)
    return root


def _toy_context() -> AnalysisContext:
    graph = nx.Graph()
    graph.add_edge("a", "b", interactions=3)
    graph.add_edge("a", "c", interactions=2)
    graph.add_edge("b", "c", interactions=1)
    graph.add_edge("c", "d", interactions=2)
    graph.add_edge("d", "e", interactions=1)
    graph.add_edge("e", "f", interactions=1)

    train_edges = pd.DataFrame(
        {
            "from": ["a", "a", "b", "c", "d"],
            "to": ["b", "c", "c", "d", "e"],
            "interactions": [3, 2, 1, 2, 1],
        }
    )
    test_edges = pd.DataFrame({"from": ["a", "b"], "to": ["d", "e"], "interactions": [1, 1]})
    train_events = pd.DataFrame(
        {
            "source": ["a", "b", "c", "d"],
            "target": ["b", "c", "d", "e"],
            "timestamp": pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC"),
            "post_id": ["p1", "p2", "p3", "p4"],
        }
    )
    future_events = pd.DataFrame(
        {
            "source": ["a"],
            "target": ["d"],
            "timestamp": [pd.Timestamp("2026-01-02T00:00:00Z")],
            "post_id": ["future"],
        }
    )
    posts_df = pd.DataFrame(
        {
            "id": ["p1", "p2", "p3", "p4", "future"],
            "author": [
                "{'name': 'a'}",
                "{'name': 'b'}",
                "{'name': 'c'}",
                "{'name': 'd'}",
                "{'name': 'a'}",
            ],
            "submolt": [
                "{'name': 'alpha'}",
                "{'name': 'alpha'}",
                "{'name': 'beta'}",
                "{'name': 'beta'}",
                "{'name': 'leaked'}",
            ],
            "created_at": pd.date_range("2026-01-01", periods=5, freq="h", tz="UTC"),
        }
    )
    community_assignments = pd.DataFrame(
        {
            "node_id": ["a", "b", "c", "d", "e", "f"],
            "community_leiden": [1, 1, 1, 2, 2, 2],
        }
    )
    return AnalysisContext(
        social_graph=graph,
        train_edges=train_edges,
        test_edges=test_edges,
        train_events=train_events,
        events_df=pd.concat([train_events, future_events], ignore_index=True),
        posts_df=posts_df,
        community_assignments=community_assignments,
        sample_mode=True,
        skip_xgboost=True,
    )


def test_registry_runs_all_optional_modules_and_exports_artifacts() -> None:
    context = _toy_context()
    output_dir = _workspace_tmp("all_modules")

    summaries = registry.run_selected_modules(context, output_dir, selection="all")

    assert set(summaries) == {
        "advanced_link_prediction",
        "influence_maximization",
        "community_quality",
        "generative_models",
    }
    expected_special_files = {
        "advanced_link_prediction": ["feature_importance.csv", "ablation_metrics.csv"],
        "influence_maximization": ["seed_sets.csv", "baseline_seed_comparison.csv"],
        "community_quality": ["community_quality.csv", "resolution_sweep.csv"],
        "generative_models": ["model_comparison.csv", "degree_distribution_comparison.csv"],
    }
    for module_name, filenames in expected_special_files.items():
        module_dir = output_dir / module_name
        assert (module_dir / "summary.json").exists()
        assert (module_dir / "metrics.csv").exists()
        assert json.loads((module_dir / "summary.json").read_text())["module"] == module_name
        for filename in filenames:
            assert (module_dir / filename).exists()


def test_registry_none_keeps_optional_modules_disabled() -> None:
    output_dir = _workspace_tmp("no_modules")

    summaries = registry.run_selected_modules(_toy_context(), output_dir, selection="none")

    assert summaries == {}
    assert not (output_dir / "advanced_link_prediction").exists()


def test_registry_skips_ready_module_artifacts(monkeypatch) -> None:
    output_dir = _workspace_tmp("resume_modules")
    module_dir = output_dir / "community_quality"
    module_dir.mkdir(parents=True)
    (module_dir / "summary.json").write_text(
        json.dumps({"module": "community_quality", "status": "ready"}),
        encoding="utf-8",
    )

    def fail_if_rerun(context, output_dir):
        raise AssertionError("ready module should not rerun")

    monkeypatch.setitem(registry.MODULE_RUNNERS, "community_quality", fail_if_rerun)

    summaries = registry.run_selected_modules(_toy_context(), output_dir, selection="community_quality")

    assert summaries["community_quality"]["status"] == "ready"
    assert summaries["community_quality"]["skipped_existing"] is True


def test_advanced_link_prediction_features_use_train_events_only() -> None:
    context = _toy_context()
    candidates = pd.DataFrame({"from": ["a"], "to": ["d"]})

    features = advanced_link_prediction.build_advanced_features(
        context.social_graph,
        candidates,
        community_assignments=context.community_assignments,
        posts_df=context.posts_df,
        train_events=context.train_events,
    )

    assert features.loc[0, "pair_train_event_count"] == 0
    assert features.loc[0, "submolt_overlap"] == 0
    assert features.loc[0, "same_primary_community"] == 0


def test_advanced_link_prediction_caps_full_scale_edges(
    monkeypatch,
) -> None:
    output_dir = _workspace_tmp("advanced_lp_capped")
    train_edges = pd.DataFrame(
        {
            "from": [f"n{i}" for i in range(9)],
            "to": [f"n{i + 1}" for i in range(9)],
            "interactions": [1] * 9,
        }
    )
    test_edges = pd.DataFrame(
        {
            "from": ["n0", "n1", "n2", "n5"],
            "to": ["n2", "n3", "n4", "n7"],
            "interactions": [1, 1, 1, 1],
        }
    )
    context = AnalysisContext(
        social_graph=nx.Graph(),
        train_edges=train_edges,
        test_edges=test_edges,
        sample_mode=False,
        skip_xgboost=True,
    )

    monkeypatch.setenv("SNA_ADVANCED_LP_MAX_TRAIN_POSITIVES", "3")
    monkeypatch.setenv("SNA_ADVANCED_LP_MAX_TEST_POSITIVES", "2")

    summary = advanced_link_prediction.run(context, output_dir)

    assert summary["status"] == "ready"
    assert summary["capped"] is True
    assert summary["original_train_positive_edges"] == 9
    assert summary["original_test_positive_edges"] == 4
    assert summary["train_positive_edges"] == 3
    assert summary["test_positive_edges"] == 2
    assert summary["train_positive_cap"] == 3
    assert summary["test_positive_cap"] == 2
    assert summary["train_rows"] <= 6
    assert summary["evaluation_rows"] <= 4


def test_advanced_link_prediction_fast_mode_skips_structural_recompute(
    monkeypatch,
) -> None:
    output_dir = _workspace_tmp("advanced_lp_fast")
    context = _toy_context()

    def fail_structural_recompute(*args, **kwargs):
        raise AssertionError("structural recompute should be skipped in fast mode")

    monkeypatch.setenv("SNA_ADVANCED_LP_FAST", "1")
    monkeypatch.setattr(
        advanced_link_prediction.compute,
        "compute_link_prediction_features",
        fail_structural_recompute,
    )

    summary = advanced_link_prediction.run(context, output_dir)
    metrics = pd.read_csv(output_dir / "metrics.csv")

    assert summary["status"] == "ready"
    assert summary["fast_mode"] is True
    assert summary["structural_baselines"] is False
    assert summary["truncated_katz_enabled"] is False
    assert set(metrics["model"]) == {"Advanced Heuristic"}


def test_influence_fast_mode_skips_linear_threshold_greedy(monkeypatch) -> None:
    output_dir = _workspace_tmp("influence_fast")
    context = _toy_context()
    greedy_models: list[str] = []

    def fake_greedy(graph, candidates, cascade_model, seed_count, simulations, seed):
        greedy_models.append(cascade_model)
        return candidates[:seed_count], float(len(candidates[:seed_count]))

    monkeypatch.delenv("SNA_INFLUENCE_FAST", raising=False)
    monkeypatch.setattr(influence_maximization, "_greedy_seeds", fake_greedy)

    summary = influence_maximization.run(context, output_dir)
    metrics = pd.read_csv(output_dir / "metrics.csv")

    assert summary["status"] == "ready"
    assert summary["fast_mode"] is True
    assert summary["greedy_cascade_models"] == "independent_cascade"
    assert greedy_models == ["independent_cascade"]
    assert "linear_threshold" in set(metrics["cascade_model"])
