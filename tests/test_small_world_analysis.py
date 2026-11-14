from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from scripts import analyze_small_world


def test_small_world_analysis_exports_course_models(tmp_path: Path) -> None:
    edge_path = tmp_path / "edges.csv"
    pd.DataFrame(
        {
            "from": ["a", "b", "c", "d", "e", "f", "a", "b", "c", "d"],
            "to": ["b", "c", "d", "e", "f", "a", "c", "d", "e", "f"],
            "interactions": [1] * 10,
        }
    ).to_csv(edge_path, index=False)

    result = analyze_small_world.analyze(
        edge_path,
        path_samples=0,
        clustering_samples=0,
        seed=42,
    )

    assert set(result["course_models"]) == {
        "random_graph_model",
        "preferential_attachment_model",
        "small_world_model",
    }
    for model in result["course_models"].values():
        assert {
            "model_type",
            "largest_component_nodes",
            "largest_component_edges",
            "average_clustering",
            "transitivity",
            "sample_average_shortest_path_length",
            "path_samples",
        }.issubset(model)

    assert "degree_preserving_random_graph" not in result
    assert {
        "sigma_vs_random_graph_model",
        "sigma_vs_preferential_attachment_model",
        "sigma_vs_small_world_model",
    }.issubset(result["small_world"])
