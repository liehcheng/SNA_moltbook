from __future__ import annotations

import sys
import tarfile
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.pipeline import reddit_reply
from src.pipeline import run as pipeline_run


def _write_reply_archive(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    edge_lines = [
        "# source target unix_timestamp\n",
        "1 2 1000000000\n",
        "2 3 1000000100\n",
        "3 4 1000000200\n",
        "4 5 1000000300\n",
        "1 3 1000000400\n",
        "2 4 1000000500\n",
        "3 5 1000000600\n",
        "1 2 1000000700\n",
        "2 5 1000000800\n",
        "4 1 1000000900\n",
        "5 2 1000001000\n",
        "1 4 1000001100\n",
        "9 10 1003024001\n",
    ]
    payload = "".join(edge_lines).encode("utf-8")
    info = tarfile.TarInfo("temporal-reddit-reply.edges")
    info.size = len(payload)
    with tarfile.open(path, "w:gz") as archive:
        import io

        archive.addfile(info, io.BytesIO(payload))


def test_reddit_reply_events_keep_configured_window_and_match_schema(tmp_path: Path) -> None:
    data_dir = tmp_path / "reddit_reply_raw"
    output_dir = tmp_path / "reddit_reply_processed"
    _write_reply_archive(data_dir / "reddit_reply" / "temporal-reddit-reply.tar.gz")

    _, summary = reddit_reply.build_reddit_reply_interaction_events(
        data_dir=data_dir,
        output_dir=output_dir,
        start_time="2001-09-09T01:46:40+00:00",
        end_time="2001-09-09T02:05:00+00:00",
    )
    events = pd.read_csv(output_dir / "interaction_events.csv")

    assert summary["dataset"] == "reddit_reply"
    assert summary["events_extracted"] == 11
    assert summary["window_start"] == "2001-09-09T01:46:40+00:00"
    assert summary["window_end"] == "2001-09-09T02:05:00+00:00"
    assert list(events.columns) == [
        "source",
        "target",
        "timestamp",
        "interaction_type",
        "post_id",
        "comment_id",
    ]
    assert set(events["interaction_type"]) == {"reddit_reply"}
    assert events["timestamp"].max() < "2001-09-09T02:05:00"
    assert (output_dir / "interaction_events.csv").resolve() != (
        Path("data/processed") / "interaction_events.csv"
    ).resolve()


def test_reddit_reply_days_window_starts_from_configured_start(tmp_path: Path) -> None:
    data_dir = tmp_path / "reddit_reply_raw_days"
    output_dir = tmp_path / "reddit_reply_processed_days"
    _write_reply_archive(data_dir / "reddit_reply" / "temporal-reddit-reply.tar.gz")

    _, summary = reddit_reply.build_reddit_reply_interaction_events(
        data_dir=data_dir,
        output_dir=output_dir,
        start_time="2001-09-09T01:46:40+00:00",
        days=1,
    )

    assert summary["window_start"] == "2001-09-09T01:46:40+00:00"
    assert summary["window_end"] == "2001-09-10T01:46:40+00:00"


def test_reddit_reply_default_window_matches_moltbook_test_edge_scale() -> None:
    start_dt, end_dt = reddit_reply.resolve_window()

    assert start_dt.isoformat() == "2008-03-01T00:00:00+00:00"
    assert end_dt.isoformat() == "2008-05-01T00:00:00+00:00"


def test_reddit_reply_discovery_skips_bad_gzip_download(tmp_path: Path) -> None:
    reply_dir = tmp_path / "reddit_reply"
    reply_dir.mkdir(parents=True)
    (reply_dir / "temporal-reddit-reply.tar.gz").write_text(
        "<!DOCTYPE html><title>download failed</title>",
        encoding="utf-8",
    )
    edge_file = reply_dir / "temporal-reddit-reply.txt"
    edge_file.write_text(
        "\n".join(
            [
                "1 2 1000000000",
                "2 3 1000000100",
                "3 4 1000000200",
                "4 5 1000000300",
                "5 6 1000000400",
            ]
        ),
        encoding="utf-8",
    )

    discovered = reddit_reply._discover_edge_source(reply_dir)

    assert discovered is not None
    path, member_name, _ = discovered
    assert path == edge_file
    assert member_name == edge_file.name


def test_comparison_metrics_export_contains_moltbook_and_reddit_reply_rows(tmp_path: Path) -> None:
    output_dir = tmp_path / "comparison"
    rows = [
        {
            "dataset": "moltbook",
            "roc_auc": 0.6,
            "precision_at_k": 0.4,
            "recall_at_k": 0.1,
            "map": 0.5,
            "train_edges": 10,
            "test_new_edges": 2,
            "candidate_count": 20,
            "evaluation_rows": 4,
        },
        {
            "dataset": "reddit_reply",
            "roc_auc": 0.7,
            "precision_at_k": 0.5,
            "recall_at_k": 0.2,
            "map": 0.6,
            "train_edges": 11,
            "test_new_edges": 3,
            "candidate_count": 21,
            "evaluation_rows": 6,
        },
    ]

    pipeline_run._export_comparison_metrics(output_dir, rows)
    comparison = pd.read_csv(output_dir / "comparison_metrics.csv")

    assert set(comparison["dataset"]) == {"moltbook", "reddit_reply"}
    assert {
        "dataset",
        "roc_auc",
        "precision_at_k",
        "recall_at_k",
        "map",
        "train_edges",
        "test_new_edges",
        "candidate_count",
        "evaluation_rows",
    }.issubset(comparison.columns)


def test_reddit_pipeline_exports_community_artifacts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    data_dir = tmp_path / "reddit_reply_raw_pipeline"
    output_dir = tmp_path / "reddit_reply_processed_pipeline"
    _write_reply_archive(data_dir / "reddit_reply" / "temporal-reddit-reply.tar.gz")
    monkeypatch.setenv("SNA_REDDIT_REPLY_START", "2001-09-09T01:46:40+00:00")
    monkeypatch.setenv("SNA_REDDIT_REPLY_END", "2001-09-09T02:05:00+00:00")
    monkeypatch.setenv("SNA_SKIP_XGB", "1")

    pipeline_run._run_reddit_pipeline(data_dir, output_dir)

    assert (output_dir / "community_method_metrics.csv").exists()
    assert (output_dir / "community_assignments.csv").exists()
    assert (output_dir / "community_stability.csv").exists()
    assert (output_dir / "community_summary.csv").exists()
    metrics = pd.read_csv(output_dir / "community_method_metrics.csv")
    assert {"louvain", "leiden", "label_propagation"}.issubset(set(metrics["method"]))
    community_metrics = pd.read_json(output_dir / "community_metrics.json", typ="series")
    assert community_metrics["primary_method"] == "leiden"
    assert community_metrics["graph_nodes"] > 0
    assert community_metrics["graph_edges"] > 0


def test_community_comparison_metrics_export_contains_moltbook_and_reddit(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "community_comparison"
    reddit_dir = output_dir / "reddit_reply"
    output_dir.mkdir(parents=True)
    reddit_dir.mkdir()
    for path, nodes, modularity in [
        (output_dir, 10, 0.3),
        (reddit_dir, 12, 0.4),
    ]:
        pd.Series(
            {
                "primary_method": "leiden",
                "graph_nodes": nodes,
                "graph_edges": nodes * 2,
            }
        ).to_json(path / "community_metrics.json")
        pd.DataFrame(
            [
                {
                    "method": "leiden",
                    "is_primary": True,
                    "community_count": 2,
                    "modularity": modularity,
                    "coverage": 0.8,
                    "performance": 0.7,
                    "largest_community_size": nodes // 2,
                    "singleton_communities": 0,
                    "median_community_size": nodes / 2,
                    "runtime_seconds": 0.1,
                }
            ]
        ).to_csv(path / "community_method_metrics.csv", index=False)

    pipeline_run._export_community_comparison_metrics(output_dir)
    comparison = pd.read_csv(output_dir / "community_comparison_metrics.csv")

    assert set(comparison["dataset"]) == {"moltbook", "reddit_reply"}
    assert {
        "dataset",
        "method",
        "graph_nodes",
        "graph_edges",
        "community_count",
        "modularity",
        "coverage",
        "performance",
        "largest_community_ratio",
    }.issubset(comparison.columns)
