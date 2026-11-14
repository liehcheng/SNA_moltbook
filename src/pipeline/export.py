"""Export helpers for SNA pipeline outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _ensure_output_dir(output_dir: Path) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def export_nodes_with_metrics(
    output_dir: Path,
    nodes_df: pd.DataFrame,
    filename: str = "nodes_with_metrics.csv",
) -> Path:
    """Export node metrics to CSV."""
    output_path = _ensure_output_dir(output_dir) / filename
    nodes_df.to_csv(output_path, index=False)
    return output_path


def export_top_edges(
    output_dir: Path,
    edges_df: pd.DataFrame,
    interaction_col: str = "interactions",
    cap: int = 5000,
    filename: str = "top_edges.csv",
) -> Path:
    """Export the top edges by interaction count to CSV."""
    export_df = edges_df
    if interaction_col in edges_df.columns:
        export_df = edges_df.sort_values(by=interaction_col, ascending=False)
    export_df = export_df.head(cap)
    output_path = _ensure_output_dir(output_dir) / filename
    export_df.to_csv(output_path, index=False)
    return output_path


def export_edge_split(
    output_dir: Path,
    edges_df: pd.DataFrame,
    filename: str,
) -> Path:
    """Export edge split dataframes to CSV."""
    output_path = _ensure_output_dir(output_dir) / filename
    edges_df.to_csv(output_path, index=False)
    return output_path


def export_top_k_link_predictions(
    output_dir: Path,
    scores_df: pd.DataFrame,
    top_k: int = 100,
    filename: str = "top_k_predictions.csv",
) -> Path:
    """Export the top-K link predictions sorted by score descending."""
    export_df = scores_df
    if "score" in scores_df.columns:
        export_df = scores_df.sort_values(by="score", ascending=False)
    export_df = export_df.head(top_k)
    output_path = _ensure_output_dir(output_dir) / filename
    export_df.to_csv(output_path, index=False)
    return output_path


def export_temporal_stats(
    output_dir: Path,
    temporal_stats_df: pd.DataFrame,
    filename: str = "temporal_stats.csv",
) -> Path:
    """Export temporal statistics to CSV."""
    output_path = _ensure_output_dir(output_dir) / filename
    temporal_stats_df.to_csv(output_path, index=False)
    return output_path


def export_temporal_summary(
    output_dir: Path,
    temporal_summary: dict | None,
    filename: str = "temporal_summary.json",
) -> Path | None:
    """Export temporal summary to JSON when provided."""
    if temporal_summary is None:
        return None
    output_path = _ensure_output_dir(output_dir) / filename
    pd.Series(temporal_summary).to_json(output_path, date_format="iso")
    return output_path
