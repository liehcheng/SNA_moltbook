"""Generate separate small-world metric figures from processed metrics."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = PROJECT_ROOT / "data" / "processed" / "small_world_metrics.json"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "figures"


LABELS = [
    "Moltbook",
    "Random graph\nmodel",
    "Preferential\nattachment",
    "Small world\nmodel",
]
COLORS = ["#0b5cad", "#8d8d8d", "#4f8f6d", "#e2a72e"]


def load_metric_values() -> tuple[list[float], list[float]]:
    """Load clustering and path-length values used in the course-model comparison."""
    with METRICS_PATH.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    course_models = payload["course_models"]
    model_keys = [
        "random_graph_model",
        "preferential_attachment_model",
        "small_world_model",
    ]

    clustering = [payload["observed"]["average_clustering"]]
    clustering.extend(course_models[key]["average_clustering"] for key in model_keys)

    path_length = [payload["observed"]["sample_average_shortest_path_length"]]
    path_length.extend(course_models[key]["sample_average_shortest_path_length"] for key in model_keys)

    return clustering, path_length


def style_axes(ax: plt.Axes) -> None:
    ax.grid(axis="y", alpha=0.25, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=10)
    ax.tick_params(axis="y", labelsize=10)


def plot_bar_chart(
    values: list[float],
    *,
    title: str,
    ylabel: str,
    output_path: Path,
    ylim_top: float,
) -> Path:
    fig, ax = plt.subplots(figsize=(7.6, 5.45))
    ax.bar(LABELS, values, color=COLORS, edgecolor="#222222", linewidth=0.8)
    ax.set_title(title, fontsize=16, pad=14)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_ylim(0, ylim_top)
    style_axes(ax)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.18, top=0.86)
    fig.savefig(output_path, dpi=180, facecolor="white")
    plt.close(fig)
    return output_path


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    clustering, path_length = load_metric_values()

    cluster_path = plot_bar_chart(
        clustering,
        title="Average Cluster Coefficient",
        ylabel="Average clustering coefficient",
        output_path=OUTPUT_DIR / "average_cluster_coefficient.png",
        ylim_top=0.56,
    )
    path_length_path = plot_bar_chart(
        path_length,
        title="Average Shortest Path Length",
        ylabel="Average shortest path length",
        output_path=OUTPUT_DIR / "average_path_length.png",
        ylim_top=4.5,
    )

    print(cluster_path)
    print(path_length_path)


if __name__ == "__main__":
    main()
