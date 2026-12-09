"""Render portfolio figures from the checked-in aggregate snapshot."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "assets"
COLORS = ["#167d9a", "#d77936"]


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUTPUT / f"{name}.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def prediction_figure(snapshot: dict) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    models = [row["model"] for row in snapshot["moltbook"]["baselines"]]
    order = np.argsort([row["roc_auc"] for row in snapshot["moltbook"]["baselines"]])
    positions = np.arange(len(models))
    for offset, dataset, label, color in zip(
        [-0.18, 0.18], ["moltbook", "reddit_reply"], ["Moltbook", "Reddit Reply"], COLORS
    ):
        values = {row["model"]: row["roc_auc"] for row in snapshot[dataset]["baselines"]}
        bars = ax.barh(positions + offset, [values[models[i]] for i in order],
                       height=0.32, label=label, color=color)
        for bar in bars:
            ax.text(bar.get_width() + 0.007, bar.get_y() + bar.get_height() / 2,
                    f"{bar.get_width():.3f}", va="center", fontsize=8)
    ax.set_yticks(positions, [models[i] for i in order])
    ax.axvline(0.5, color="#8b929b", ls="--", lw=1)
    ax.set_xlim(0, 0.77)
    ax.set_xlabel("ROC AUC on sampled future-edge evaluation sets")
    ax.set_title("Temporal link prediction | XGBoost and 10 structural baselines", loc="left", pad=18)
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, "80/20 event split • warm-start new links • 1:1 random negatives • single stored run", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "link_prediction")


def community_figure(snapshot: dict) -> None:
    sample = snapshot["network_sample"]
    graph = nx.Graph()
    graph.add_nodes_from(range(len(sample["nodes"])))
    graph.add_edges_from(sample["edges"])
    positions = {i: node["position"] for i, node in enumerate(sample["nodes"])}
    labels = [node["community"] for node in sample["nodes"]]
    unique = sorted(set(labels))
    palette = plt.get_cmap("tab20")
    colors = {label: palette(i % 20) for i, label in enumerate(unique)}
    fig, (ax, sizes_ax) = plt.subplots(1, 2, figsize=(11, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})
    nx.draw_networkx_edges(graph, positions, ax=ax, alpha=0.18, width=0.6, edge_color="#576579")
    nx.draw_networkx_nodes(graph, positions, ax=ax,
                           node_color=[colors[label] for label in labels],
                           node_size=[7 + 0.35 * graph.degree(i) for i in graph], linewidths=0)
    ax.set_axis_off()
    ax.set_title(f"{graph.number_of_nodes():,} nodes / {graph.number_of_edges():,} displayed edges", fontsize=11)
    sizes = sorted(snapshot["community_sizes"], reverse=True)
    sizes_ax.bar(np.arange(1, len(sizes) + 1), sizes, color=COLORS[0])
    sizes_ax.set_yscale("log")
    sizes_ax.set_xlabel("Community rank by size")
    sizes_ax.set_ylabel("Nodes (log scale)")
    sizes_ax.set_title("All 30 Leiden communities", fontsize=11)
    sizes_ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Moltbook community structure", x=0.05, ha="left", fontsize=16)
    fig.text(0.04, 0.04, "Left: strongest 600 aggregate edges, self-loops excluded, colored by full-graph Leiden labels.\n"
             "Layout seed 42; sample favors frequent interactions. Right: community sizes in the full graph.", fontsize=9)
    fig.tight_layout(rect=(0, 0.12, 1, 0.93))
    save(fig, "communities")


def small_world_figure(snapshot: dict) -> None:
    data = snapshot["small_world"]
    rows = [data["observed"], *data["course_models"].values()]
    names = ["Moltbook", "Erdos-Renyi", "Barabasi-Albert", "Watts-Strogatz"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.9))
    for ax, key, error_key, title in zip(axes,
        ["average_clustering", "sample_average_shortest_path_length"],
        ["clustering_standard_error", "sample_average_shortest_path_standard_error"],
        ["Average local clustering (log scale)", "Mean shortest path length"]):
        values = [row[key] for row in rows]
        bars = ax.bar(names, values, color=[COLORS[0], "#8793a1", "#a5adba", COLORS[1]],
                      yerr=[row[error_key] for row in rows], capsize=3)
        if key == "average_clustering":
            ax.set_yscale("log")
            ax.set_ylim(0.0001, 1.7)
        else:
            ax.set_ylim(0, 5.2)
        for bar, value in zip(bars, values):
            ax.annotate(f"{value:.4f}" if value < 0.01 else f"{value:.3f}",
                        (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 10),
                        textcoords="offset points", ha="center", fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.tick_params(axis="x", labelrotation=22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("High local clustering with short sampled paths", x=0.04, ha="left", fontsize=16)
    fig.text(0.04, 0.02, "Largest connected component • 4,096 clustering samples / 512 BFS sources • bars show ±1 SE\n"
             "One realization per reference model; error bars describe sampling, not between-run uncertainty.", fontsize=9)
    fig.tight_layout(rect=(0, 0.13, 1, 0.94))
    save(fig, "small_world")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    snapshot = json.loads((ROOT / "docs" / "results_snapshot.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold"})
    prediction_figure(snapshot)
    community_figure(snapshot)
    small_world_figure(snapshot)


if __name__ == "__main__":
    main()
