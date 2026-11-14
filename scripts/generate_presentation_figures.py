"""Generate presentation-ready figures from existing Moltbook artifacts."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "data" / "reports" / "presentation_figures"


def _style_axes(ax: plt.Axes) -> None:
    ax.grid(axis="y", alpha=0.25, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _load_small_world_course_metrics() -> pd.DataFrame:
    """Load Moltbook vs course-model metrics from small_world_metrics.json."""
    metrics_path = PROCESSED_DIR / "small_world_metrics.json"
    with metrics_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    rows = [
        {
            "model": "observed",
            "label": "Moltbook",
            "average_clustering": payload["observed"]["average_clustering"],
            "transitivity": payload["observed"]["transitivity"],
            "sample_average_shortest_path": payload["observed"]["sample_average_shortest_path_length"],
        }
    ]
    label_map = {
        "random_graph_model": "Random graph\nmodel",
        "preferential_attachment_model": "Preferential\nattachment",
        "small_world_model": "Small world\nmodel",
    }
    for model, label in label_map.items():
        model_metrics = payload["course_models"][model]
        rows.append(
            {
                "model": model,
                "label": label,
                "average_clustering": model_metrics["average_clustering"],
                "transitivity": model_metrics["transitivity"],
                "sample_average_shortest_path": model_metrics["sample_average_shortest_path_length"],
            }
        )
    return pd.DataFrame(rows)


def plot_small_world_clustering() -> Path:
    """Bar chart comparing clustering coefficients across course network models."""
    metrics = _load_small_world_course_metrics()
    labels = metrics["label"].tolist()
    values = metrics["average_clustering"].tolist()

    fig, ax = plt.subplots(figsize=(10, 5.6))
    colors = ["#0b5cad", "#8d8d8d", "#4f8f6d", "#e2a72e"]
    bars = ax.bar(labels, values, color=colors, edgecolor="#222222", linewidth=0.8)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(values) * 0.025,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_title("Clustering Coefficient: Moltbook vs Course Models", fontsize=17, pad=14)
    ax.set_ylabel("Average local clustering coefficient", fontsize=12)
    ax.set_ylim(0, max(values) * 1.18)
    _style_axes(ax)

    fig.tight_layout(rect=(0, 0.11, 1, 1))
    output_path = OUTPUT_DIR / "small_world_clustering_coefficient.png"
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_small_world_summary() -> Path:
    """Two-panel chart comparing Moltbook with ER, BA, and WS models."""
    metrics = _load_small_world_course_metrics()
    labels = metrics["label"].tolist()
    clustering = metrics["average_clustering"].tolist()
    path_length = metrics["sample_average_shortest_path"].tolist()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    colors = ["#0b5cad", "#8d8d8d", "#4f8f6d", "#e2a72e"]

    axes[0].bar(labels, clustering, color=colors, edgecolor="#222222", linewidth=0.8)
    axes[0].set_title("High Clustering", fontsize=15, pad=12)
    axes[0].set_ylabel("Average clustering coefficient")
    axes[0].set_ylim(0, max(clustering) * 1.18)
    _style_axes(axes[0])

    axes[1].bar(labels, path_length, color=colors, edgecolor="#222222", linewidth=0.8)
    axes[1].set_title("Short Paths", fontsize=15, pad=12)
    axes[1].set_ylabel("Sample average shortest path length")
    axes[1].set_ylim(0, max(path_length) * 1.18)
    _style_axes(axes[1])

    fig.suptitle("Moltbook Compared With ER, BA, and WS Models", fontsize=17)
    fig.tight_layout()

    output_path = OUTPUT_DIR / "small_world_summary.png"
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_course_model_small_world_comparison() -> Path:
    """Presentation slide chart focused on ER, BA, and WS small-world comparison."""
    metrics = _load_small_world_course_metrics()
    labels = metrics["label"].tolist()
    colors = ["#0b5cad", "#8d8d8d", "#4f8f6d", "#e2a72e"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    columns = [
        ("average_clustering", "Average\nClustering"),
        ("transitivity", "Transitivity"),
        ("sample_average_shortest_path", "Average\nPath Length"),
    ]
    for ax, (column, title) in zip(axes, columns):
        values = metrics[column].tolist()
        bars = ax.bar(labels, values, color=colors, edgecolor="#222222", linewidth=0.7)
        ax.set_title(title, fontsize=14, pad=10)
        ax.tick_params(axis="x", labelrotation=0)
        ax.set_ylim(0, max(values) * 1.18)
        _style_axes(ax)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + max(values) * 0.025,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.suptitle("Small-World Comparison Across ER, BA, and WS Models", fontsize=18)
    fig.tight_layout()
    output_path = OUTPUT_DIR / "network_model_small_world_comparison.png"
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "course_model_small_world_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_generative_model_clustering() -> Path:
    """Compare generated graph models using clustering and transitivity."""
    metrics_path = PROCESSED_DIR / "modules" / "moltbook" / "generative_models" / "metrics.csv"
    metrics = pd.read_csv(metrics_path)
    display_names = {
        "observed": "Moltbook",
        "erdos_renyi": "Erdos-Renyi",
        "barabasi_albert": "Barabasi-Albert",
        "watts_strogatz": "Watts-Strogatz",
        "degree_preserving": "Degree-preserving",
    }
    metrics["label"] = metrics["model"].map(display_names).fillna(metrics["model"])

    x = range(len(metrics))
    width = 0.38
    fig, ax = plt.subplots(figsize=(11, 5.8))
    ax.bar([i - width / 2 for i in x], metrics["average_clustering"], width, label="Average clustering", color="#0b5cad")
    ax.bar([i + width / 2 for i in x], metrics["transitivity"], width, label="Transitivity", color="#e2a72e")

    ax.set_title("Clustering Across Generative Network Models", fontsize=17, pad=14)
    ax.set_ylabel("Coefficient")
    ax.set_xticks(list(x))
    ax.set_xticklabels(metrics["label"], rotation=20, ha="right")
    ax.legend(frameon=False)
    _style_axes(ax)

    fig.tight_layout()
    output_path = OUTPUT_DIR / "generative_model_clustering.png"
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_degree_distribution_loglog() -> Path:
    """Log-log full social-graph degree distribution chart for presentation use."""
    edge_path = PROJECT_ROOT / "data" / "raw" / "social_graph_train.csv"
    edges = pd.read_csv(edge_path, usecols=["from", "to"])
    endpoint_counts = pd.concat([edges["from"], edges["to"]]).value_counts()
    degree_counts = endpoint_counts.value_counts().sort_index()
    observed = pd.DataFrame(
        {
            "degree": degree_counts.index.astype(int),
            "probability": degree_counts.to_numpy() / degree_counts.sum(),
        }
    )

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    ax.scatter(observed["degree"], observed["probability"], s=18, alpha=0.7, color="#0b5cad", edgecolor="none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("Moltbook Degree Distribution", fontsize=17, pad=14)
    ax.set_xlabel("Degree k (log scale)")
    ax.set_ylabel("P(k) (log scale)")
    ax.grid(True, which="both", alpha=0.22, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    output_path = OUTPUT_DIR / "degree_distribution_loglog.png"
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _social_graph_degrees() -> pd.Series:
    """Return undirected social-graph degrees by counting graph endpoints."""
    edge_path = PROJECT_ROOT / "data" / "raw" / "social_graph_train.csv"
    edges = pd.read_csv(edge_path, usecols=["from", "to"])
    graph = nx.from_pandas_edgelist(edges, "from", "to", create_using=nx.Graph())
    graph.remove_edges_from(nx.selfloop_edges(graph))
    return pd.Series(dict(graph.degree()), name="degree")


def plot_degree_distribution_linear() -> Path:
    """Linear-scale degree histogram for presentation use."""
    degrees = _social_graph_degrees()
    clip_at = int(degrees.quantile(0.99))
    visible = degrees[degrees <= clip_at]
    hidden_count = int((degrees > clip_at).sum())
    max_degree = int(degrees.max())

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    bins = min(70, max(20, int(clip_at / 5)))
    ax.hist(
        visible,
        bins=bins,
        color="#0b5cad",
        edgecolor="white",
        linewidth=0.55,
        alpha=0.88,
    )

    ax.set_title("Moltbook Degree Distribution", fontsize=17, pad=14)
    ax.set_xlabel("Degree k")
    ax.set_ylabel("Number of agents")
    ax.grid(axis="y", alpha=0.22, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0, clip_at)

    ax.text(
        0.98,
        0.94,
        (
            f"Linear scale, clipped at 99th percentile\n"
            f"Visible agents: {len(visible):,} / {len(degrees):,}\n"
            f"Tail above x-axis: {hidden_count:,} agents\n"
            f"Max degree: {max_degree:,}"
        ),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        color="#2d2d2d",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#f5f8fa",
            "edgecolor": "#cbd5df",
            "alpha": 0.95,
        },
    )

    fig.tight_layout()
    output_path = OUTPUT_DIR / "degree_distribution_linear.png"
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_degree_distribution_linear_full() -> Path:
    """Full-range linear degree histogram, included for comparison."""
    degrees = _social_graph_degrees()

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    ax.hist(
        degrees,
        bins=90,
        color="#0b5cad",
        edgecolor="white",
        linewidth=0.45,
        alpha=0.88,
    )

    ax.set_title("Moltbook Degree Distribution (Full Linear Scale)", fontsize=17, pad=14)
    ax.set_xlabel("Degree k")
    ax.set_ylabel("Number of agents")
    ax.grid(axis="y", alpha=0.22, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    output_path = OUTPUT_DIR / "degree_distribution_linear_full.png"
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_sampled_network_overview() -> Path:
    """Draw a reproducible core-neighborhood sample of the Moltbook social graph."""
    edge_path = PROJECT_ROOT / "data" / "raw" / "social_graph_train.csv"
    agent_path = PROJECT_ROOT / "data" / "raw" / "agents_train.csv"
    png_path = OUTPUT_DIR / "sampled_network_overview.png"
    pdf_path = OUTPUT_DIR / "sampled_network_overview.pdf"

    random.seed(42)
    rng = np.random.default_rng(42)

    edges = pd.read_csv(edge_path)
    graph = nx.from_pandas_edgelist(
        edges,
        "from",
        "to",
        edge_attr="interactions",
        create_using=nx.Graph(),
    )
    graph.remove_edges_from(nx.selfloop_edges(graph))

    lcc_nodes = max(nx.connected_components(graph), key=len)
    lcc = graph.subgraph(lcc_nodes).copy()
    degree = dict(lcc.degree())
    ranked_nodes = sorted(degree, key=degree.get, reverse=True)
    anchors = ranked_nodes[:55]

    neighbor_pool = set()
    for node in anchors:
        neighbor_pool.update(lcc.neighbors(node))
    neighbor_pool.difference_update(anchors)
    neighbor_pool = list(neighbor_pool)

    weights = np.array([math.sqrt(max(degree.get(node, 1), 1)) for node in neighbor_pool], dtype=float)
    weights = weights / weights.sum()
    neighbor_sample = list(
        rng.choice(
            neighbor_pool,
            size=min(300, len(neighbor_pool)),
            replace=False,
            p=weights,
        )
    )

    sample_nodes = list(dict.fromkeys(anchors + neighbor_sample))
    sample_graph = lcc.subgraph(sample_nodes).copy()
    sample_graph = sample_graph.subgraph(max(nx.connected_components(sample_graph), key=len)).copy()

    if sample_graph.number_of_edges() > 2400:
        weighted_edges = [
            (source, target, sample_graph.edges[source, target].get("interactions", 1))
            for source, target in sample_graph.edges()
        ]
        weighted_edges.sort(key=lambda edge: edge[2], reverse=True)
        strong_edges = weighted_edges[:1500]
        weaker_edges = weighted_edges[1500:]
        random.Random(42).shuffle(weaker_edges)
        kept_edges = strong_edges + weaker_edges[:900]

        reduced = nx.Graph()
        reduced.add_nodes_from(sample_graph.nodes())
        for source, target, weight in kept_edges:
            reduced.add_edge(source, target, interactions=weight)
        sample_graph = reduced.subgraph(max(nx.connected_components(reduced), key=len)).copy()

    pagerank = nx.pagerank(lcc, alpha=0.85, weight="interactions")
    node_list = list(sample_graph.nodes())
    node_degrees = np.array([degree.get(node, 0) for node in node_list], dtype=float)
    node_pagerank = np.array([pagerank.get(node, 0.0) for node in node_list], dtype=float)
    node_color = np.log10(node_pagerank + 1e-7)

    position = nx.spring_layout(
        sample_graph,
        seed=42,
        k=0.34,
        iterations=240,
        weight="interactions",
    )

    try:
        agents = pd.read_csv(agent_path, usecols=["id", "name"])
        name_map = dict(zip(agents["id"], agents["name"]))
    except (FileNotFoundError, ValueError):
        name_map = {}

    def label_for(node: object) -> str:
        return str(name_map.get(node, node))[:18]

    fig, ax = plt.subplots(figsize=(16, 9), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    edge_weights = np.array(
        [
            sample_graph.edges[edge].get("interactions", 1)
            for edge in sample_graph.edges()
        ],
        dtype=float,
    )
    edge_widths = 0.12 + 1.0 * np.log1p(edge_weights) / max(
        1,
        np.log1p(edge_weights.max() if len(edge_weights) else 1),
    )
    nx.draw_networkx_edges(
        sample_graph,
        position,
        ax=ax,
        edge_color="#5f6f80",
        alpha=0.13,
        width=edge_widths,
    )

    node_sizes = 28 + 360 * np.log1p(node_degrees) / np.log1p(node_degrees.max())
    vmin, vmax = np.percentile(node_color, [7, 99])
    nodes = nx.draw_networkx_nodes(
        sample_graph,
        position,
        nodelist=node_list,
        ax=ax,
        node_size=node_sizes,
        node_color=node_color,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        linewidths=0.55,
        edgecolors="white",
        alpha=0.94,
    )

    top_label_nodes = sorted(sample_graph.nodes(), key=lambda node: pagerank.get(node, 0), reverse=True)[:9]
    label_position = {node: (position[node][0], position[node][1] + 0.018) for node in top_label_nodes}
    labels = {node: label_for(node) for node in top_label_nodes}
    label_texts = nx.draw_networkx_labels(
        sample_graph,
        label_position,
        labels=labels,
        font_size=8.2,
        font_weight="bold",
        font_color="#172535",
        ax=ax,
    )
    for text in label_texts.values():
        text.set_bbox(
            {
                "boxstyle": "round,pad=0.16",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.78,
            }
        )

    ax.set_title(
        "Moltbook Sampled Network Overview",
        fontsize=25,
        fontweight="bold",
        color="#1f4e79",
        pad=18,
    )
    ax.text(
        0.5,
        0.965,
        "Core-neighborhood sample from the LCC | Node size = degree | Node color = PageRank (log-scaled)",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=12.3,
        color="#4f6272",
    )

    summary = (
        f"Full graph: {graph.number_of_nodes():,} active nodes / {graph.number_of_edges():,} undirected edges\n"
        f"LCC: {lcc.number_of_nodes():,} nodes ({lcc.number_of_nodes() / graph.number_of_nodes() * 100:.2f}%)\n"
        f"Shown sample: {sample_graph.number_of_nodes():,} nodes / {sample_graph.number_of_edges():,} edges"
    )
    ax.text(
        0.018,
        0.035,
        summary,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.5,
        color="#2d2d2d",
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "#f5f8fa",
            "edgecolor": "#cbd5df",
            "alpha": 0.95,
        },
    )

    colorbar = fig.colorbar(nodes, ax=ax, fraction=0.024, pad=0.015)
    colorbar.set_label("PageRank (log)", fontsize=10.5)
    colorbar.ax.tick_params(labelsize=8)

    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(png_path, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path


def plot_link_prediction_performance() -> Path:
    """Bar chart comparing link prediction models by ROC AUC and MAP."""
    metrics_path = PROCESSED_DIR / "baseline_metrics.csv"
    metrics = pd.read_csv(metrics_path).sort_values("roc_auc", ascending=False)

    fig, ax = plt.subplots(figsize=(11, 6.2))
    y = range(len(metrics))
    ax.barh(y, metrics["roc_auc"], color="#0b5cad", label="ROC AUC")
    ax.scatter(metrics["map"], y, color="#e2a72e", s=46, label="MAP", zorder=3)
    ax.set_yticks(list(y))
    ax.set_yticklabels(metrics["model"])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Score")
    ax.set_title("Temporal Link Prediction Performance", fontsize=17, pad=14)
    ax.legend(frameon=False, loc="lower right")
    _style_axes(ax)

    fig.tight_layout()
    output_path = OUTPUT_DIR / "link_prediction_performance.png"
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_link_prediction_feature_importance() -> Path:
    """Horizontal bar chart for the strongest XGBoost link prediction features."""
    importance_path = PROCESSED_DIR / "feature_importance.csv"
    importance = pd.read_csv(importance_path).sort_values("importance", ascending=False).head(10)
    importance["feature"] = importance["feature"].str.replace("_", " ").str.title()

    fig, ax = plt.subplots(figsize=(10, 5.8))
    y = range(len(importance))
    ax.barh(y, importance["importance"], color="#4f8f6d", edgecolor="#222222", linewidth=0.7)
    ax.set_yticks(list(y))
    ax.set_yticklabels(importance["feature"])
    ax.invert_yaxis()
    ax.set_xlabel("Importance")
    ax.set_title("Top Link Prediction Features", fontsize=17, pad=14)
    _style_axes(ax)

    fig.tight_layout()
    output_path = OUTPUT_DIR / "link_prediction_feature_importance.png"
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_community_size_distribution() -> Path:
    """Presentation-ready chart for primary Leiden community sizes."""
    summary_path = PROCESSED_DIR / "community_summary.csv"
    summary = pd.read_csv(summary_path).sort_values("size", ascending=False).head(12)
    summary["community_label"] = "C" + summary["community"].astype(str)

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    bars = ax.bar(
        summary["community_label"],
        summary["size"],
        color="#0b5cad",
        edgecolor="#222222",
        linewidth=0.7,
    )
    ax.set_title("Largest Leiden Communities", fontsize=17, pad=14)
    ax.set_xlabel("Community")
    ax.set_ylabel("Node count")
    _style_axes(ax)

    max_size = summary["size"].max()
    for bar, value in zip(bars, summary["size"]):
        y = value + max_size * 0.015 if value >= 100 else max_size * 0.018
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y,
            f"{int(value):,}",
            ha="center",
            va="bottom",
            fontsize=9,
            rotation=0,
        )

    fig.tight_layout()
    output_path = OUTPUT_DIR / "community_size_distribution_presentation.png"
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _average_shortest_path_for_lcc(graph: nx.Graph) -> float:
    largest_nodes = max(nx.connected_components(graph), key=len)
    largest_component = graph.subgraph(largest_nodes).copy()
    return float(nx.average_shortest_path_length(largest_component))


def plot_course_network_model_examples() -> Path:
    """Draw the three course network models side-by-side."""
    node_count = 70
    random_graph = nx.gnm_random_graph(node_count, 140, seed=42)
    preferential_attachment = nx.barabasi_albert_graph(node_count, 2, seed=42)
    small_world = nx.watts_strogatz_graph(node_count, 4, 0.1, seed=42)
    models = [
        ("Random graph model\n(Erdos-Renyi)", random_graph),
        ("Preferential attachment model\n(Barabasi-Albert)", preferential_attachment),
        ("Small-world model\n(Watts-Strogatz)", small_world),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2))
    for ax, (title, graph) in zip(axes, models):
        degrees = dict(graph.degree())
        node_sizes = [42 + degrees[node] * 18 for node in graph.nodes()]
        node_colors = [degrees[node] for node in graph.nodes()]
        pos = nx.spring_layout(graph, seed=12, k=0.45, iterations=80)
        nx.draw_networkx_edges(graph, pos, ax=ax, edge_color="#b8b8b8", alpha=0.45, width=0.8)
        nx.draw_networkx_nodes(
            graph,
            pos,
            ax=ax,
            node_size=node_sizes,
            node_color=node_colors,
            cmap=plt.cm.Blues,
            edgecolors="#222222",
            linewidths=0.35,
            alpha=0.95,
        )
        ax.set_title(title, fontsize=14, pad=10)
        ax.axis("off")

    fig.suptitle("ER, BA, and WS Network Models", fontsize=18)
    fig.tight_layout()
    output_path = OUTPUT_DIR / "course_network_models.png"
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_course_model_metrics_comparison() -> Path:
    """Compare Moltbook against ER, BA, and WS using generated-model metrics."""
    metrics = _load_small_world_course_metrics()

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    colors = ["#0b5cad", "#8d8d8d", "#4f8f6d", "#e2a72e"]

    axes[0].bar(metrics["label"], metrics["average_clustering"], color=colors, edgecolor="#222222", linewidth=0.7)
    axes[0].set_title("Clustering", fontsize=15, pad=12)
    axes[0].set_ylabel("Average clustering coefficient")
    _style_axes(axes[0])

    axes[1].bar(metrics["label"], metrics["sample_average_shortest_path"], color=colors, edgecolor="#222222", linewidth=0.7)
    axes[1].set_title("Path Length", fontsize=15, pad=12)
    axes[1].set_ylabel("Average shortest path length")
    _style_axes(axes[1])

    fig.suptitle("Moltbook Compared With ER, BA, and WS Models", fontsize=18)
    fig.tight_layout()
    output_path = OUTPUT_DIR / "course_model_metrics_comparison.png"
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_activity_timeline() -> Path:
    """Line chart showing daily posts and comments over time with dual y-axes."""
    timeline_path = PROJECT_ROOT / "data" / "raw" / "activity_timeline_train.csv"
    df = pd.read_csv(timeline_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    fig, ax = plt.subplots(figsize=(11, 5.8))

    # Plot posts (primary y-axis)
    color_posts = "#0b5cad"
    line_posts = ax.plot(df["date"], df["posts"], label="Daily Posts", color=color_posts, linewidth=2.2)
    ax.set_ylabel("Daily Posts Volume", color=color_posts, fontsize=12)
    ax.tick_params(axis="y", labelcolor=color_posts)

    # Create a secondary y-axis for comments/replies
    ax2 = ax.twinx()
    color_comments = "#e2a72e"
    line_comments = ax2.plot(df["date"], df["comments"], label="Daily Comments", color=color_comments, linewidth=2.2, linestyle="--")
    ax2.set_ylabel("Daily Comments Volume", color=color_comments, fontsize=12)
    ax2.tick_params(axis="y", labelcolor=color_comments)

    # Combine legends
    lines = line_posts + line_comments
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.8)

    ax.set_title("Moltbook Daily Activity Timeline", fontsize=17, pad=14)
    ax.set_xlabel("Date", fontsize=12)

    # Grid and spines styling
    ax.grid(True, axis="both", alpha=0.15, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)

    fig.tight_layout()
    output_path = OUTPUT_DIR / "activity_timeline_presentation.png"
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    generated = [
        plot_small_world_clustering(),
        plot_small_world_summary(),
        plot_generative_model_clustering(),
        plot_degree_distribution_loglog(),
        plot_degree_distribution_linear(),
        plot_degree_distribution_linear_full(),
        plot_sampled_network_overview(),
        plot_link_prediction_performance(),
        plot_link_prediction_feature_importance(),
        plot_community_size_distribution(),
        plot_course_network_model_examples(),
        plot_course_model_small_world_comparison(),
        plot_course_model_metrics_comparison(),
        plot_activity_timeline(),
    ]
    for path in generated:
        print(path)


if __name__ == "__main__":
    main()
