"""Link prediction training and evaluation utilities."""

from __future__ import annotations

import random
from typing import Iterable

import numpy as np
import pandas as pd
import networkx as nx
try:
    import xgboost as xgb  # type: ignore[import-not-found]
except ModuleNotFoundError:
    xgb = None

from . import compute


FEATURE_COLUMNS = [
    "common_neighbors",
    "jaccard",
    "adamic_adar",
    "resource_allocation",
    "preferential_attachment",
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
]

BASELINE_MODEL_NAMES = {
    "common_neighbors": "Common Neighbors",
    "jaccard": "Jaccard",
    "adamic_adar": "Adamic-Adar",
    "resource_allocation": "Resource Allocation",
    "preferential_attachment": "Preferential Attachment",
    "salton_index": "Salton Index",
    "sorensen_index": "Sorensen Index",
    "hpi": "Hub Promoted Index",
    "hdi": "Hub Depressed Index",
    "lhn_index": "Leicht-Holme-Newman",
}


def _normalize_pair(source: object, target: object) -> tuple[object, object]:
    if str(source) > str(target):
        return target, source
    return source, target


def _edge_set(edges_df: pd.DataFrame, source_col: str, target_col: str) -> set[tuple[object, object]]:
    return {
        _normalize_pair(source, target)
        for source, target in zip(edges_df[source_col], edges_df[target_col])
    }


def _sample_negative_edges(
    graph: nx.Graph,
    num_samples: int,
    exclude_edges: Iterable[tuple[object, object]],
    seed: int,
) -> pd.DataFrame:
    if num_samples <= 0:
        return pd.DataFrame({"from": [], "to": []})

    excluded = set(exclude_edges)
    collected: set[tuple[object, object]] = set()
    attempts = 0
    max_attempts = 10

    while len(collected) < num_samples and attempts < max_attempts:
        remaining = num_samples - len(collected)
        batch = compute.sample_negative_edges(
            graph,
            num_samples=max(remaining * 2, remaining),
            seed=seed + attempts,
        )
        for source, target in zip(batch["from"], batch["to"]):
            pair = _normalize_pair(source, target)
            if pair in excluded or pair in collected:
                continue
            collected.add(pair)
            if len(collected) >= num_samples:
                break
        attempts += 1

    if not collected:
        return pd.DataFrame({"from": [], "to": []})

    from_nodes, to_nodes = zip(*sorted(collected))
    return pd.DataFrame({"from": from_nodes, "to": to_nodes})


def _sample_two_hop_negative_edges(
    graph: nx.Graph,
    num_samples: int,
    exclude_edges: Iterable[tuple[object, object]],
    seed: int,
) -> pd.DataFrame:
    """Sample hard negatives from two-hop non-edges."""
    if num_samples <= 0:
        return pd.DataFrame({"from": [], "to": []})

    nodes = list(graph.nodes)
    if not nodes:
        return pd.DataFrame({"from": [], "to": []})

    excluded = set(exclude_edges)
    collected: set[tuple[object, object]] = set()
    degrees = dict(graph.degree())
    weights = [float(degrees.get(node, 0)) for node in nodes]
    total_weight = sum(weights)
    if total_weight == 0:
        weights = None

    rng = random.Random(seed)
    attempts = 0
    max_attempts = max(num_samples * 50, 1000)
    while len(collected) < num_samples and attempts < max_attempts:
        attempts += 1
        if weights is None:
            source = rng.choice(nodes)
        else:
            source = rng.choices(nodes, weights=weights, k=1)[0]

        neighbors = list(graph.neighbors(source))
        if not neighbors:
            continue
        middle = rng.choice(neighbors)
        two_hop_neighbors = list(graph.neighbors(middle))
        if not two_hop_neighbors:
            continue
        target = rng.choice(two_hop_neighbors)
        if source == target or graph.has_edge(source, target):
            continue

        pair = _normalize_pair(source, target)
        if pair in excluded or pair in collected:
            continue
        collected.add(pair)

    if not collected:
        return pd.DataFrame({"from": [], "to": []})

    from_nodes, to_nodes = zip(*sorted(collected))
    return pd.DataFrame({"from": from_nodes, "to": to_nodes})


def _sample_mixed_negative_edges(
    graph: nx.Graph,
    positive_count: int,
    exclude_edges: Iterable[tuple[object, object]],
    seed: int,
    negative_ratio: float = 1.0,
    hard_negative_fraction: float = 0.0,
) -> pd.DataFrame:
    """Sample a mix of two-hop hard negatives and degree-weighted random negatives."""
    target_total = int(round(positive_count * negative_ratio))
    if target_total <= 0:
        return pd.DataFrame({"from": [], "to": []})

    hard_target = int(round(target_total * hard_negative_fraction))
    hard_negatives = _sample_two_hop_negative_edges(
        graph,
        hard_target,
        exclude_edges,
        seed=seed,
    )

    used_edges = set(exclude_edges)
    if not hard_negatives.empty:
        used_edges.update(_edge_set(hard_negatives, "from", "to"))

    random_target = target_total - len(hard_negatives)
    random_negatives = _sample_negative_edges(
        graph,
        random_target,
        used_edges,
        seed=seed + 1000,
    )

    negatives = pd.concat([hard_negatives, random_negatives], ignore_index=True)
    if len(negatives) < target_total:
        used_edges.update(_edge_set(random_negatives, "from", "to"))
        fill_negatives = _sample_negative_edges(
            graph,
            target_total - len(negatives),
            used_edges,
            seed=seed + 2000,
        )
        negatives = pd.concat([negatives, fill_negatives], ignore_index=True)

    return negatives.drop_duplicates(ignore_index=True)


def build_labeled_features(
    graph: nx.Graph,
    positive_edges: pd.DataFrame,
    negative_edges: pd.DataFrame,
    source_col: str = "from",
    target_col: str = "to",
) -> pd.DataFrame:
    positive_features = compute.compute_link_prediction_features(
        graph, positive_edges, source_col=source_col, target_col=target_col
    )
    positive_features["label"] = 1

    negative_features = compute.compute_link_prediction_features(
        graph, negative_edges, source_col=source_col, target_col=target_col
    )
    negative_features["label"] = 0

    return pd.concat([positive_features, negative_features], ignore_index=True)


def train_xgboost_classifier(
    labeled_features: pd.DataFrame,
    seed: int = 42,
) -> object:
    if xgb is None:
        raise ModuleNotFoundError(
            "xgboost is required for link prediction training. Install with pip install xgboost."
        )
    model = xgb.XGBClassifier(
        objective="binary:logistic",
        random_state=seed,
        eval_metric="logloss",
    )
    model.fit(labeled_features[FEATURE_COLUMNS], labeled_features["label"])
    return model


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        average_rank = (i + j + 2) / 2.0
        ranks[order[i : j + 1]] = average_rank
        i = j + 1
    return ranks


def roc_auc_score(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    positives = y_true == 1
    n_pos = int(np.sum(positives))
    n_neg = int(np.sum(~positives))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _rankdata(y_scores)
    rank_sum = float(np.sum(ranks[positives]))
    return (rank_sum - (n_pos * (n_pos + 1) / 2.0)) / (n_pos * n_neg)


def precision_recall_at_k(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    k: int,
) -> tuple[float, float]:
    if len(y_true) == 0:
        return 0.0, 0.0
    k = min(k, len(y_true))
    order = np.argsort(y_scores)[::-1][:k]
    hits = float(np.sum(y_true[order] == 1))
    precision = hits / k if k else 0.0
    total_pos = float(np.sum(y_true == 1))
    recall = hits / total_pos if total_pos else 0.0
    return precision, recall


def mean_average_precision(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    total_pos = float(np.sum(y_true == 1))
    if total_pos == 0:
        return 0.0
    order = np.argsort(y_scores)[::-1]
    y_sorted = y_true[order]
    precisions = []
    hits = 0
    for idx, value in enumerate(y_sorted, start=1):
        if value == 1:
            hits += 1
            precisions.append(hits / idx)
    return float(np.sum(precisions) / total_pos)


def evaluate_link_prediction(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    k: int = 100,
) -> dict[str, float]:
    precision, recall = precision_recall_at_k(y_true, y_scores, k)
    return {
        "roc_auc": roc_auc_score(y_true, y_scores),
        "precision_at_k": precision,
        "recall_at_k": recall,
        "map": mean_average_precision(y_true, y_scores),
    }


def _empty_baseline_metrics(include_xgboost: bool = True) -> pd.DataFrame:
    rows = [
        {
            "model": model_name,
            "roc_auc": float("nan"),
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "map": 0.0,
        }
        for model_name in BASELINE_MODEL_NAMES.values()
    ]
    if include_xgboost:
        rows.append(
            {
                "model": "XGBoost",
                "roc_auc": float("nan"),
                "precision_at_k": 0.0,
                "recall_at_k": 0.0,
                "map": 0.0,
            }
        )
    return pd.DataFrame(rows)


def empty_feature_importance() -> pd.DataFrame:
    """Return the stable feature-importance schema with no rows."""
    return pd.DataFrame({"feature": [], "importance": []})


def evaluate_baseline_metrics(
    labeled_features: pd.DataFrame,
    k: int = 100,
) -> pd.DataFrame:
    """Evaluate heuristic link-prediction scores on the labeled test set."""
    if labeled_features.empty or labeled_features["label"].nunique() < 2:
        return _empty_baseline_metrics(include_xgboost=False)

    y_true = labeled_features["label"].to_numpy()
    rows = []
    for feature, model_name in BASELINE_MODEL_NAMES.items():
        metrics = evaluate_link_prediction(
            y_true,
            labeled_features[feature].to_numpy(dtype=float),
            k=k,
        )
        rows.append({"model": model_name, **metrics})
    return pd.DataFrame(rows)


def feature_importance_from_model(model: object | None) -> pd.DataFrame:
    """Extract XGBoost feature importances when the trained model exposes them."""
    if model is None or not hasattr(model, "feature_importances_"):
        return empty_feature_importance()
    importances = getattr(model, "feature_importances_")
    return pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance": [float(value) for value in importances],
        }
    )


def run_link_prediction(
    train_edges: pd.DataFrame,
    test_edges: pd.DataFrame,
    seed: int = 42,
    k: int = 100,
    skip_xgboost: bool = False,
    negative_ratio: float = 1.0,
    hard_negative_fraction: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, float]]:
    if skip_xgboost or xgb is None:
        empty_scores = pd.DataFrame({"from": [], "to": [], "label": [], "score": []})
        return (
            empty_scores,
            {
                "roc_auc": float("nan"),
                "precision_at_k": 0.0,
                "recall_at_k": 0.0,
                "map": 0.0,
            },
        )
    if train_edges.empty:
        empty_scores = pd.DataFrame({"from": [], "to": [], "label": [], "score": []})
        return (
            empty_scores,
            {
                "roc_auc": float("nan"),
                "precision_at_k": 0.0,
                "recall_at_k": 0.0,
                "map": 0.0,
            },
        )

    train_graph = compute.build_train_graph(train_edges)
    train_excluded = _edge_set(train_edges, "from", "to")
    train_negatives = _sample_mixed_negative_edges(
        train_graph,
        len(train_edges),
        train_excluded,
        seed,
        negative_ratio=negative_ratio,
        hard_negative_fraction=hard_negative_fraction,
    )
    labeled_train = build_labeled_features(train_graph, train_edges, train_negatives)

    if labeled_train.empty:
        empty_scores = pd.DataFrame({"from": [], "to": [], "label": [], "score": []})
        return (
            empty_scores,
            {
                "roc_auc": float("nan"),
                "precision_at_k": 0.0,
                "recall_at_k": 0.0,
                "map": 0.0,
            },
        )

    model = train_xgboost_classifier(labeled_train, seed=seed)

    test_excluded = set(train_excluded)
    if not test_edges.empty:
        test_excluded.update(_edge_set(test_edges, "from", "to"))
    test_negatives = _sample_mixed_negative_edges(
        train_graph,
        len(test_edges),
        test_excluded,
        seed + 1,
        negative_ratio=negative_ratio,
        hard_negative_fraction=hard_negative_fraction,
    )
    labeled_test = build_labeled_features(train_graph, test_edges, test_negatives)
    if labeled_test.empty:
        empty_scores = pd.DataFrame({"from": [], "to": [], "label": [], "score": []})
        return (
            empty_scores,
            {
                "roc_auc": float("nan"),
                "precision_at_k": 0.0,
                "recall_at_k": 0.0,
                "map": 0.0,
            },
        )

    scores = model.predict_proba(labeled_test[FEATURE_COLUMNS])[:, 1]  # type: ignore[call-arg]
    metrics = evaluate_link_prediction(labeled_test["label"].to_numpy(), scores, k=k)
    scores_df = pd.DataFrame(
        {
            "from": labeled_test["from"].to_numpy(),
            "to": labeled_test["to"].to_numpy(),
            "label": labeled_test["label"].to_numpy(),
            "score": scores,
        }
    )
    return scores_df, metrics


def _empty_scores() -> pd.DataFrame:
    return pd.DataFrame({"from": [], "to": [], "label": [], "score": []})


def _empty_metrics() -> dict[str, float]:
    return {
        "roc_auc": float("nan"),
        "precision_at_k": 0.0,
        "recall_at_k": 0.0,
        "map": 0.0,
    }


def run_temporal_link_prediction(
    train_edges: pd.DataFrame,
    test_edges: pd.DataFrame,
    seed: int = 42,
    k: int = 100,
    skip_xgboost: bool = False,
    max_candidates_per_node: int | None = 50,
    negative_ratio: float = 1.0,
    hard_negative_fraction: float = 0.0,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict[str, float],
    dict[str, object],
    pd.DataFrame,
    pd.DataFrame,
]:
    """Train on temporal train edges, evaluate future new links, and score two-hop candidates."""
    summary: dict[str, object] = {
        "model_status": "ready",
        "candidate_count": 0,
        "evaluation_rows": 0,
        "evaluation_positive_rate": 0.0,
        "candidate_positive_rate": 0.0,
        "negative_ratio": float(negative_ratio),
        "hard_negative_fraction": float(hard_negative_fraction),
        "train_negative_edges": 0,
        "test_negative_edges": 0,
    }

    if train_edges.empty:
        summary["model_status"] = "no_train_edges"
        return (
            _empty_scores(),
            _empty_scores(),
            _empty_metrics(),
            summary,
            _empty_baseline_metrics(),
            empty_feature_importance(),
        )

    train_graph = compute.build_train_graph(train_edges)
    train_excluded = _edge_set(train_edges, "from", "to")
    train_negatives = _sample_mixed_negative_edges(
        train_graph,
        len(train_edges),
        train_excluded,
        seed,
        negative_ratio=negative_ratio,
        hard_negative_fraction=hard_negative_fraction,
    )
    summary["train_negative_edges"] = int(len(train_negatives))
    labeled_train = build_labeled_features(train_graph, train_edges, train_negatives)
    if labeled_train.empty or labeled_train["label"].nunique() < 2:
        summary["model_status"] = "insufficient_training_labels"
        return (
            _empty_scores(),
            _empty_scores(),
            _empty_metrics(),
            summary,
            _empty_baseline_metrics(),
            empty_feature_importance(),
        )

    test_excluded = set(train_excluded)
    if not test_edges.empty:
        test_excluded.update(_edge_set(test_edges, "from", "to"))
    test_negatives = _sample_mixed_negative_edges(
        train_graph,
        len(test_edges),
        test_excluded,
        seed + 1,
        negative_ratio=negative_ratio,
        hard_negative_fraction=hard_negative_fraction,
    )
    summary["test_negative_edges"] = int(len(test_negatives))
    labeled_test = build_labeled_features(train_graph, test_edges, test_negatives)
    baseline_metrics = evaluate_baseline_metrics(labeled_test, k=k)
    if not labeled_test.empty:
        summary["evaluation_positive_rate"] = float(labeled_test["label"].mean())

    if skip_xgboost:
        summary["model_status"] = "skipped_by_env"
        xgb_metrics = _empty_metrics()
        baseline_metrics = pd.concat(
            [baseline_metrics, pd.DataFrame([{"model": "XGBoost", **xgb_metrics}])],
            ignore_index=True,
        )
        return (
            _empty_scores(),
            _empty_scores(),
            xgb_metrics,
            summary,
            baseline_metrics,
            empty_feature_importance(),
        )
    if xgb is None:
        summary["model_status"] = "xgboost_missing"
        xgb_metrics = _empty_metrics()
        baseline_metrics = pd.concat(
            [baseline_metrics, pd.DataFrame([{"model": "XGBoost", **xgb_metrics}])],
            ignore_index=True,
        )
        return (
            _empty_scores(),
            _empty_scores(),
            xgb_metrics,
            summary,
            baseline_metrics,
            empty_feature_importance(),
        )

    model = train_xgboost_classifier(labeled_train, seed=seed)
    feature_importance = feature_importance_from_model(model)

    if labeled_test.empty or labeled_test["label"].nunique() < 2:
        eval_scores = _empty_scores()
        metrics = _empty_metrics()
        summary["model_status"] = "insufficient_evaluation_labels"
    else:
        test_scores = model.predict_proba(labeled_test[FEATURE_COLUMNS])[:, 1]  # type: ignore[call-arg]
        metrics = evaluate_link_prediction(labeled_test["label"].to_numpy(), test_scores, k=k)
        eval_scores = pd.DataFrame(
            {
                "from": labeled_test["from"].to_numpy(),
                "to": labeled_test["to"].to_numpy(),
                "label": labeled_test["label"].to_numpy(),
                "score": test_scores,
            }
        )
        summary["evaluation_rows"] = int(len(eval_scores))
    baseline_metrics = pd.concat(
        [baseline_metrics, pd.DataFrame([{"model": "XGBoost", **metrics}])],
        ignore_index=True,
    )

    candidates = compute.generate_two_hop_candidates(
        train_graph,
        max_per_node=max_candidates_per_node,
    )
    if candidates.empty:
        candidate_scores = _empty_scores()
    else:
        candidate_features = compute.compute_link_prediction_features(train_graph, candidates)
        scores = model.predict_proba(candidate_features[FEATURE_COLUMNS])[:, 1]  # type: ignore[call-arg]
        test_pairs = _edge_set(test_edges, "from", "to") if not test_edges.empty else set()
        labels = [
            1 if _normalize_pair(source, target) in test_pairs else 0
            for source, target in zip(candidate_features["from"], candidate_features["to"])
        ]
        candidate_scores = pd.DataFrame(
            {
                "from": candidate_features["from"].to_numpy(),
                "to": candidate_features["to"].to_numpy(),
                "label": labels,
                "score": scores,
            }
        ).sort_values("score", ascending=False, ignore_index=True)
    summary["candidate_count"] = int(len(candidate_scores))
    if not candidate_scores.empty:
        summary["candidate_positive_rate"] = float(candidate_scores["label"].mean())
    return eval_scores, candidate_scores, metrics, summary, baseline_metrics, feature_importance
