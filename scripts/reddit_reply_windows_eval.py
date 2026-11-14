from pathlib import Path
import time
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.pipeline import link_prediction, reddit_reply, split


DAYS_LIST = [30, 90, 180, 365]
MAX_DAYS = max(DAYS_LIST)
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = DATA_DIR / "processed" / "reddit_reply_windows"
OUT_DIR.mkdir(parents=True, exist_ok=True)

reply_dir = DATA_DIR / "reddit_reply"
discovered = reddit_reply._discover_edge_source(reply_dir)
if discovered is None:
    raise SystemExit("No Reddit Reply edge source found under data/reddit_reply")
path, member_name, source_factory = discovered
print({"raw_path": str(path), "raw_member": member_name}, flush=True)

start = time.time()
min_ts = reddit_reply._find_min_timestamp(source_factory)
if min_ts is None:
    raise SystemExit("No valid timestamps found")
max_ts = min_ts + MAX_DAYS * 24 * 60 * 60
print({"min_timestamp": min_ts, "max_days": MAX_DAYS}, flush=True)
print("first pass seconds", round(time.time() - start, 2), flush=True)

rows = []
scanned = 0
kept = 0
start = time.time()
for line in source_factory():
    parsed = reddit_reply._parse_edge_line(line)
    if parsed is None:
        continue
    scanned += 1
    source, target, ts = parsed
    if ts < min_ts or ts >= max_ts or source == target:
        continue
    dt = reddit_reply._timestamp_to_datetime(ts)
    rows.append(
        {
            "source": source,
            "target": target,
            "timestamp": dt.strftime("%Y-%m-%dT%H:%M:%S.%f%z"),
            "interaction_type": "reddit_reply",
            "post_id": pd.NA,
            "comment_id": pd.NA,
            "_ts": ts,
        }
    )
    kept += 1
print(
    {"scanned": scanned, "kept_max_window": kept, "collect_seconds": round(time.time() - start, 2)},
    flush=True,
)

all_events = pd.DataFrame(rows)
results = []
for days in DAYS_LIST:
    cutoff = min_ts + days * 24 * 60 * 60
    events = all_events[all_events["_ts"] < cutoff].drop(columns=["_ts"]).copy()
    window_dir = OUT_DIR / f"{days}d"
    window_dir.mkdir(parents=True, exist_ok=True)
    events.to_csv(window_dir / "interaction_events.csv", index=False)

    train_edges, test_edges, split_summary = split.split_interaction_events_by_time(events)
    eval_scores, candidate_scores, metrics, model_summary, baseline_metrics, feature_importance = link_prediction.run_temporal_link_prediction(
        train_edges=train_edges,
        test_edges=test_edges,
        max_candidates_per_node=50,
    )

    train_edges.to_csv(window_dir / "edges_train.csv", index=False)
    test_edges.to_csv(window_dir / "edges_test.csv", index=False)
    eval_scores.to_csv(window_dir / "link_scores.csv", index=False)
    baseline_metrics.to_csv(window_dir / "baseline_metrics.csv", index=False)
    feature_importance.to_csv(window_dir / "feature_importance.csv", index=False)
    candidate_scores.head(100).to_csv(window_dir / "top_k_predictions.csv", index=False)

    summary = {
        **split_summary,
        **model_summary,
        "window_days": days,
        "events_extracted": len(events),
    }
    pd.Series(metrics).to_json(window_dir / "link_metrics.json")
    pd.Series(summary).to_json(window_dir / "link_prediction_summary.json")

    row = {"window_days": days, **metrics, **summary}
    results.append(row)
    print(row, flush=True)

results_df = pd.DataFrame(results)
results_df["auc_map_mean"] = results_df[["roc_auc", "map"]].mean(axis=1)
results_df.to_csv(OUT_DIR / "reddit_reply_window_comparison.csv", index=False)
print("RESULT_TABLE")
print(results_df.to_string(index=False))
