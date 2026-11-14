from datasets import load_dataset
import os
from pathlib import Path

from src.pipeline import interaction_events

project_root = Path(__file__).resolve().parent
data_dir = project_root / "data"
raw_dir = data_dir / "raw"
raw_dir.mkdir(parents=True, exist_ok=True)

configs = ["posts", "submolts", "agents", "social_graph", "reply_graph", "activity_timeline", "submolt_stats"]
print(f"Loading configs: {configs}")

for config in configs:
    print(f"\nLoading '{config}'...", end=" ", flush=True)
    try:
        ds = load_dataset("takschdube/moltbook-dataset", config, trust_remote_code=True)
        for subset_name, subset_data in ds.items():
            filepath = raw_dir / f"{config}_{subset_name}.csv"
            print(f"({len(subset_data)} rows)", end=" ", flush=True)
            subset_data.to_csv(filepath, index=False)
            print(f"-> {config}_{subset_name}.csv", flush=True)
    except Exception as e:
        print(f"FAILED: {e}")

if os.getenv("DOWNLOAD_POSTS_FULL") == "1":
    print("\nStreaming posts_full into processed interaction_events.csv...", flush=True)
    processed_dir = data_dir / "processed"
    max_posts_env = os.getenv("POSTS_FULL_MAX_POSTS")
    max_posts = int(max_posts_env) if max_posts_env else None
    try:
        _, summary = interaction_events.build_interaction_events_from_huggingface(
            processed_dir,
            max_posts=max_posts,
        )
        print(f"interaction_events.csv rows: {summary.get('events_extracted', 0)}")
    except Exception as e:
        print(f"posts_full streaming FAILED: {e}")

print("\nDone.")
