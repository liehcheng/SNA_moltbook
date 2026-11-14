"""Build temporal interaction events from Moltbook posts_full records."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


EVENT_COLUMNS = [
    "source",
    "target",
    "timestamp",
    "interaction_type",
    "post_id",
    "comment_id",
]


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    try:
        return bool(value != value)
    except Exception:
        return False


def extract_author_name(author_value: object) -> str | None:
    """Extract a stable Moltbook agent name from dict or serialized author data."""
    if _is_missing(author_value):
        return None

    if isinstance(author_value, dict):
        name = author_value.get("name")
        return str(name).strip() if name else None

    if isinstance(author_value, str):
        text = author_value.strip()
        if not text:
            return None

        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(text)
            except Exception:
                parsed = None
            if isinstance(parsed, dict):
                name = parsed.get("name")
                if name:
                    return str(name).strip()

        match = re.search(r"['\"]name['\"]\s*:\s*['\"]([^'\"]+)['\"]", text)
        if match:
            return match.group(1).strip()

        return text

    text = str(author_value).strip()
    return text or None


def _coerce_comments(comments_value: object) -> list[dict[str, Any]]:
    if _is_missing(comments_value):
        return []
    if isinstance(comments_value, list):
        return [comment for comment in comments_value if isinstance(comment, dict)]
    if isinstance(comments_value, str):
        text = comments_value.strip()
        if not text:
            return []
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(text)
            except Exception:
                parsed = None
            if isinstance(parsed, list):
                return [comment for comment in parsed if isinstance(comment, dict)]
    return []


def _empty_events() -> pd.DataFrame:
    return pd.DataFrame({column: [] for column in EVENT_COLUMNS})


def extract_interaction_events(
    posts: Iterable[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Extract timestamped commenter->author and replier->parent-author events."""
    records: list[dict[str, object]] = []
    comment_authors: dict[str, str] = {}
    pending: list[tuple[dict[str, Any], str | None, str | None, str | None]] = []
    summary = {
        "posts_seen": 0,
        "comments_seen": 0,
        "events_extracted": 0,
        "dropped_missing_author": 0,
        "dropped_missing_timestamp": 0,
        "dropped_self_loop": 0,
    }

    def collect_comments(
        comments: list[dict[str, Any]],
        post_id: str | None,
        post_author: str | None,
        parent_author: str | None = None,
    ) -> None:
        for comment in comments:
            summary["comments_seen"] += 1
            author = extract_author_name(comment.get("author"))
            comment_id = comment.get("id")
            if author and comment_id:
                comment_authors[str(comment_id)] = author
            pending.append((comment, post_id, post_author, parent_author))
            collect_comments(_coerce_comments(comment.get("replies")), post_id, post_author, author)

    from tqdm import tqdm

    print(f"Collecting comments from {len(posts)} posts...")
    for post in tqdm(posts, desc="Scanning posts"):
        summary["posts_seen"] += 1
        post_id = str(post.get("id")) if post.get("id") else None
        post_author = extract_author_name(post.get("author"))
        collect_comments(_coerce_comments(post.get("comments")), post_id, post_author)

    print(f"Extracting interaction events from {len(pending)} comment records...")
    for comment, post_id, post_author, nested_parent_author in tqdm(pending, desc="Processing events"):
        source = extract_author_name(comment.get("author"))
        timestamp = comment.get("created_at")
        parent_id = comment.get("parent_id")
        parent_author = comment_authors.get(str(parent_id)) if parent_id else None
        target = parent_author or nested_parent_author or post_author
        interaction_type = "reply_to_comment" if parent_author or nested_parent_author else "comment_on_post"

        if not source or not target:
            summary["dropped_missing_author"] += 1
            continue
        if _is_missing(timestamp):
            summary["dropped_missing_timestamp"] += 1
            continue
        if str(source) == str(target):
            summary["dropped_self_loop"] += 1
            continue

        records.append(
            {
                "source": source,
                "target": target,
                "timestamp": timestamp,
                "interaction_type": interaction_type,
                "post_id": comment.get("post_id") or post_id,
                "comment_id": comment.get("id"),
            }
        )

    events = pd.DataFrame(records, columns=EVENT_COLUMNS)
    if not events.empty:
        events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True, errors="coerce")
        missing_timestamp = events["timestamp"].isna()
        summary["dropped_missing_timestamp"] += int(missing_timestamp.sum())
        events = events.loc[~missing_timestamp].copy()
        events["timestamp"] = events["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S.%f%z")
        events = events.sort_values("timestamp").reset_index(drop=True)

    summary["events_extracted"] = int(len(events))
    return events if not events.empty else _empty_events(), summary


def export_interaction_events(
    output_dir: Path,
    events_df: pd.DataFrame,
    filename: str = "interaction_events.csv",
) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    path = output_path / filename
    events_df.to_csv(path, index=False)
    return path


def build_interaction_events_from_huggingface(
    output_dir: Path,
    dataset_name: str = "takschdube/moltbook-dataset",
    config: str = "posts_full",
    split: str = "train",
    max_posts: int | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Stream posts_full from Hugging Face and write interaction_events.csv."""
    from datasets import load_dataset
    from tqdm import tqdm

    dataset = load_dataset(
        dataset_name,
        config,
        split=split,
        streaming=True,
        trust_remote_code=True,
    )
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    event_path = output_path / "interaction_events.csv"
    event_path.unlink(missing_ok=True)
    summary_total = {
        "posts_seen": 0,
        "comments_seen": 0,
        "events_extracted": 0,
        "dropped_missing_author": 0,
        "dropped_missing_timestamp": 0,
        "dropped_self_loop": 0,
    }
    batch: list[dict[str, Any]] = []
    batch_size = 1000
    wrote_header = False

    print(f"Streaming posts from Hugging Face (max_posts={max_posts or 'All'})...")
    progress = tqdm(total=max_posts, desc="Downloading posts")

    def flush_batch() -> None:
        nonlocal batch, wrote_header
        if not batch:
            return
        events, summary = extract_interaction_events(batch)
        for key in summary_total:
            summary_total[key] += int(summary.get(key, 0))
        events.to_csv(event_path, index=False, mode="a", header=not wrote_header)
        wrote_header = True
        batch = []

    for index, post in enumerate(dataset):
        if max_posts is not None and index >= max_posts:
            break
        batch.append(dict(post))
        progress.update(1)
        if len(batch) >= batch_size:
            flush_batch()
    progress.close()
    flush_batch()

    if not event_path.exists():
        export_interaction_events(output_dir, _empty_events())
    return _empty_events(), summary_total
