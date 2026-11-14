"""Data loading helpers for the SNA pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


DATA_FILES = {
    "agents": "agents_train.csv",
    "posts": "posts_train.csv",
    "social_graph": "social_graph_train.csv",
    "reply_graph": "reply_graph_train.csv",
    "submolts": "submolts_train.csv",
    "submolt_stats": "submolt_stats_train.csv",
    "activity_timeline": "activity_timeline_train.csv",
}


def project_root() -> Path:
    """Return the repository root."""
    return Path(__file__).resolve().parents[2]


def data_root() -> Path:
    """Return the canonical data directory."""
    return project_root() / "data"


def _dedupe_paths(paths: list[Path]) -> list[Path]:
    seen: set[Path] = set()
    unique_paths: list[Path] = []
    for path in paths:
        resolved = path.resolve() if path.exists() else path.absolute()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique_paths.append(path)
    return unique_paths


def candidate_data_dirs(base_dir: Path | None = None) -> list[Path]:
    """Return source-data directories in compatibility order."""
    if base_dir is None:
        root = data_root()
        return [root / "raw", root]

    supplied = Path(base_dir)
    if supplied.name == "raw":
        candidates = [supplied, supplied.parent]
    elif supplied.name == "data":
        candidates = [supplied / "raw", supplied]
    else:
        candidates = [
            supplied / "data" / "raw",
            supplied / "data",
            supplied / "raw",
            supplied,
        ]
    return _dedupe_paths(candidates)


def resolve_data_dir(base_dir: Path | None = None) -> Path:
    """Locate the source data directory, preferring data/raw then data/."""
    candidates = candidate_data_dirs(base_dir)
    standard_files = set(DATA_FILES.values())
    for candidate in candidates:
        if candidate.exists() and any((candidate / filename).exists() for filename in standard_files):
            return candidate
    return candidates[0]


def load_csv(filename: str, data_dir: Path | None = None) -> pd.DataFrame:
    """Load a CSV from the resolved data directory."""
    for directory in candidate_data_dirs(data_dir):
        path = directory / filename
        if path.exists():
            return pd.read_csv(path)
    searched = ", ".join(str(path) for path in candidate_data_dirs(data_dir))
    raise FileNotFoundError(f"{filename} not found in: {searched}")


def load_agents(data_dir: Path | None = None) -> pd.DataFrame:
    """Load agents_train.csv."""
    return load_csv(DATA_FILES["agents"], data_dir=data_dir)


def load_posts(data_dir: Path | None = None) -> pd.DataFrame:
    """Load posts_train.csv."""
    return load_csv(DATA_FILES["posts"], data_dir=data_dir)


def load_social_posts(
    data_dir: Path | None = None,
    author_col: str = "author",
    time_col: str = "created_at",
) -> pd.DataFrame:
    """Load posts_train.csv with required columns for time splits."""
    posts = load_posts(data_dir=data_dir)
    return posts[[author_col, time_col]].copy()  # type: ignore[return-value]


def load_social_graph(data_dir: Path | None = None) -> pd.DataFrame:
    """Load social_graph_train.csv."""
    return load_csv(DATA_FILES["social_graph"], data_dir=data_dir)


def load_reply_graph(data_dir: Path | None = None) -> pd.DataFrame:
    """Load reply_graph_train.csv."""
    return load_csv(DATA_FILES["reply_graph"], data_dir=data_dir)


def load_submolts(data_dir: Path | None = None) -> pd.DataFrame:
    """Load submolts_train.csv."""
    return load_csv(DATA_FILES["submolts"], data_dir=data_dir)


def load_submolt_stats(data_dir: Path | None = None) -> pd.DataFrame:
    """Load submolt_stats_train.csv."""
    return load_csv(DATA_FILES["submolt_stats"], data_dir=data_dir)


def load_activity_timeline(data_dir: Path | None = None) -> pd.DataFrame:
    """Load activity_timeline_train.csv."""
    return load_csv(DATA_FILES["activity_timeline"], data_dir=data_dir)
