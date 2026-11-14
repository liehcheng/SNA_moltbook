"""Utilities for the temporal Reddit Reply control dataset."""

from __future__ import annotations

import csv
import gzip
import io
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

from .interaction_events import EVENT_COLUMNS


REDDIT_REPLY_DATASET_NAME = "reddit_reply"
GOOGLE_DRIVE_FILE_ID = "1JCiDApvzOml1adq1tKUiWe8KsBmqarbM"
DEFAULT_WINDOW_START = "2008-03-01T00:00:00+00:00"
DEFAULT_WINDOW_END = "2008-05-01T00:00:00+00:00"
ARCHIVE_CANDIDATES = [
    "temporal-reddit-reply.tar.gz",
    "temporal-reddit-reply.zip",
]
SOURCE_READ_ERRORS = (
    EOFError,
    OSError,
    UnicodeDecodeError,
    gzip.BadGzipFile,
    tarfile.TarError,
    zipfile.BadZipFile,
)


def _reply_data_dir(data_dir: Path | None = None) -> Path:
    root = Path(data_dir) if data_dir is not None else Path(__file__).resolve().parents[2] / "data"
    return root / "reddit_reply"


def download_reddit_reply(data_dir: Path | None = None) -> dict[str, object]:
    """Download the temporal Reddit Reply archive if it is not already present."""
    reply_dir = _reply_data_dir(data_dir)
    reply_dir.mkdir(parents=True, exist_ok=True)
    discovered = _discover_edge_source(reply_dir)
    if discovered is not None:
        path, member_name, _ = discovered
        return {
            "downloaded_files": [],
            "reddit_reply_raw_dir": str(reply_dir),
            "raw_path": str(path),
            "raw_member": member_name,
        }

    target = reply_dir / ARCHIVE_CANDIDATES[0]

    url = f"https://drive.google.com/uc?export=download&id={GOOGLE_DRIVE_FILE_ID}"
    try:
        try:
            import gdown  # type: ignore[import-not-found]

            gdown.download(id=GOOGLE_DRIVE_FILE_ID, output=str(target), quiet=False)
        except ModuleNotFoundError:
            urlretrieve(url, target)
    except Exception as exc:
        return {
            "downloaded_files": [],
            "download_errors": {target.name: str(exc)},
            "manual_download_path": str(target),
        }

    return {"downloaded_files": [target.name], "reddit_reply_raw_dir": str(reply_dir)}


def _candidate_paths(reply_dir: Path) -> list[Path]:
    discovered_files = [
        path
        for path in reply_dir.rglob("*")
        if path.is_file() and path.name not in ARCHIVE_CANDIDATES
    ]
    plain_edge_files = [
        path
        for path in discovered_files
        if _looks_like_edge_file(path.name) and path.suffix.lower() not in {".gz", ".zip", ".tar"}
    ]
    archive_files = [reply_dir / name for name in ARCHIVE_CANDIDATES]
    other_files = [path for path in discovered_files if path not in plain_edge_files]
    candidates = plain_edge_files + archive_files + other_files
    return [path for path in candidates if path.exists()]


def _looks_like_edge_file(name: str) -> bool:
    lower = name.lower()
    if any(token in lower for token in ["label", "readme"]):
        return False
    return True


def _open_member_lines_from_tar(path: Path, member: tarfile.TarInfo):
    with tarfile.open(path, "r:*") as archive:
        extracted = archive.extractfile(member)
        if extracted is None:
            return
        with io.TextIOWrapper(extracted, encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                yield line


def _open_member_lines_from_zip(path: Path, member_name: str):
    with zipfile.ZipFile(path) as archive:
        with archive.open(member_name) as extracted:
            with io.TextIOWrapper(extracted, encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    yield line


def _open_plain_lines(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            yield line


def _line_sources(path: Path):
    if tarfile.is_tarfile(path):
        with tarfile.open(path, "r:*") as archive:
            members = [
                member
                for member in archive.getmembers()
                if member.isfile() and _looks_like_edge_file(member.name)
            ]
        for member in members:
            yield member.name, lambda member=member: _open_member_lines_from_tar(path, member)
        return

    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = [
                name
                for name in archive.namelist()
                if not name.endswith("/") and _looks_like_edge_file(name)
            ]
        for name in names:
            yield name, lambda name=name: _open_member_lines_from_zip(path, name)
        return

    if _looks_like_edge_file(path.name):
        yield path.name, lambda: _open_plain_lines(path)


def _parse_edge_line(line: str) -> tuple[str, str, float] | None:
    text = line.strip()
    if not text or text.startswith("#") or text.startswith("%"):
        return None
    parts = text.replace(",", " ").split()
    if len(parts) < 3:
        return None
    try:
        timestamp = float(parts[2])
    except ValueError:
        return None
    return str(parts[0]), str(parts[1]), timestamp


def _timestamp_to_datetime(value: float) -> datetime:
    unit_divisor = 1000.0 if value > 10_000_000_000 else 1.0
    return datetime.fromtimestamp(value / unit_divisor, tz=timezone.utc)


def _datetime_to_timestamp(value: datetime) -> float:
    return value.astimezone(timezone.utc).timestamp()


def parse_window_datetime(value: str | datetime) -> datetime:
    """Parse a UTC-ish date/datetime string for Reddit Reply window filters."""
    if isinstance(value, datetime):
        parsed = value
    else:
        text = value.strip()
        if not text:
            raise ValueError("Window datetime cannot be empty")
        if text.endswith("Z"):
            text = f"{text[:-1]}+00:00"
        if len(text) == 10:
            text = f"{text}T00:00:00+00:00"
        parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def resolve_window(
    start_time: str | datetime | None = None,
    end_time: str | datetime | None = None,
    days: int | None = None,
) -> tuple[datetime, datetime]:
    """Resolve Reddit Reply window inputs to a half-open UTC interval."""
    start_dt = parse_window_datetime(start_time or DEFAULT_WINDOW_START)
    if end_time is not None:
        end_dt = parse_window_datetime(end_time)
    elif days is not None:
        end_dt = datetime.fromtimestamp(start_dt.timestamp() + days * 24 * 60 * 60, tz=timezone.utc)
    else:
        end_dt = parse_window_datetime(DEFAULT_WINDOW_END)
    if end_dt <= start_dt:
        raise ValueError("Reddit Reply window end must be after start")
    return start_dt, end_dt


def _discover_edge_source(reply_dir: Path) -> tuple[Path, str, object] | None:
    for path in _candidate_paths(reply_dir):
        for name, source_factory in _line_sources(path):
            valid = 0
            try:
                for line in source_factory():
                    if _parse_edge_line(line) is not None:
                        valid += 1
                        if valid >= 5:
                            return path, name, source_factory
            except SOURCE_READ_ERRORS:
                continue
    return None


def _find_min_timestamp(source_factory: object) -> float | None:
    min_timestamp: float | None = None
    for line in source_factory():  # type: ignore[operator]
        parsed = _parse_edge_line(line)
        if parsed is None:
            continue
        _, _, timestamp = parsed
        if min_timestamp is None or timestamp < min_timestamp:
            min_timestamp = timestamp
    return min_timestamp


def _empty_events() -> pd.DataFrame:
    return pd.DataFrame({column: [] for column in EVENT_COLUMNS})


def build_reddit_reply_interaction_events(
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    days: int | None = None,
    start_time: str | datetime | None = None,
    end_time: str | datetime | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Build a Reddit Reply event table for a UTC window without loading the full dataset."""
    reply_dir = _reply_data_dir(data_dir)
    start_dt, end_dt = resolve_window(start_time=start_time, end_time=end_time, days=days)
    min_timestamp = _datetime_to_timestamp(start_dt)
    max_timestamp = _datetime_to_timestamp(end_dt)

    discovered = _discover_edge_source(reply_dir)
    if discovered is None:
        summary = {
            "status": "missing_reddit_reply_raw_files",
            "dataset": REDDIT_REPLY_DATASET_NAME,
            "events_extracted": 0,
            "window_start": start_dt.isoformat(),
            "window_end": end_dt.isoformat(),
            "window_days": (end_dt - start_dt).days,
            "raw_dir": str(reply_dir),
        }
        if output_dir is not None:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            _empty_events().to_csv(output_path / "interaction_events.csv", index=False)
        return _empty_events(), summary

    path, member_name, source_factory = discovered
    output_path = Path(output_dir) if output_dir is not None else reply_dir
    output_path.mkdir(parents=True, exist_ok=True)
    event_path = output_path / "interaction_events.csv"

    rows_written = 0
    rows_seen = 0
    with event_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EVENT_COLUMNS)
        writer.writeheader()
        for line in source_factory():  # type: ignore[operator]
            parsed = _parse_edge_line(line)
            if parsed is None:
                continue
            rows_seen += 1
            source, target, timestamp = parsed
            if timestamp < min_timestamp or timestamp >= max_timestamp:
                continue
            if source == target:
                continue
            timestamp_dt = _timestamp_to_datetime(timestamp)
            writer.writerow(
                {
                    "source": source,
                    "target": target,
                    "timestamp": timestamp_dt.strftime("%Y-%m-%dT%H:%M:%S.%f%z"),
                    "interaction_type": "reddit_reply",
                    "post_id": pd.NA,
                    "comment_id": pd.NA,
                }
            )
            rows_written += 1

    summary = {
        "status": "ready",
        "dataset": REDDIT_REPLY_DATASET_NAME,
        "events_extracted": rows_written,
        "raw_edges_scanned": rows_seen,
        "window_days": (end_dt - start_dt).days,
        "window_start": start_dt.isoformat(),
        "window_end": end_dt.isoformat(),
        "raw_path": str(path),
        "raw_member": member_name,
    }
    return _empty_events(), summary


def load_reddit_reply_events(output_dir: Path) -> pd.DataFrame:
    path = Path(output_dir) / "interaction_events.csv"
    if not path.exists():
        return _empty_events()
    return pd.read_csv(path)
