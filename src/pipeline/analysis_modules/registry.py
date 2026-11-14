"""Registry for optional SNA analysis modules."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable

from .common import AnalysisContext
from . import advanced_link_prediction, community_quality, generative_models, influence_maximization


ModuleRunner = Callable[[AnalysisContext, Path], dict[str, object]]

MODULE_RUNNERS: dict[str, ModuleRunner] = {
    "advanced_link_prediction": advanced_link_prediction.run,
    "influence_maximization": influence_maximization.run,
    "community_quality": community_quality.run,
    "generative_models": generative_models.run,
}


def _normalize_module_name(value: str) -> str:
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def resolve_module_names(selection: str | None = None) -> list[str]:
    selected = selection if selection is not None else os.getenv("SNA_EXTRA_MODULES", "none")
    selected = selected.strip().lower() if selected else "none"
    if selected in {"", "none", "off", "false", "0"}:
        return []
    if selected == "all":
        return list(MODULE_RUNNERS)

    names = [_normalize_module_name(item) for item in selected.split(",") if item.strip()]
    unknown = [name for name in names if name not in MODULE_RUNNERS]
    if unknown:
        available = ", ".join(["all", *MODULE_RUNNERS])
        raise ValueError(
            f"Unknown SNA_EXTRA_MODULES value(s): {', '.join(unknown)}. "
            f"Available values: {available}, none."
        )
    return names


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"", "0", "false", "no", "off"}


def _read_ready_summary(module_output_dir: Path) -> dict[str, object] | None:
    summary_path = module_output_dir / "summary.json"
    if not summary_path.exists():
        return None
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if summary.get("status") != "ready":
        return None
    return {**summary, "skipped_existing": True}


def run_selected_modules(
    context: AnalysisContext,
    output_dir: Path,
    selection: str | None = None,
    force: bool | None = None,
) -> dict[str, dict[str, object]]:
    force = _env_bool("SNA_FORCE_MODULES") if force is None else force
    summaries: dict[str, dict[str, object]] = {}
    for module_name in resolve_module_names(selection):
        module_output_dir = output_dir / module_name
        if not force:
            existing_summary = _read_ready_summary(module_output_dir)
            if existing_summary is not None:
                print(f"Skipping optional module {module_name}; ready artifacts already exist.")
                summaries[module_name] = existing_summary
                continue
        summaries[module_name] = MODULE_RUNNERS[module_name](context, module_output_dir)
    return summaries
