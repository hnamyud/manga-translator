"""Thread-safe token usage and estimated API cost tracking per chapter."""

from __future__ import annotations

import contextvars
import json
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

_lock = threading.Lock()
_active_chapter_dir: contextvars.ContextVar[Path | None] = contextvars.ContextVar(
    "manga_translator_usage_chapter_dir", default=None
)
_active_stage: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "manga_translator_usage_stage", default=None
)

# USD per 1M tokens (input, output)
_MODEL_PRICING_PER_1M: tuple[tuple[str, tuple[float, float]], ...] = (
    ("claude-opus-4", (15.0, 75.0)),
    ("claude-sonnet-4", (3.0, 15.0)),
    ("claude-3-7-sonnet", (3.0, 15.0)),
    ("claude-3-5-sonnet", (3.0, 15.0)),
    ("claude-3-5-haiku", (0.80, 4.0)),
    ("claude-3-haiku", (0.25, 1.25)),
    ("claude-3-opus", (15.0, 75.0)),
    ("gemini-2.5-pro", (1.25, 10.0)),
    ("gemini-2.5-flash-lite", (0.10, 0.40)),
    ("gemini-2.5-flash", (0.30, 2.50)),
    ("gemini-2.0-flash-lite", (0.075, 0.30)),
    ("gemini-2.0-flash", (0.10, 0.40)),
    ("gemini-1.5-pro", (1.25, 5.0)),
    ("gemini-1.5-flash", (0.075, 0.30)),
    ("gpt-4.1-nano", (0.10, 0.40)),
    ("gpt-4.1-mini", (0.40, 1.60)),
    ("gpt-4.1", (2.0, 8.0)),
    ("gpt-4o-mini", (0.15, 0.60)),
    ("gpt-4o", (2.50, 10.0)),
    ("o4-mini", (1.10, 4.40)),
    ("o3-mini", (1.10, 4.40)),
)


@contextmanager
def usage_scope(
    chapter_dir: Path | None = None,
    *,
    stage: str | None = None,
) -> Iterator[None]:
    """Scope token usage attribution to a chapter directory and/or stage."""
    dir_token = None
    stage_token = None
    if chapter_dir is not None:
        dir_token = _active_chapter_dir.set(Path(chapter_dir))
    if stage is not None:
        stage_token = _active_stage.set(stage)
    try:
        yield
    finally:
        if stage_token is not None:
            _active_stage.reset(stage_token)
        if dir_token is not None:
            _active_chapter_dir.reset(dir_token)


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a single call from normalized model prefix."""
    in_tok = max(0, int(input_tokens or 0))
    out_tok = max(0, int(output_tokens or 0))
    if in_tok == 0 and out_tok == 0:
        return 0.0
    normalized = (model or "").strip().lower()
    if "/" in normalized:
        normalized = normalized.rsplit("/", 1)[-1]
    for prefix, (in_price, out_price) in _MODEL_PRICING_PER_1M:
        if prefix in normalized:
            return round((in_tok * in_price + out_tok * out_price) / 1_000_000.0, 6)
    return 0.0


def _empty_usage() -> dict:
    return {
        "schema_version": 1,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_calls": 0,
        "estimated_cost_usd": 0.0,
        "by_stage": {},
        "by_model": {},
        "updated_at": None,
    }


def _read_usage_unlocked(path: Path) -> dict:
    if not path.is_file():
        return _empty_usage()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            base = _empty_usage()
            base.update(data)
            if not isinstance(base.get("by_stage"), dict):
                base["by_stage"] = {}
            if not isinstance(base.get("by_model"), dict):
                base["by_model"] = {}
            return base
    except (OSError, ValueError):
        pass
    return _empty_usage()


def _write_usage_unlocked(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def read_chapter_usage(chapter_dir: Path) -> dict:
    """Return persisted token usage summary for a chapter, or zeros if absent."""
    usage_path = Path(chapter_dir) / "usage.json"
    with _lock:
        return _read_usage_unlocked(usage_path)


def record_usage(
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    *,
    stage: str | None = None,
    chapter_dir: Path | None = None,
) -> float:
    """Record token usage into chapter usage.json if a chapter scope is active."""
    in_tok = max(0, int(input_tokens or 0))
    out_tok = max(0, int(output_tokens or 0))
    if in_tok == 0 and out_tok == 0:
        return 0.0

    cost = estimate_cost_usd(model, in_tok, out_tok)
    target_dir = Path(chapter_dir) if chapter_dir is not None else _active_chapter_dir.get()
    if target_dir is None:
        return cost

    resolved_stage = (stage or _active_stage.get() or "translate").strip() or "translate"
    resolved_model = (model or provider or "unknown").strip() or "unknown"
    usage_path = target_dir / "usage.json"

    with _lock:
        data = _read_usage_unlocked(usage_path)
        data["total_input_tokens"] = int(data.get("total_input_tokens", 0)) + in_tok
        data["total_output_tokens"] = int(data.get("total_output_tokens", 0)) + out_tok
        data["total_calls"] = int(data.get("total_calls", 0)) + 1
        data["estimated_cost_usd"] = round(
            float(data.get("estimated_cost_usd", 0.0)) + cost, 6
        )

        by_stage = data.setdefault("by_stage", {})
        stage_entry = by_stage.get(resolved_stage) or {
            "input_tokens": 0,
            "output_tokens": 0,
            "calls": 0,
            "estimated_cost_usd": 0.0,
        }
        stage_entry["input_tokens"] = int(stage_entry.get("input_tokens", 0)) + in_tok
        stage_entry["output_tokens"] = int(stage_entry.get("output_tokens", 0)) + out_tok
        stage_entry["calls"] = int(stage_entry.get("calls", 0)) + 1
        stage_entry["estimated_cost_usd"] = round(
            float(stage_entry.get("estimated_cost_usd", 0.0)) + cost, 6
        )
        by_stage[resolved_stage] = stage_entry

        by_model = data.setdefault("by_model", {})
        model_entry = by_model.get(resolved_model) or {
            "provider": provider,
            "input_tokens": 0,
            "output_tokens": 0,
            "calls": 0,
            "estimated_cost_usd": 0.0,
        }
        model_entry["provider"] = provider
        model_entry["input_tokens"] = int(model_entry.get("input_tokens", 0)) + in_tok
        model_entry["output_tokens"] = int(model_entry.get("output_tokens", 0)) + out_tok
        model_entry["calls"] = int(model_entry.get("calls", 0)) + 1
        model_entry["estimated_cost_usd"] = round(
            float(model_entry.get("estimated_cost_usd", 0.0)) + cost, 6
        )
        by_model[resolved_model] = model_entry

        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        _write_usage_unlocked(usage_path, data)
    return cost
