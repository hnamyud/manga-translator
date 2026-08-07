"""Stable, additive processing diagnostics shared by pipeline and API layers."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Literal

from pipeline.models import PageMetadata, Region
from pipeline.translate import (
    effective_review_reasons_for_target,
    translation_candidate_regions,
    translation_invalid_for_target,
)


PageQuality = Literal["ok", "partial", "review", "preserved"]


@dataclass(frozen=True, slots=True)
class PageDiagnostics:
    schema_version: int
    page_id: str
    target_language: str
    quality: PageQuality
    counts: dict[str, int] = field(default_factory=dict)
    skip_reason_counts: dict[str, int] = field(default_factory=dict)
    review_reason_counts: dict[str, int] = field(default_factory=dict)
    validation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "page_id": self.page_id,
            "target_language": self.target_language,
            "quality": self.quality,
            "counts": dict(self.counts),
            "skip_reason_counts": dict(self.skip_reason_counts),
            "review_reason_counts": dict(self.review_reason_counts),
            "validation": dict(self.validation),
        }


def _is_translation_eligible(region: Region) -> bool:
    return bool(translation_candidate_regions([region]))


def _validation_payload(structured_outcome: Any | None) -> dict[str, Any]:
    if structured_outcome is None:
        return {
            "status": "not_run",
            "attempts": 0,
            "cache_hit": False,
            "error_codes": [],
            "affected_region_ids": [],
        }
    region_results = getattr(structured_outcome, "region_results", {}) or {}
    affected = sorted(
        str(region_id)
        for region_id, result in region_results.items()
        if getattr(result, "status", "") == "translation_invalid"
    )
    if not affected:
        affected = sorted(
            str(region_id)
            for region_id in (getattr(structured_outcome, "preserve_source", {}) or {})
        )
    errors = list(getattr(structured_outcome, "errors", ()) or ())
    qa_results = getattr(structured_outcome, "qa_results", {}) or {}
    qa_failed = sorted(
        str(region_id)
        for region_id, result in qa_results.items()
        if str((result or {}).get("verdict", "")) != "pass"
    )
    return {
        "status": str(getattr(structured_outcome, "status", "not_run")),
        "attempts": int(getattr(structured_outcome, "attempts", 0) or 0),
        "cache_hit": bool(getattr(structured_outcome, "cache_hit", False)),
        "error_codes": list(dict.fromkeys(str(error) for error in errors)),
        "affected_region_ids": affected,
        "semantic_qa": {
            "checked": len(qa_results),
            "failed": len(qa_failed),
            "failed_region_ids": qa_failed,
        },
    }


def build_page_diagnostics(
    metadata: PageMetadata,
    target_language: str,
    *,
    rendered_count: int = 0,
    structured_outcome: Any | None = None,
) -> PageDiagnostics:
    regions = list(metadata.regions)
    total = len(regions)
    eligible_regions = translation_candidate_regions(metadata)
    eligible = len(eligible_regions)
    translated = sum(
        bool((region.translations.get(target_language) or "").strip())
        for region in eligible_regions
    )
    effective_reasons = {
        region.id: effective_review_reasons_for_target(region, target_language)
        for region in regions
    }
    review = sum(
        bool(effective_reasons[region.id])
        or (region.processing_state == "review" and not region.review_reasons)
        for region in regions
    )
    sfx_excluded = sum(region.type == "sfx" for region in regions)
    translation_invalid = sum(
        translation_invalid_for_target(region, target_language)
        for region in regions
    )
    rendered = max(0, min(int(rendered_count), total))
    preserved = max(0, total - rendered)

    review_reasons: Counter[str] = Counter()
    skips: Counter[str] = Counter()
    explicitly_rendered = sum(
        str((region.render or {}).get("status") or "") == "rendered"
        and bool((region.translations.get(target_language) or "").strip())
        for region in regions
    )
    assumed_rendered = max(0, rendered - explicitly_rendered)
    for region in regions:
        review_reasons.update(effective_reasons[region.id])
        render_status = str((region.render or {}).get("status") or "")
        has_translation = bool(
            (region.translations.get(target_language) or "").strip()
        )
        if render_status == "rendered" and has_translation:
            continue
        if (
            assumed_rendered > 0
            and has_translation
            and _is_translation_eligible(region)
            and render_status not in {"layout_unfit", "font_unavailable"}
        ):
            assumed_rendered -= 1
            continue
        if region.type == "sfx":
            skips["sfx_excluded"] += 1
        elif not (region.source_text or "").strip():
            skips["empty_source"] += 1
        elif translation_invalid_for_target(region, target_language):
            skips["translation_invalid"] += 1
        elif effective_reasons[region.id] or (
            region.processing_state == "review" and not region.review_reasons
        ):
            skips["review_blocked"] += 1
        elif not has_translation:
            skips["translation_missing"] += 1
        else:
            skips["render_failed"] += 1

    if total == 0:
        quality: PageQuality = "ok"
    elif translation_invalid:
        quality = "partial" if translated else "preserved"
    elif review:
        quality = "partial" if rendered else "review"
    elif rendered < eligible:
        quality = "partial" if rendered else "preserved"
    else:
        quality = "ok"

    return PageDiagnostics(
        schema_version=1,
        page_id=metadata.page_id,
        target_language=target_language,
        quality=quality,
        counts={
            "total": total,
            "eligible": eligible,
            "translated": translated,
            "rendered": rendered,
            "preserved": preserved,
            "review": review,
            "sfx_excluded": sfx_excluded,
            "translation_invalid": translation_invalid,
        },
        skip_reason_counts=dict(sorted(skips.items())),
        review_reason_counts=dict(sorted(review_reasons.items())),
        validation=_validation_payload(structured_outcome),
    )
