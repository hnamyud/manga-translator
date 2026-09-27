from __future__ import annotations

import copy
import inspect
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence
from uuid import uuid4

import cv2
import numpy as np

from backend.schemas import BubbleTranslation
from pipeline.diagnostics import PageDiagnostics, build_page_diagnostics
from pipeline.inpaint import make_region_mask
from pipeline.models import PageMetadata, Region
from pipeline.render import DUPLICATE_INK_REJECT_REASON, render_regions
from pipeline.translate import (
    approve_review_for_render,
    apply_structured_outcome,
    compact_rewrite_regions,
    effective_review_reasons_for_target,
    forced_render_processing_enabled_for_target,
    forced_review_reasons_for_target,
    normalize_semantic_text,
    record_forced_review_override,
    render_processing_enabled_for_target,
    resolve_forced_review_override,
    translate_regions,
    translate_regions_structured,
    translation_candidate_regions,
    translation_source_regions,
    translation_invalid_for_target,
)


@dataclass(frozen=True, slots=True)
class PhaseBResult:
    output_path: Path
    bubbles: list[BubbleTranslation]
    rendered_count: int = 0
    preserved_count: int = 0
    review_count: int = 0
    warnings: tuple[str, ...] = ()
    diagnostics: PageDiagnostics | None = None


def _metadata_path_for(chapter_dir: Path, page_id: str) -> Path:
    return chapter_dir / "metadata" / f"{page_id}.json"


def _write_metadata_if_present(metadata: PageMetadata, chapter_dir: Path) -> None:
    metadata_path = _metadata_path_for(chapter_dir, metadata.page_id)
    if metadata_path.exists():
        metadata.write_json(metadata_path)


def _bubble_payload(
    metadata: PageMetadata,
    target_lang: str,
    source_lang: str = "ja",
) -> list[BubbleTranslation]:
    return [
        BubbleTranslation(
            id=region.numeric_id,
            source_text=region.source_text or "",
            translated_text=region.translations.get(target_lang, ""),
            source_language=source_lang,
            target_language=target_lang,
        )
        for region in metadata.regions
    ]


def _write_image_atomically(output_path: Path, image: np.ndarray) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(
        f".{output_path.stem}.{uuid4().hex}.tmp{output_path.suffix}"
    )
    try:
        if not cv2.imwrite(str(temporary_path), image):
            raise ValueError(f"Không ghi được ảnh Phase B: {output_path}")
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _safe_clean_base(
    source_image: np.ndarray,
    clean_image: np.ndarray,
    renderable_regions: list[Region],
    preserved_regions: list[Region],
) -> np.ndarray:
    """Copy clean pixels only where no preserved source region has priority."""
    base = source_image.copy()
    if not renderable_regions:
        return base
    renderable_mask = make_region_mask(
        source_image,
        renderable_regions,
        pad=6,
        include_inactive=True,
    )
    preserved_mask = make_region_mask(
        source_image,
        preserved_regions,
        pad=6,
        include_inactive=True,
    )
    copy_mask = (renderable_mask > 0) & (preserved_mask == 0)
    base[copy_mask] = clean_image[copy_mask]
    return base


def _restore_preserved_pixels(
    rendered_image: np.ndarray,
    source_image: np.ndarray,
    preserved_regions: list[Region],
) -> np.ndarray:
    """Give source pixels final priority for every non-rendered Region.

    ``_safe_clean_base`` prevents the clean-page composite from erasing a
    preserved Region, but the text renderer can still draw across an
    overlapping review/SFX/untranslated Region afterwards.  Reapplying the
    same protection mask after rendering closes that second destructive path.
    """

    if not preserved_regions:
        return rendered_image
    preserved_mask = make_region_mask(
        source_image,
        preserved_regions,
        pad=6,
        include_inactive=True,
    )
    if not np.any(preserved_mask):
        return rendered_image
    restored = rendered_image.copy()
    restored[preserved_mask > 0] = source_image[preserved_mask > 0]
    return restored


def _render_with_obstacles(
    image,
    regions,
    target_lang: str,
    all_regions,
    *,
    ignore_review_warnings: bool = False,
):
    """Render committed text with a scoped waiver for reviewed warnings."""

    snapshots: dict[int, tuple[str, list[str], set[str]]] = {}
    if ignore_review_warnings:
        for region in regions:
            audited = forced_review_reasons_for_target(region, target_lang)
            if not audited or not forced_render_processing_enabled_for_target(
                region, target_lang
            ):
                continue
            original_reasons = list(region.review_reasons or ())
            transient_reasons = [
                reason for reason in original_reasons if reason not in audited
            ]
            snapshots[id(region)] = (
                region.processing_state,
                original_reasons,
                audited,
            )
            region.review_reasons = transient_reasons
            region.processing_state = (
                "review" if transient_reasons else "ready"
            )

    try:
        render_parameters = inspect.signature(render_regions).parameters
    except (TypeError, ValueError):
        render_parameters = {}
    render_kwargs = {}
    if "obstacle_regions" in render_parameters:
        render_kwargs["obstacle_regions"] = all_regions
    if "allow_smaller_font" in render_parameters:
        render_kwargs["allow_smaller_font"] = ignore_review_warnings
    try:
        return render_regions(image, regions, target_lang, **render_kwargs)
    finally:
        for region in regions:
            snapshot = snapshots.get(id(region))
            if snapshot is None:
                continue
            original_state, original_reasons, audited = snapshot
            current_reasons = list(region.review_reasons or ())
            region.review_reasons = list(
                dict.fromkeys(
                    (
                        *current_reasons,
                        *(
                            reason
                            for reason in original_reasons
                            if reason in audited
                        ),
                    )
                )
            )
            region.processing_state = (
                "review" if region.review_reasons else original_state
            )


def _forced_override_was_rendered(region: Region, target_lang: str) -> bool:
    return (
        str((region.render or {}).get("status") or "") == "rendered"
        and bool((region.translations.get(target_lang) or "").strip())
        and bool(forced_review_reasons_for_target(region, target_lang))
        and forced_render_processing_enabled_for_target(region, target_lang)
    )


def _target_review_count(
    metadata: PageMetadata,
    target_lang: str,
    *,
    ignore_review_warnings: bool = False,
) -> int:
    count = 0
    for region in metadata.regions:
        reasons = effective_review_reasons_for_target(region, target_lang)
        if (
            ignore_review_warnings
            and _forced_override_was_rendered(region, target_lang)
        ):
            reasons -= forced_review_reasons_for_target(region, target_lang)
        if reasons or (
            region.processing_state == "review" and not region.review_reasons
        ):
            count += 1
    return count


def _result_warnings(
    metadata: PageMetadata,
    rendered_count: int,
    target_lang: str,
    *,
    ignore_review_warnings: bool = False,
) -> tuple[str, ...]:
    review_count = _target_review_count(
        metadata,
        target_lang,
        ignore_review_warnings=ignore_review_warnings,
    )
    preserved_count = len(metadata.regions) - rendered_count
    warnings: list[str] = []
    if review_count:
        warnings.append(f"{review_count} vùng cần review được giữ nguyên từ ảnh gốc.")
    if preserved_count > review_count:
        warnings.append(
            f"{preserved_count - review_count} vùng chưa render được giữ nguyên từ ảnh gốc."
        )
    return tuple(warnings)


def _diagnosed_rendered_regions(regions: list[Region]) -> tuple[list[Region], bool]:
    statuses = [str((region.render or {}).get("status") or "") for region in regions]
    has_diagnostics = any(
        status in {"rendered", "layout_unfit", "font_unavailable", "preserved"}
        for status in statuses
    ) or any(not region.translations for region in regions)
    if not has_diagnostics:
        # Historical/custom render adapters do not mutate metadata.
        return list(regions), False
    return [region for region, status in zip(regions, statuses) if status == "rendered"], True


def _merge_structured_outcome(base, update) -> None:
    """Fold valid compact rewrites into the accepted page translation.

    A compact rewrite is a render optimization.  Its invalid entries must not
    replace or invalidate the semantically accepted original translations.
    """

    base.attempts += int(getattr(update, "attempts", 0) or 0)
    base.cache_hit = False
    base.warnings = tuple(dict.fromkeys((*base.warnings, *update.warnings)))
    for region_id, result in update.region_results.items():
        if result.status != "translation_invalid":
            base.region_results[region_id] = result
            base.preserve_source.pop(region_id, None)
    base.translations.update(update.translations)
    base.structured.update(update.structured)
    invalid_count = sum(
        result.status == "translation_invalid"
        for result in base.region_results.values()
    )
    base.status = "partial" if invalid_count and base.structured else (
        "translation_invalid" if invalid_count else "ok"
    )


def _region_can_render(
    region: Region,
    target_lang: str,
    *,
    ignore_review_warnings: bool = False,
) -> bool:
    """Return whether Phase B may copy clean pixels for this Region.

    The request flag never bypasses this gate by itself.  The shared gate only
    honors a visual-warning override after Phase A persisted proof that a
    non-empty inpaint mask was actually committed.
    """

    if ignore_review_warnings:
        return forced_render_processing_enabled_for_target(region, target_lang)
    return render_processing_enabled_for_target(region, target_lang)


def _diagnostic_metadata_for_run(
    metadata: PageMetadata,
    target_lang: str,
    *,
    ignore_review_warnings: bool,
) -> PageMetadata:
    """Hide only successfully rendered forced warnings from this run's summary."""

    if not ignore_review_warnings:
        return metadata
    diagnostic_metadata = copy.deepcopy(metadata)
    for region in diagnostic_metadata.regions:
        if not _forced_override_was_rendered(region, target_lang):
            continue
        for reason in forced_review_reasons_for_target(region, target_lang):
            region.remove_review_reason(reason)
    return diagnostic_metadata


def run_phase_b_for_page(
    metadata: PageMetadata,
    chapter_dir: str | Path,
    target_lang: str = "vi",
    style: str = "scanlation",
    provider: str = "anthropic",
    *,
    chapter_context=None,
    previous_page: PageMetadata | None = None,
    next_page: PageMetadata | None = None,
    chapter_pages: Sequence[PageMetadata] | None = None,
    scene_persona_enabled: bool = True,
    rolling_state_enabled: bool = True,
    semantic_qa_mode: str = "off",
    semantic_qa_sample_rate: float = 0.05,
    semantic_qa_fail_closed: bool = True,
    source_lang: str | None = None,
    ignore_review_warnings: bool = False,
    focus_region_ids: set[str] | None = None,
) -> PhaseBResult:
    resolved_source_lang = source_lang or str(
        getattr(chapter_context, "source_language", "ja") or "ja"
    )
    chapter_path = Path(chapter_dir)
    output_path = chapter_path / target_lang / f"{metadata.page_id}.png"
    source_path = Path(metadata.image_path)
    clean_path = Path(metadata.clean_image_path)
    source_image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
    if source_image is None:
        raise ValueError(f"Không đọc được source image: {source_path}")
    clean_image = cv2.imread(str(clean_path), cv2.IMREAD_COLOR)
    if clean_image is None:
        raise ValueError(f"Không đọc được clean image: {clean_path}")
    if source_image.shape != clean_image.shape:
        raise ValueError(
            "Kích thước source/clean không khớp: "
            f"{source_image.shape} != {clean_image.shape}"
        )

    translatable_regions = (
        translation_source_regions(metadata)
        if ignore_review_warnings
        else translation_candidate_regions(metadata)
    )
    if focus_region_ids is not None:
        page_has_focus = any(
            region.id in focus_region_ids for region in metadata.regions
        )
        if not page_has_focus:
            # Focus excludes this page: emit the untouched source page.
            _write_image_atomically(output_path, source_image.copy())
            _write_metadata_if_present(metadata, chapter_path)
            return PhaseBResult(
                output_path=output_path,
                bubbles=_bubble_payload(
                    metadata, target_lang, resolved_source_lang
                ),
                rendered_count=0,
                preserved_count=len(metadata.regions),
                review_count=_target_review_count(
                    metadata,
                    target_lang,
                    ignore_review_warnings=ignore_review_warnings,
                ),
                warnings=_result_warnings(
                    metadata,
                    0,
                    target_lang,
                    ignore_review_warnings=ignore_review_warnings,
                ),
                diagnostics=build_page_diagnostics(
                    _diagnostic_metadata_for_run(
                        metadata,
                        target_lang,
                        ignore_review_warnings=ignore_review_warnings,
                    ),
                    target_lang,
                    rendered_count=0,
                ),
            )
        translatable_regions = [
            region
            for region in translatable_regions
            if region.id in focus_region_ids
        ]
    # When focus is active, translation must only see the focused Regions so the
    # provider is never asked to translate (and the cache never stores) text the
    # caller explicitly excluded.
    if ignore_review_warnings:
        translation_regions = copy.deepcopy(translatable_regions)
        for region in translation_regions:
            region.review_reasons = []
            region.processing_state = "ready"
        translation_metadata = replace(metadata, regions=translation_regions)
    else:
        translation_metadata = (
            metadata
            if focus_region_ids is None
            else replace(metadata, regions=list(translatable_regions))
        )
    for region in metadata.regions:
        unresolved_invalid = translation_invalid_for_target(region, target_lang)
        if not (region.source_text or "").strip() or unresolved_invalid:
            region.translations.pop(target_lang, None)
            region.translation_segments.pop(target_lang, None)
        if unresolved_invalid:
            render = dict(region.render or {})
            render.update(
                {"status": "preserved", "reject_reason": "translation_invalid"}
            )
            region.render = render

    if not translatable_regions:
        final_image = source_image.copy()
        _write_image_atomically(output_path, final_image)
        _write_metadata_if_present(metadata, chapter_path)
        review_count = _target_review_count(
            metadata,
            target_lang,
            ignore_review_warnings=ignore_review_warnings,
        )
        diagnostics = build_page_diagnostics(
            _diagnostic_metadata_for_run(
                metadata,
                target_lang,
                ignore_review_warnings=ignore_review_warnings,
            ),
            target_lang,
            rendered_count=0,
        )
        return PhaseBResult(
            output_path=output_path,
            bubbles=_bubble_payload(metadata, target_lang, resolved_source_lang),
            rendered_count=0,
            preserved_count=len(metadata.regions),
            review_count=review_count,
            warnings=_result_warnings(
                metadata,
                0,
                target_lang,
                ignore_review_warnings=ignore_review_warnings,
            ),
            diagnostics=diagnostics,
        )

    structured_outcome = None
    if chapter_context is not None:
        structured_outcome = translate_regions_structured(
            translation_metadata,
            chapter_context,
            target_lang,
            style,
            previous_page=previous_page,
            next_page=next_page,
            chapter_pages=chapter_pages,
            scene_persona_enabled=scene_persona_enabled,
            rolling_state_enabled=rolling_state_enabled,
            semantic_qa_mode=semantic_qa_mode,
            semantic_qa_sample_rate=semantic_qa_sample_rate,
            semantic_qa_fail_closed=semantic_qa_fail_closed,
            provider=provider,
        )
        if rolling_state_enabled:
            for update in structured_outcome.state_updates:
                chapter_context.update_rolling_checkpoint(
                    metadata.page_id,
                    update,
                )
        apply_structured_outcome(metadata, structured_outcome, target_lang)
        translations = structured_outcome.translations
    else:
        translations = translate_regions(
            translation_metadata, target_lang, style, provider=provider
        )
    for region in translatable_regions:
        translated = translations.get(region.id)
        if translated is not None and translated.strip():
            region.translations[target_lang] = translated.strip()
        else:
            region.translations.pop(target_lang, None)
            region.translation_segments.pop(target_lang, None)

    if ignore_review_warnings:
        for region in translatable_regions:
            if (
                region.type == "sfx"
                or not region.text_boxes
                or not (region.source_text or "").strip()
                or not (region.translations.get(target_lang) or "").strip()
                or (region.render or {}).get("inpaint_committed") is not True
            ):
                continue
            reasons = effective_review_reasons_for_target(region, target_lang)
            if reasons:
                record_forced_review_override(
                    region, reasons, inpaint_committed=True,
                )
            approve_review_for_render(region, target_lang)

    renderable_regions = [
        region
        for region in translatable_regions
        if (region.translations.get(target_lang) or "").strip()
        and _region_can_render(
            region,
            target_lang,
            ignore_review_warnings=ignore_review_warnings,
        )
    ]
    renderable_ids = {region.id for region in renderable_regions}
    preserved_regions = [
        region for region in metadata.regions if region.id not in renderable_ids
    ]
    safe_base = _safe_clean_base(
        source_image,
        clean_image,
        renderable_regions,
        preserved_regions,
    )
    if renderable_regions:
        rendered_image = _render_with_obstacles(
            safe_base,
            renderable_regions,
            target_lang,
            metadata.regions,
            ignore_review_warnings=ignore_review_warnings,
        )
        rendered_image = _restore_preserved_pixels(
            rendered_image,
            source_image,
            preserved_regions,
        )
    else:
        rendered_image = source_image.copy()

    successful_regions, renderer_has_diagnostics = _diagnosed_rendered_regions(
        renderable_regions
    )

    # A layout failure gets at most one batch compact-rewrite call.  The
    # original accepted translation remains authoritative if any compact entry
    # is malformed or semantically invalid.  A region blocked only by another
    # region's glyphs is a duplicate detection, not an overlong translation, so
    # shortening it would spend page budget and degrade the text for nothing.
    if structured_outcome is not None and structured_outcome.structured:
        failed_layout = [
            region
            for region in renderable_regions
            if (region.render or {}).get("status") == "layout_unfit"
            and (region.render or {}).get("reject_reason")
            != DUPLICATE_INK_REJECT_REASON
            and region.id in structured_outcome.structured
        ]
        remaining_provider_calls = max(0, 2 - int(structured_outcome.attempts or 0))
        if failed_layout and remaining_provider_calls:
            originals = {
                region.id: structured_outcome.structured[region.id]
                for region in failed_layout
            }
            limits = {
                region.id: max(
                    1,
                    int(
                        len(
                            normalize_semantic_text(
                                originals[region.id].full_translation
                            )
                        )
                        * 0.80
                    ),
                )
                for region in failed_layout
            }
            rewritten = compact_rewrite_regions(
                failed_layout,
                originals,
                chapter_context,
                target_lang,
                style,
                max_chars_by_region=limits,
                provider=provider,
            )
            apply_structured_outcome(
                metadata,
                rewritten,
                target_lang,
                clear_invalid=False,
            )
            for region in failed_layout:
                compact_result = rewritten.region_results.get(region.id)
                render_meta = dict(region.render or {})
                if compact_result is None:
                    continue
                render_meta["compact_rewrite"] = {
                    "status": (
                        "accepted"
                        if compact_result.status == "translated"
                        else "failed"
                    ),
                    "attempts": compact_result.attempts,
                    "errors": list(compact_result.errors),
                    "provider": rewritten.provider,
                    "model": rewritten.model,
                }
                region.render = render_meta
            _merge_structured_outcome(structured_outcome, rewritten)
            rewritten_regions = [
                region
                for region in failed_layout
                if region.id in rewritten.structured
            ]
            if rewritten_regions:
                rendered_image = _render_with_obstacles(
                    rendered_image,
                    rewritten_regions,
                    target_lang,
                    metadata.regions,
                    ignore_review_warnings=ignore_review_warnings,
                )
                rendered_image = _restore_preserved_pixels(
                    rendered_image,
                    source_image,
                    preserved_regions,
                )
        successful_regions, renderer_has_diagnostics = _diagnosed_rendered_regions(
            renderable_regions
        )

    if renderer_has_diagnostics and len(successful_regions) != len(renderable_regions):
        # Rebuild from source so a font/layout/translation failure can never
        # leave the already-inpainted blank area in the final page.
        successful_ids = {region.id for region in successful_regions}
        preserved_after_layout = [
            region for region in metadata.regions if region.id not in successful_ids
        ]
        rebuilt_base = _safe_clean_base(
            source_image,
            clean_image,
            successful_regions,
            preserved_after_layout,
        )
        rendered_image = (
            _render_with_obstacles(
                rebuilt_base,
                successful_regions,
                target_lang,
                metadata.regions,
                ignore_review_warnings=ignore_review_warnings,
            )
            if successful_regions
            else source_image.copy()
        )
        rendered_image = _restore_preserved_pixels(
            rendered_image,
            source_image,
            preserved_after_layout,
        )
    if ignore_review_warnings:
        for region in successful_regions:
            resolve_forced_review_override(region, target_lang)
    _write_image_atomically(output_path, rendered_image)

    _write_metadata_if_present(metadata, chapter_path)

    rendered_count = len(successful_regions)
    review_count = _target_review_count(
        metadata,
        target_lang,
        ignore_review_warnings=ignore_review_warnings,
    )
    diagnostics = build_page_diagnostics(
        _diagnostic_metadata_for_run(
            metadata,
            target_lang,
            ignore_review_warnings=ignore_review_warnings,
        ),
        target_lang,
        rendered_count=rendered_count,
        structured_outcome=structured_outcome,
    )
    return PhaseBResult(
        output_path=output_path,
        bubbles=_bubble_payload(metadata, target_lang, resolved_source_lang),
        rendered_count=rendered_count,
        preserved_count=len(metadata.regions) - rendered_count,
        review_count=review_count,
        warnings=_result_warnings(
            metadata,
            rendered_count,
            target_lang,
            ignore_review_warnings=ignore_review_warnings,
        ),
        diagnostics=diagnostics,
    )
