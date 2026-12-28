"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  getPageMetadata,
  PageArtifacts,
  PageMetadata,
  Region,
  savePageMetadata,
  regeneratePage,
  Provider,
  SourceLanguage,
  Style,
  TargetLanguage,
} from "@/lib/api-client";
import { useI18n } from "@/components/i18n-provider";

type JsonField = "bbox" | "bubble_bbox" | "render_polygon" | "text_boxes" | "render" | "translation_segments";

const MAX_HISTORY = 40;
const COALESCE_MS = 600;

function cloneMetadata(meta: PageMetadata): PageMetadata {
  return JSON.parse(JSON.stringify(meta)) as PageMetadata;
}

function asBox(raw: unknown): [number, number, number, number] | null {
  if (!Array.isArray(raw) || raw.length !== 4) return null;
  const nums = raw.map((v) => Number(v));
  if (nums.some((v) => !Number.isFinite(v))) return null;
  return [Math.round(nums[0]), Math.round(nums[1]), Math.round(nums[2]), Math.round(nums[3])];
}

export function usePageMetadataEditor({
  folderPath,
  pageId,
  initialArtifacts,
  sourceLanguage,
}: {
  folderPath: string;
  pageId: string;
  initialArtifacts: PageArtifacts;
  sourceLanguage: SourceLanguage;
}) {
  const { t } = useI18n();
  const [metadata, setMetadata] = useState<PageMetadata | null>(null);
  const [artifacts, setArtifacts] = useState<PageArtifacts>(initialArtifacts);
  const [selectedRegionId, setSelectedRegionId] = useState<string | null>(null);
  const [jsonDrafts, setJsonDrafts] = useState<Record<string, string>>({});
  const [jsonErrors, setJsonErrors] = useState<Record<string, string>>({});
  const [loadingMetadata, setLoadingMetadata] = useState(true);
  const [saving, setSaving] = useState(false);
  const [regenerating, setRegenerating] = useState(false);
  const [artifactVersion, setArtifactVersion] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState<string | null>(null);

  const [past, setPast] = useState<PageMetadata[]>([]);
  const [future, setFuture] = useState<PageMetadata[]>([]);
  const lastEditRef = useRef<{ key: string; at: number } | null>(null);

  const resetHistory = useCallback(() => {
    setPast([]);
    setFuture([]);
    lastEditRef.current = null;
  }, []);

  const commitMetadata = useCallback(
    (next: PageMetadata, coalesceKey?: string) => {
      if (!metadata) return;
      const now = Date.now();
      const lastEdit = lastEditRef.current;
      const shouldCoalesce =
        Boolean(coalesceKey) &&
        lastEdit !== null &&
        lastEdit.key === coalesceKey &&
        now - lastEdit.at < COALESCE_MS;

      if (!shouldCoalesce) {
        const snapshot = cloneMetadata(metadata);
        setPast((prev) => [...prev.slice(-(MAX_HISTORY - 1)), snapshot]);
      }
      setFuture([]);
      lastEditRef.current = coalesceKey ? { key: coalesceKey, at: now } : null;
      setMetadata(next);
      setStatus(null);
    },
    [metadata],
  );

  const undo = useCallback(() => {
    if (!metadata || past.length === 0) return false;
    const previous = past[past.length - 1];
    setPast((prev) => prev.slice(0, -1));
    setFuture((prev) => [cloneMetadata(metadata), ...prev.slice(0, MAX_HISTORY - 1)]);
    setMetadata(previous);
    setJsonDrafts({});
    setJsonErrors({});
    lastEditRef.current = null;
    setStatus(null);
    return true;
  }, [metadata, past]);

  const redo = useCallback(() => {
    if (!metadata || future.length === 0) return false;
    const next = future[0];
    setFuture((prev) => prev.slice(1));
    setPast((prev) => [...prev.slice(-(MAX_HISTORY - 1)), cloneMetadata(metadata)]);
    setMetadata(next);
    setJsonDrafts({});
    setJsonErrors({});
    lastEditRef.current = null;
    setStatus(null);
    return true;
  }, [metadata, future]);

  const canUndo = past.length > 0;
  const canRedo = future.length > 0;

  useEffect(() => {
    let cancelled = false;

    async function load() {
      setLoadingMetadata(true);
      setError(null);

      try {
        const result = await getPageMetadata({ folder_path: folderPath, page_id: pageId });
        if (cancelled) return;
        setMetadata(result);
        setSelectedRegionId(firstRegionId(result));
        setJsonDrafts({});
        setJsonErrors({});
        resetHistory();
        // Không bump artifactVersion ở đây — chỉ regenerate mới đổi ảnh,
        // bust khi load khiến preview refetch mỗi lần đổi trang.
      } catch (exc) {
        if (cancelled) return;
        setError(exc instanceof Error ? exc.message : String(exc));
      } finally {
        if (cancelled) return;
        setLoadingMetadata(false);
      }
    }

    void load();

    return () => {
      cancelled = true;
    };
  }, [folderPath, pageId, resetHistory]);

  const regions = useMemo(
    () => (Array.isArray(metadata?.regions) ? metadata.regions : []),
    [metadata],
  );

  const selectedRegion =
    regions.find((region) => String(region.id) === selectedRegionId) ??
    regions[0] ??
    null;

  const hasJsonErrors = Object.keys(jsonErrors).length > 0;

  function updateRegion(regionId: string | number, patch: Partial<Region>, coalesceKey?: string) {
    if (!metadata) return;

    commitMetadata(
      {
        ...metadata,
        regions: regions.map((region) =>
          String(region.id) === String(regionId) ? { ...region, ...patch } : region,
        ),
      },
      coalesceKey,
    );
  }

  function updateSelectedRegion(patch: Partial<Region>) {
    if (!selectedRegion) return;
    const isTextOnly = "source_text" in patch && Object.keys(patch).length === 1;
    updateRegion(
      selectedRegion.id,
      patch,
      isTextOnly ? `src:${String(selectedRegion.id)}` : undefined,
    );
  }

  function updateRegionTranslation(regionId: string | number, targetLang: string, text: string) {
    const region = regions.find((item) => String(item.id) === String(regionId));
    if (!region) return;

    updateRegion(
      regionId,
      {
        translations: {
          ...(region.translations ?? {}),
          [targetLang]: text,
        },
      },
      `tr:${String(regionId)}:${targetLang}`,
    );
  }

  function updateJsonField(regionId: string | number, field: JsonField, value: string) {
    setJsonDrafts((current) => ({ ...current, [`${regionId}:${field}`]: value }));

    try {
      updateRegion(
        regionId,
        { [field]: value.trim() ? JSON.parse(value) : undefined },
        `json:${String(regionId)}:${field}`,
      );
      setJsonErrors((current) => {
        const next = { ...current };
        delete next[`${regionId}:${field}`];
        return next;
      });
    } catch {
      setJsonErrors((current) => ({
        ...current,
        [`${regionId}:${field}`]: t("metadata.invalidJsonField", { field }),
      }));
    }
  }

  function replaceMetadataSnapshot(next: PageMetadata) {
    if (!metadata) {
      setMetadata(next);
      return;
    }
    commitMetadata(next);
  }

  function addRegion(bbox: [number, number, number, number], type: Region["type"] = "dialogue") {
    if (!metadata) return null;
    const [x1, y1, x2, y2] = bbox;
    const maxNum = regions.reduce((max, r) => Math.max(max, Number(r.numeric_id ?? 0) || 0), 0);
    const nextNum = maxNum + 1;
    const existingIds = new Set(regions.map((r) => String(r.id)));
    let suffix = nextNum;
    let newId = `p${pageId}_manual_${suffix}`;
    while (existingIds.has(newId)) {
      suffix += 1;
      newId = `p${pageId}_manual_${suffix}`;
    }
    const newRegion: Region = {
      id: newId,
      numeric_id: nextNum,
      type,
      bbox: [x1, y1, x2, y2],
      text_boxes: [[x1, y1, x2, y2]],
      source_text: "",
      confidence: 1.0,
      processing_state: "review",
      review_reasons: ["mask_incomplete"],
      geometry_mask: null,
      render_mask: null,
      translations: {},
      render: {},
    };
    commitMetadata({
      ...metadata,
      regions: [...regions, newRegion],
    });
    setSelectedRegionId(newId);
    return newRegion;
  }

  function deleteRegion(regionId: string | number) {
    if (!metadata) return;
    const remaining = regions.filter((r) => String(r.id) !== String(regionId));
    if (remaining.length === regions.length) return;
    commitMetadata({ ...metadata, regions: remaining });
    if (String(selectedRegionId) === String(regionId)) {
      setSelectedRegionId(remaining[0] ? String(remaining[0].id) : null);
    }
  }

  function mergeRegions(regionIds: Array<string | number>) {
    if (!metadata || regionIds.length < 2) return null;
    const idSet = new Set(regionIds.map(String));
    const toMerge = regions.filter((r) => idSet.has(String(r.id)));
    if (toMerge.length < 2) return null;

    const boxes = toMerge.map((r) => asBox(r.bbox)).filter((b): b is [number, number, number, number] => b !== null);
    if (boxes.length === 0) return null;
    const mergedBox: [number, number, number, number] = [
      Math.min(...boxes.map((b) => b[0])),
      Math.min(...boxes.map((b) => b[1])),
      Math.max(...boxes.map((b) => b[2])),
      Math.max(...boxes.map((b) => b[3])),
    ];
    const mergedTextBoxes = toMerge.flatMap((r) =>
      Array.isArray(r.text_boxes) ? r.text_boxes : [],
    );
    const mergedSource = toMerge
      .map((r) => String(r.source_text ?? "").trim())
      .filter(Boolean)
      .join(" ");
    const target = toMerge[0];
    const mergedRegion: Region = {
      ...target,
      bbox: mergedBox,
      text_boxes: mergedTextBoxes.length > 0 ? mergedTextBoxes : [mergedBox],
      source_text: mergedSource,
      processing_state: "review",
      review_reasons: Array.from(new Set([...(target.review_reasons ?? []), "mask_incomplete"])),
      geometry_mask: null,
      render_mask: null,
    };
    const nextRegions = regions
      .filter((r) => !idSet.has(String(r.id)) || String(r.id) === String(target.id))
      .map((r) => (String(r.id) === String(target.id) ? mergedRegion : r));
    commitMetadata({ ...metadata, regions: nextRegions });
    setSelectedRegionId(String(target.id));
    return mergedRegion;
  }

  function splitRegion(regionId: string | number, axis: "horizontal" | "vertical") {
    if (!metadata) return null;
    const target = regions.find((r) => String(r.id) === String(regionId));
    if (!target) return null;
    const box = asBox(target.bbox);
    if (!box) return null;
    const [x1, y1, x2, y2] = box;
    if (axis === "horizontal" && y2 - y1 < 16) return null;
    if (axis === "vertical" && x2 - x1 < 16) return null;

    const boxA: [number, number, number, number] =
      axis === "horizontal"
        ? [x1, y1, x2, Math.round((y1 + y2) / 2)]
        : [x1, y1, Math.round((x1 + x2) / 2), y2];
    const boxB: [number, number, number, number] =
      axis === "horizontal"
        ? [x1, Math.round((y1 + y2) / 2), x2, y2]
        : [Math.round((x1 + x2) / 2), y1, x2, y2];

    const maxNum = regions.reduce((max, r) => Math.max(max, Number(r.numeric_id ?? 0) || 0), 0);
    const existingIds = new Set(regions.map((r) => String(r.id)));
    let suffix = maxNum + 1;
    let newId = `p${pageId}_split_${suffix}`;
    while (existingIds.has(newId)) {
      suffix += 1;
      newId = `p${pageId}_split_${suffix}`;
    }

    const updatedA: Region = {
      ...target,
      bbox: boxA,
      text_boxes: [boxA],
      processing_state: "review",
      review_reasons: Array.from(new Set([...(target.review_reasons ?? []), "mask_incomplete"])),
      geometry_mask: null,
      render_mask: null,
    };
    const createdB: Region = {
      id: newId,
      numeric_id: maxNum + 1,
      type: target.type,
      bbox: boxB,
      text_boxes: [boxB],
      source_text: "",
      confidence: 1.0,
      processing_state: "review",
      review_reasons: ["mask_incomplete"],
      geometry_mask: null,
      render_mask: null,
      translations: {},
      render: {},
    };
    const nextRegions = regions.flatMap((r) =>
      String(r.id) === String(regionId) ? [updatedA, createdB] : [r],
    );
    commitMetadata({ ...metadata, regions: nextRegions });
    setSelectedRegionId(newId);
    return createdB;
  }

  function applyExternalArtifacts(nextArtifacts: PageArtifacts) {
    setArtifacts(nextArtifacts);
    setArtifactVersion(Date.now());
  }

  function bumpArtifactVersion() {
    setArtifactVersion(Date.now());
  }

  async function saveMetadata() {
    if (!metadata) return null;
    if (hasJsonErrors) {
      const message = t("metadata.fixJsonBeforeSave");
      setStatus(message);
      throw new Error(message);
    }

    setSaving(true);
    setStatus(null);

    try {
      const saved = await savePageMetadata({ folder_path: folderPath, page_id: pageId, metadata });
      setMetadata(saved);
      setSelectedRegionId((current) => current ?? firstRegionId(saved));
      setJsonDrafts({});
      setJsonErrors({});
      setStatus(t("metadata.saved"));
      return saved;
    } finally {
      setSaving(false);
    }
  }

  async function regenerate({
    provider,
    style,
    translateMissing,
    targetLanguage,
    metadataOverride,
    reviewOverrideRegionIds,
    focusRegionIds,
  }: {
    provider: Provider;
    style: Style;
    translateMissing: boolean;
    targetLanguage: TargetLanguage;
    metadataOverride?: PageMetadata;
    reviewOverrideRegionIds?: Array<string | number>;
    focusRegionIds?: Array<string | number>;
  }) {
    if (hasJsonErrors) {
      const message = t("metadata.fixJsonBeforeRender");
      setStatus(message);
      throw new Error(message);
    }

    setRegenerating(true);
    setStatus(null);
    let metadataOverridePersisted = false;

    try {
      const metadataToPersist = metadataOverride ?? metadata;
      let refreshed: PageMetadata | null = metadataToPersist;
      if (metadataToPersist) {
        const saved = await savePageMetadata({
          folder_path: folderPath,
          page_id: pageId,
          metadata: metadataToPersist,
        });
        refreshed = saved;
        setMetadata(saved);
        metadataOverridePersisted = metadataOverride != null;
      }

      const result = await regeneratePage({
        folder_path: folderPath,
        page_id: pageId,
        source_lang: sourceLanguage,
        target_lang: targetLanguage,
        provider,
        style,
        translate_missing: translateMissing,
        review_override_region_ids: reviewOverrideRegionIds?.map(String),
        focus_region_ids: focusRegionIds?.map(String),
      });

      setArtifacts(result.artifacts);
      setArtifactVersion(Date.now());

      let metadataRefreshError: string | null = null;
      try {
        const fetched = await getPageMetadata({ folder_path: folderPath, page_id: pageId });
        refreshed = fetched;
        setMetadata(fetched);
        setSelectedRegionId((current) => current ?? firstRegionId(fetched));
      } catch (exc) {
        const detail = exc instanceof Error ? exc.message : String(exc);
        metadataRefreshError = t("metadata.refreshFailed", { error: detail });
      }
      setJsonDrafts({});
      setJsonErrors({});
      const warnings = [...(result.warnings ?? [])];
      if (metadataRefreshError) {
        warnings.push(metadataRefreshError);
      }
      setStatus(warnings.length > 0 ? warnings.join(" ") : t("metadata.regenerated"));

      return { ...result, warnings, metadata: refreshed, metadataRefreshError };
    } catch (exc) {
      if (metadataOverridePersisted) {
        const detail = exc instanceof Error ? exc.message : String(exc);
        throw new Error(t("metadata.renderFailedAfterSave", { error: detail }), {
          cause: exc,
        });
      }
      throw exc;
    } finally {
      setRegenerating(false);
    }
  }

  return {
    metadata,
    artifacts,
    artifactVersion,
    regions,
    selectedRegion,
    selectedRegionId,
    jsonDrafts,
    jsonErrors,
    loadingMetadata,
    saving,
    regenerating,
    error,
    status,
    hasJsonErrors,
    canUndo,
    canRedo,
    undo,
    redo,
    setStatus,
    setSelectedRegionId,
    updateRegion,
    updateSelectedRegion,
    updateRegionTranslation,
    updateJsonField,
    replaceMetadataSnapshot,
    addRegion,
    deleteRegion,
    mergeRegions,
    splitRegion,
    applyExternalArtifacts,
    bumpArtifactVersion,
    saveMetadata,
    regenerate,
  };
}

function firstRegionId(metadata: PageMetadata): string | null {
  const first = Array.isArray(metadata.regions) ? metadata.regions[0] : null;
  return first ? String(first.id) : null;
}
