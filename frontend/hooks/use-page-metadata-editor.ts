"use client";

import { useEffect, useMemo, useState } from "react";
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

type JsonField = "bbox" | "bubble_bbox" | "render_polygon" | "text_boxes" | "render" | "translation_segments";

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
  const [metadata, setMetadata] = useState<PageMetadata | null>(null);
  const [artifacts, setArtifacts] = useState<PageArtifacts>(initialArtifacts);
  const [selectedRegionId, setSelectedRegionId] = useState<string | null>(null);
  const [jsonDrafts, setJsonDrafts] = useState<Record<string, string>>({});
  const [jsonErrors, setJsonErrors] = useState<Record<string, string>>({});
  const [loadingMetadata, setLoadingMetadata] = useState(true);
  const [saving, setSaving] = useState(false);
  const [regenerating, setRegenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState<string | null>(null);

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
  }, [folderPath, pageId]);

  const regions = useMemo(
    () => (Array.isArray(metadata?.regions) ? metadata.regions : []),
    [metadata],
  );

  const selectedRegion =
    regions.find((region) => String(region.id) === selectedRegionId) ??
    regions[0] ??
    null;

  const hasJsonErrors = Object.keys(jsonErrors).length > 0;

  function updateRegion(regionId: string | number, patch: Partial<Region>) {
    if (!metadata) return;

    setMetadata({
      ...metadata,
      regions: regions.map((region) =>
        String(region.id) === String(regionId) ? { ...region, ...patch } : region,
      ),
    });
    setStatus(null);
  }

  function updateSelectedRegion(patch: Partial<Region>) {
    if (!selectedRegion) return;
    updateRegion(selectedRegion.id, patch);
  }

  function updateRegionTranslation(regionId: string | number, targetLang: string, text: string) {
    const region = regions.find((item) => String(item.id) === String(regionId));
    if (!region) return;

    updateRegion(regionId, {
      translations: {
        ...(region.translations ?? {}),
        [targetLang]: text,
      },
    });
  }

  function updateJsonField(regionId: string | number, field: JsonField, value: string) {
    setJsonDrafts((current) => ({ ...current, [`${regionId}:${field}`]: value }));

    try {
      updateRegion(regionId, { [field]: value.trim() ? JSON.parse(value) : undefined });
      setJsonErrors((current) => {
        const next = { ...current };
        delete next[`${regionId}:${field}`];
        return next;
      });
    } catch {
      setJsonErrors((current) => ({
        ...current,
        [`${regionId}:${field}`]: `${field} phải là JSON hợp lệ trước khi lưu.`,
      }));
    }
  }

  async function saveMetadata() {
    if (!metadata) return null;
    if (hasJsonErrors) {
      const message = "Sửa JSON không hợp lệ trước khi lưu.";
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
      setStatus("Đã lưu metadata.");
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
  }: {
    provider: Provider;
    style: Style;
    translateMissing: boolean;
    targetLanguage: TargetLanguage;
  }) {
    if (hasJsonErrors) {
      const message = "Sửa JSON không hợp lệ trước khi regenerate.";
      setStatus(message);
      throw new Error(message);
    }

    setRegenerating(true);
    setStatus(null);

    try {
      if (metadata) {
        await savePageMetadata({ folder_path: folderPath, page_id: pageId, metadata });
      }

      const result = await regeneratePage({
        folder_path: folderPath,
        page_id: pageId,
        source_lang: sourceLanguage,
        target_lang: targetLanguage,
        provider,
        style,
        translate_missing: translateMissing,
      });

      setArtifacts(result.artifacts);

      let refreshed: PageMetadata | null = metadata;
      try {
        const fetched = await getPageMetadata({ folder_path: folderPath, page_id: pageId });
        refreshed = fetched;
        setMetadata(fetched);
        setSelectedRegionId((current) => current ?? firstRegionId(fetched));
      } catch {
        // metadata re-fetch failed, but regenerate succeeded; keep existing metadata
      }
      setJsonDrafts({});
      setJsonErrors({});
      const warnings = result.warnings ?? [];
      setStatus(warnings.length > 0 ? warnings.join(" ") : "Đã tạo lại trang từ metadata.");

      return { ...result, metadata: refreshed };
    } finally {
      setRegenerating(false);
    }
  }

  return {
    metadata,
    artifacts,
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
    setStatus,
    setSelectedRegionId,
    updateRegion,
    updateSelectedRegion,
    updateRegionTranslation,
    updateJsonField,
    saveMetadata,
    regenerate,
  };
}

function firstRegionId(metadata: PageMetadata): string | null {
  const first = Array.isArray(metadata.regions) ? metadata.regions[0] : null;
  return first ? String(first.id) : null;
}
