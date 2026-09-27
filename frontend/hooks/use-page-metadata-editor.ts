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
import { useI18n } from "@/components/i18n-provider";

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
        [`${regionId}:${field}`]: t("metadata.invalidJsonField", { field }),
      }));
    }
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
