import type { PageMetadata, Region, TargetLanguage } from "@/lib/api-client";

export type PageBubbleEdits = Record<number, string>;

export type ApplyBubbleEditsResult = {
  metadata: PageMetadata;
  applied: number;
  missingIds: number[];
};

function regionNumericId(region: Region): number | null {
  const raw = region.numeric_id ?? region.id;
  const n = Number(raw);
  return Number.isFinite(n) ? n : null;
}

/**
 * Merge inspector textarea edits into page metadata translations.
 * Keys in pageEdits are bubble ids (== region.numeric_id).
 */
export function applyBubbleEditsToMetadata(
  metadata: PageMetadata,
  targetLang: TargetLanguage | string,
  pageEdits: PageBubbleEdits | undefined,
): ApplyBubbleEditsResult {
  const regions = Array.isArray(metadata.regions) ? metadata.regions : [];
  if (!pageEdits || Object.keys(pageEdits).length === 0) {
    return { metadata, applied: 0, missingIds: [] };
  }

  let applied = 0;
  const nextRegions: Region[] = regions.map((region) => {
    const nid = regionNumericId(region);
    if (nid == null || !(nid in pageEdits)) return region;
    applied += 1;
    return {
      ...region,
      translations: {
        ...(region.translations ?? {}),
        [targetLang]: pageEdits[nid],
      },
    };
  });

  const missingIds: number[] = [];
  for (const key of Object.keys(pageEdits)) {
    const id = Number(key);
    if (!Number.isFinite(id)) continue;
    const found = nextRegions.some((region) => regionNumericId(region) === id);
    if (!found) missingIds.push(id);
  }

  return {
    metadata: { ...metadata, regions: nextRegions },
    applied,
    missingIds,
  };
}

export function countEditsForTarget(
  editsByTarget: Partial<Record<TargetLanguage, Record<number, Record<number, string>>>>,
  targetLanguage: TargetLanguage,
): number {
  const byPage = editsByTarget[targetLanguage];
  if (!byPage) return 0;
  let total = 0;
  for (const pageEdits of Object.values(byPage)) {
    total += Object.keys(pageEdits).length;
  }
  return total;
}

export function pagesWithEdits(
  editsByTarget: Partial<Record<TargetLanguage, Record<number, Record<number, string>>>>,
  targetLanguage: TargetLanguage,
): number[] {
  const byPage = editsByTarget[targetLanguage];
  if (!byPage) return [];
  return Object.keys(byPage)
    .map(Number)
    .filter((n) => Number.isFinite(n) && Object.keys(byPage[n] ?? {}).length > 0)
    .sort((a, b) => a - b);
}
