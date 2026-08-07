import {
  getPageMetadata,
  regeneratePage,
  savePageMetadata,
  type PageMetadata,
  type PageResult,
  type Provider,
  type Region,
  type SourceLanguage,
  type Style,
  type TargetLanguage,
} from "@/lib/api-client";

export type PageBubbleEdits = Record<number, string>;

export type ApplyBubbleEditsResult = {
  metadata: PageMetadata;
  applied: number;
  missingIds: number[];
};

export type PersistBubbleEditsInput = {
  folderPath: string;
  targetLanguage: TargetLanguage;
  sourceLanguage: SourceLanguage;
  provider: Provider;
  style: Style;
  pages: PageResult[];
  /** pageNumber → bubbleId → text */
  pageEdits: Record<number, Record<number, string>>;
  formatWarning?: (
    kind: "missingPageId" | "missingBubbles" | "noEditsApplied",
    params: { page: number; ids?: string },
  ) => string;
};

export type PersistBubbleEditsPageResult = {
  pageNumber: number;
  pageId: string;
  applied: number;
  missingIds: number[];
  bubbles: PageResult["bubbles"];
  imagePath: string | null;
  diagnostics: PageResult["diagnostics"];
};

export type PersistBubbleEditsResult = {
  pages: PersistBubbleEditsPageResult[];
  totalApplied: number;
  warnings: string[];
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

/**
 * For each page with edits: GET metadata → merge → PUT → regenerate(translate_missing=false).
 * Skips pages without page_id or without edits.
 */
export async function persistAndRenderBubbleEdits(
  input: PersistBubbleEditsInput,
): Promise<PersistBubbleEditsResult> {
  const warnings: string[] = [];
  const results: PersistBubbleEditsPageResult[] = [];
  let totalApplied = 0;
  const formatWarning = input.formatWarning ?? ((kind, params) => {
    if (kind === "missingPageId") return `Page ${params.page}: missing page_id; skipped.`;
    if (kind === "missingBubbles") return `Page ${params.page}: bubbles ${params.ids ?? ""} were not found.`;
    return `Page ${params.page}: no edits were applied.`;
  });

  const pageNumbers = Object.keys(input.pageEdits)
    .map(Number)
    .filter((n) => Number.isFinite(n))
    .sort((a, b) => a - b);

  for (const pageNumber of pageNumbers) {
    const edits = input.pageEdits[pageNumber];
    if (!edits || Object.keys(edits).length === 0) continue;

    const page = input.pages.find((p) => p.page === pageNumber);
    if (!page?.page_id) {
      warnings.push(formatWarning("missingPageId", { page: pageNumber }));
      continue;
    }

    const metadata = await getPageMetadata({
      folder_path: input.folderPath,
      page_id: page.page_id,
    });
    const merged = applyBubbleEditsToMetadata(metadata, input.targetLanguage, edits);
    if (merged.missingIds.length > 0) {
      warnings.push(formatWarning("missingBubbles", {
        page: pageNumber,
        ids: merged.missingIds.join(", "),
      }));
    }
    if (merged.applied === 0) {
      warnings.push(formatWarning("noEditsApplied", { page: pageNumber }));
      continue;
    }

    await savePageMetadata({
      folder_path: input.folderPath,
      page_id: page.page_id,
      metadata: merged.metadata,
    });

    const regenerated = await regeneratePage({
      folder_path: input.folderPath,
      page_id: page.page_id,
      source_lang: input.sourceLanguage,
      target_lang: input.targetLanguage,
      provider: input.provider,
      style: input.style,
      translate_missing: false,
    });

    totalApplied += merged.applied;
    results.push({
      pageNumber,
      pageId: page.page_id,
      applied: merged.applied,
      missingIds: merged.missingIds,
      bubbles: regenerated.bubbles,
      imagePath: regenerated.artifacts.final_image_path,
      diagnostics: regenerated.diagnostics ?? null,
    });

    if (regenerated.warnings?.length) {
      warnings.push(...regenerated.warnings);
    }
  }

  return { pages: results, totalApplied, warnings };
}
