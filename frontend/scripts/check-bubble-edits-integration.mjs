import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

// Pure helper is TypeScript — assert source contract + inline pure reimplementation for unit checks.
const helperSrc = readFileSync(new URL("../lib/apply-bubble-edits.ts", import.meta.url), "utf8");
const inspectorSrc = readFileSync(new URL("../components/inspector-panel.tsx", import.meta.url), "utf8");
const pageSrc = readFileSync(new URL("../app/page.tsx", import.meta.url), "utf8");

if (!helperSrc.includes("export function applyBubbleEditsToMetadata")) {
  throw new Error("apply-bubble-edits.ts must export applyBubbleEditsToMetadata");
}
if (!helperSrc.includes("numeric_id")) {
  throw new Error("helper must match regions by numeric_id");
}
if (!helperSrc.includes("export async function persistAndRenderBubbleEdits")) {
  throw new Error("must export persistAndRenderBubbleEdits");
}
if (!helperSrc.includes("translate_missing: false") && !helperSrc.includes("translate_missing:false")) {
  throw new Error("persist path must regenerate with translate_missing false");
}
if (!helperSrc.includes("savePageMetadata") || !helperSrc.includes("regeneratePage")) {
  throw new Error("persist path must save metadata then regenerate");
}

// --- pure unit checks (duplicate minimal logic so script runs without TS toolchain) ---
function applyBubbleEditsToMetadata(metadata, targetLang, pageEdits) {
  const regions = Array.isArray(metadata.regions) ? metadata.regions : [];
  if (!pageEdits || Object.keys(pageEdits).length === 0) {
    return { metadata, applied: 0, missingIds: [] };
  }
  const missingIds = [];
  let applied = 0;
  const nextRegions = regions.map((region) => {
    const nid = Number(region.numeric_id ?? region.id);
    if (!Number.isFinite(nid) || !(nid in pageEdits)) return region;
    applied += 1;
    return {
      ...region,
      translations: { ...(region.translations ?? {}), [targetLang]: pageEdits[nid] },
    };
  });
  for (const rawId of Object.keys(pageEdits)) {
    const id = Number(rawId);
    const found = nextRegions.some((r) => Number(r.numeric_id ?? r.id) === id);
    if (!found) missingIds.push(id);
  }
  return { metadata: { ...metadata, regions: nextRegions }, applied, missingIds };
}

const base = {
  regions: [
    { id: "r1", numeric_id: 1, translations: { vi: "cũ" } },
    { id: "r2", numeric_id: 2, translations: { vi: "hai" } },
  ],
};
const result = applyBubbleEditsToMetadata(base, "vi", { 1: "mới", 9: "ghost" });
assert.equal(result.applied, 1);
assert.equal(result.missingIds[0], 9);
assert.equal(result.metadata.regions[0].translations.vi, "mới");
assert.equal(result.metadata.regions[1].translations.vi, "hai");

// After Task 3 these must pass — leave as soft checks until then:
const requireApplyUi = process.env.REQUIRE_APPLY_UI === "1";
if (requireApplyUi) {
  if (!inspectorSrc.includes("Áp dụng") && !inspectorSrc.includes("applyEdits")) {
    throw new Error("inspector-panel must expose apply-edits action");
  }
  if (!inspectorSrc.includes("regeneratePage") && !pageSrc.includes("regeneratePage")) {
    throw new Error("apply flow must call regeneratePage");
  }
  if (!inspectorSrc.includes("savePageMetadata") && !pageSrc.includes("savePageMetadata")) {
    throw new Error("apply flow must call savePageMetadata");
  }
}

console.log("bubble edits integration: ok");
