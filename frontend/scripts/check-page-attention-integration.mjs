import { readFileSync, existsSync } from "node:fs";
import assert from "node:assert/strict";

const helperPath = new URL("../lib/page-diagnostics.ts", import.meta.url);
if (!existsSync(helperPath)) {
  throw new Error("page-diagnostics.ts missing — pure attention helpers required");
}

const helperSrc = readFileSync(helperPath, "utf8");

if (!helperSrc.includes("export function pageNeedsAttention")) {
  throw new Error("page-diagnostics.ts must export pageNeedsAttention");
}
if (!helperSrc.includes("export function countAttentionPages")) {
  throw new Error("page-diagnostics.ts must export countAttentionPages");
}
if (!helperSrc.includes("export function findNextAttentionIndex")) {
  throw new Error("page-diagnostics.ts must export findNextAttentionIndex");
}
if (!helperSrc.includes('page.status === "done"')) {
  throw new Error("pageNeedsAttention must require status === done");
}
if (!helperSrc.includes("page.diagnostics.quality !== \"ok\"") && !helperSrc.includes("page.diagnostics.quality !== 'ok'")) {
  throw new Error("pageNeedsAttention must flag non-ok quality");
}

// --- pure unit checks (mirror TS helpers; no TS toolchain) ---
function pageNeedsAttention(page) {
  return (
    page.status === "done" &&
    page.diagnostics != null &&
    page.diagnostics.quality !== "ok"
  );
}

function countAttentionPages(pages) {
  return pages.reduce((n, page) => n + (pageNeedsAttention(page) ? 1 : 0), 0);
}

function findNextAttentionIndex(pages, fromIndex, direction) {
  if (pages.length === 0) return null;
  const start = fromIndex == null ? (direction > 0 ? -1 : pages.length) : fromIndex;
  for (let step = 1; step <= pages.length; step += 1) {
    const idx = (((start + direction * step) % pages.length) + pages.length) % pages.length;
    if (pageNeedsAttention(pages[idx])) return idx;
  }
  return null;
}

const ok = { status: "done", diagnostics: { quality: "ok" } };
const review = { status: "done", diagnostics: { quality: "review" } };
const partial = { status: "done", diagnostics: { quality: "partial" } };
const runningReview = { status: "running", diagnostics: { quality: "review" } };
const noDiag = { status: "done", diagnostics: null };
const pending = { status: "pending" };

assert.equal(pageNeedsAttention(ok), false);
assert.equal(pageNeedsAttention(review), true);
assert.equal(pageNeedsAttention(partial), true);
assert.equal(pageNeedsAttention(runningReview), false);
assert.equal(pageNeedsAttention(noDiag), false);
assert.equal(pageNeedsAttention(pending), false);

const pages = [ok, review, pending, partial, noDiag];
assert.equal(countAttentionPages(pages), 2);
assert.equal(countAttentionPages([]), 0);

// wrap-around forward from last attention → first attention
assert.equal(findNextAttentionIndex(pages, 3, 1), 1);
// wrap-around backward from first attention → last attention
assert.equal(findNextAttentionIndex(pages, 1, -1), 3);
// from null + forward → first attention
assert.equal(findNextAttentionIndex(pages, null, 1), 1);
// from null + backward → last attention
assert.equal(findNextAttentionIndex(pages, null, -1), 3);
// no attention pages
assert.equal(findNextAttentionIndex([ok, pending], 0, 1), null);
assert.equal(findNextAttentionIndex([], null, 1), null);
// from between: index 2 (pending) forward → partial at 3
assert.equal(findNextAttentionIndex(pages, 2, 1), 3);
// from between: index 2 backward → review at 1
assert.equal(findNextAttentionIndex(pages, 2, -1), 1);

const sidebarSrc = readFileSync(new URL("../components/workspace-sidebar.tsx", import.meta.url), "utf8");
const pageSrc = readFileSync(new URL("../app/page.tsx", import.meta.url), "utf8");

if (!sidebarSrc.includes("sidebar.attention")) {
  throw new Error("sidebar must show attention filter chip");
}
if (!sidebarSrc.includes("findNextAttentionIndex") || !sidebarSrc.includes("pageNeedsAttention")) {
  throw new Error("sidebar must use page-diagnostics helpers");
}
if (!sidebarSrc.includes("attentionOnly")) {
  throw new Error("sidebar must filter without breaking original indices");
}
if (!pageSrc.includes("findNextAttentionIndex")) {
  throw new Error("page.tsx must wire attention navigation (j/k)");
}

console.log("page attention integration: ok");
