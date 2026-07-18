import type { PageResult } from "@/lib/api-client";

export function pageNeedsAttention(page: PageResult): boolean {
  return (
    page.status === "done" &&
    page.diagnostics != null &&
    page.diagnostics.quality !== "ok"
  );
}

export function countAttentionPages(pages: readonly PageResult[]): number {
  return pages.reduce((n, page) => n + (pageNeedsAttention(page) ? 1 : 0), 0);
}

export function findNextAttentionIndex(
  pages: readonly PageResult[],
  fromIndex: number | null,
  direction: 1 | -1,
): number | null {
  if (pages.length === 0) return null;
  const start = fromIndex == null ? (direction > 0 ? -1 : pages.length) : fromIndex;
  for (let step = 1; step <= pages.length; step += 1) {
    const idx = (((start + direction * step) % pages.length) + pages.length) % pages.length;
    if (pageNeedsAttention(pages[idx])) return idx;
  }
  return null;
}
