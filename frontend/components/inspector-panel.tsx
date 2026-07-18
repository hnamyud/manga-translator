"use client";

import { useState } from "react";
import { toast } from "sonner";
import {
  bubbleSourceText,
  bubbleTranslatedText,
  exportArchive,
  ExportFormat,
  JobEvent,
  PageResult,
  Provider,
  SourceLanguage,
  Style,
  TargetLanguage,
} from "@/lib/api-client";
import {
  countEditsForTarget,
  persistAndRenderBubbleEdits,
} from "@/lib/apply-bubble-edits";
import { Button } from "@/components/ui/button";
import { ProgressLog } from "@/components/progress-log";

type Props = {
  page: PageResult | null | undefined;
  events: JobEvent[];
  folderPath: string;
  targetLanguage: TargetLanguage;
  sourceLanguage: SourceLanguage;
  provider: Provider;
  style: Style;
  pages: PageResult[];
  editsByTarget: Partial<Record<TargetLanguage, Record<number, Record<number, string>>>>;
  onEditBubble: (
    targetLanguage: TargetLanguage,
    pageNumber: number,
    bubbleId: number,
    text: string,
  ) => void;
  onPageBubblesChange: (
    pageNumber: number,
    bubbles: PageResult["bubbles"],
    imagePath?: string | null,
    diagnostics?: PageResult["diagnostics"],
  ) => void;
  onClearTargetEdits: (targetLanguage: TargetLanguage) => void;
};

export function InspectorPanel({
  page,
  events,
  folderPath,
  targetLanguage,
  sourceLanguage,
  provider,
  style,
  pages,
  editsByTarget,
  onEditBubble,
  onPageBubblesChange,
  onClearTargetEdits,
}: Props) {
  const [format, setFormat] = useState<ExportFormat>("CBZ");
  const [exporting, setExporting] = useState(false);
  const [applying, setApplying] = useState(false);

  const MAX_ROWS = 12;

  const bubbles = page?.bubbles ?? [];
  const showEditor = page != null && bubbles.length > 0;
  const edits = page?.page != null ? editsByTarget[targetLanguage]?.[page.page] ?? {} : {};
  const totalEdits = countEditsForTarget(editsByTarget, targetLanguage);
  const busy = exporting || applying;

  async function handleApplyEdits() {
    if (!folderPath.trim()) {
      toast.error("Chọn thư mục trước");
      return;
    }
    const pageEdits = editsByTarget[targetLanguage] ?? {};
    if (countEditsForTarget(editsByTarget, targetLanguage) === 0) {
      toast.error("Không có chỉnh sửa nào để áp dụng");
      return;
    }
    setApplying(true);
    try {
      const result = await persistAndRenderBubbleEdits({
        folderPath: folderPath.trim(),
        targetLanguage,
        sourceLanguage,
        provider,
        style,
        pages,
        pageEdits,
      });
      for (const pageResult of result.pages) {
        // updatePageBubbles already drops edits for this pageNumber.
        onPageBubblesChange(
          pageResult.pageNumber,
          pageResult.bubbles,
          pageResult.imagePath,
          pageResult.diagnostics,
        );
      }
      // Only wipe remaining target edits when every dirty page applied.
      // Partial apply must leave unapplied page edits intact.
      const dirtyPages = Object.keys(pageEdits)
        .map(Number)
        .filter((pageNumber) => {
          const edits = pageEdits[pageNumber];
          return edits != null && Object.keys(edits).length > 0;
        });
      const appliedPages = new Set(result.pages.map((p) => p.pageNumber));
      if (dirtyPages.every((pageNumber) => appliedPages.has(pageNumber))) {
        onClearTargetEdits(targetLanguage);
      }
      if (result.totalApplied > 0) {
        toast.success(
          `Đã áp dụng ${result.totalApplied} chỉnh sửa · ${result.pages.length} trang render lại`,
        );
      }
      if (result.warnings.length > 0) {
        toast.warning(result.warnings.join(" "), { duration: 8000 });
      }
      if (result.totalApplied === 0 && result.warnings.length === 0) {
        toast.error("Không áp dụng được chỉnh sửa nào");
      }
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setApplying(false);
    }
  }

  async function handleExport() {
    if (!folderPath.trim()) {
      toast.error("Chọn thư mục trước");
      return;
    }
    if (totalEdits > 0) {
      toast.error(
        `${totalEdits} chỉnh sửa chưa lưu. Áp dụng & render trước khi export.`,
      );
      return;
    }
    setExporting(true);
    try {
      const result = await exportArchive({
        folder_path: folderPath.trim(),
        format,
        target_lang: targetLanguage,
      });
      toast.success(
        `Đã export: ${result.archive_path} · ${result.rendered_count ?? 0} render · ${result.preserved_count ?? 0} giữ gốc`,
      );
      const warnings = result.warnings ?? [];
      if (warnings.length > 0) {
        toast.warning(warnings.join(" "), { duration: 8000 });
      }
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setExporting(false);
    }
  }

  return (
    <aside
      className="flex w-[360px] shrink-0 flex-col border-l border-border bg-card"
      aria-label="So sánh bản dịch"
    >
      <header className="flex h-11 items-center justify-between border-b border-border bg-card px-4">
        <h2 className="text-[13px] font-semibold tracking-tight text-foreground">
          So sánh bản dịch
        </h2>
        <span className="font-mono text-[10px] tabular-nums text-muted-foreground">
          {bubbles.length} phân đoạn
        </span>
      </header>

      {showEditor ? (
        <>
          <div className="flex border-b border-border bg-muted/40 font-mono text-[10px] uppercase tracking-[0.12em] text-muted-foreground">
            <div className="w-1/2 border-r border-border px-3 py-2">Vùng / gốc</div>
            <div className="w-1/2 px-3 py-2">Bản dịch ({targetLanguage.toUpperCase()})</div>
          </div>
          <div className="flex-1 overflow-y-auto">
            {bubbles.map((bubble) => {
              const text = edits[bubble.id] ?? bubbleTranslatedText(bubble, targetLanguage);

              return (
                <div
                  key={bubble.id}
                  className="flex border-b border-border transition-colors hover:bg-muted/50"
                >
                  <div className="w-1/2 border-r border-border bg-muted p-3 font-mono text-xs leading-relaxed text-muted-foreground select-none">
                    {bubbleSourceText(bubble)}
                  </div>
                  <div className="w-1/2 p-3">
                    <textarea
                      aria-label={`Bản dịch cho bubble ${bubble.id}`}
                      value={text}
                      disabled={busy}
                      onChange={(event) =>
                        onEditBubble(targetLanguage, page.page, bubble.id, event.target.value)
                      }
                      rows={Math.min(
                        MAX_ROWS,
                        Math.max(
                          1,
                          text.split("\n").reduce(
                            (sum, line) => sum + Math.max(1, Math.ceil(line.length / 24)),
                            0,
                          ),
                        ),
                      )}
                      className="w-full resize-none border-none bg-transparent p-0 font-mono text-xs leading-relaxed text-foreground focus:outline-none disabled:cursor-not-allowed disabled:opacity-60"
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </>
      ) : (
        <ProgressLog events={events} />
      )}

      <footer className="flex flex-col gap-2 border-t border-border p-4">
        <div className="flex items-center justify-between gap-2">
          <label className="font-mono text-[10px] uppercase tracking-[0.12em] text-muted-foreground">
            Định dạng
          </label>
          <select
            aria-label="Định dạng export"
            value={format}
            onChange={(event) => setFormat(event.target.value as ExportFormat)}
            disabled={busy}
            className="h-8 rounded-md border border-input bg-background px-2 text-xs text-foreground shadow-xs outline-none focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50"
          >
            <option value="CBZ">CBZ</option>
            <option value="ZIP">ZIP</option>
          </select>
        </div>
        {totalEdits > 0 ? (
          <Button
            type="button"
            variant="default"
            onClick={() => void handleApplyEdits()}
            disabled={busy}
            className="w-full"
          >
            {applying ? "Đang áp dụng…" : `Áp dụng & render (${totalEdits})`}
          </Button>
        ) : null}
        <Button
          type="button"
          variant={totalEdits > 0 ? "outline" : "default"}
          onClick={() => void handleExport()}
          disabled={busy}
          className="w-full"
        >
          {exporting ? "Đang export…" : "Xuất file"}
        </Button>
        {totalEdits > 0 ? (
          <p
            className="rounded-md border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs leading-relaxed text-amber-700 dark:text-amber-400"
            role="status"
          >
            {totalEdits} chỉnh sửa chưa lưu. Export bị chặn — bấm Áp dụng & render trước.
          </p>
        ) : null}
      </footer>
    </aside>
  );
}
