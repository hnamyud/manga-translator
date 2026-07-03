"use client";

import { useState } from "react";
import { toast } from "sonner";
import { exportArchive, ExportFormat, PageResult } from "@/lib/api-client";
import { Button } from "@/components/ui/button";
import { JobEvent } from "@/lib/api-client";
import { ProgressLog } from "@/components/progress-log";

type Props = {
  page: PageResult | null | undefined;
  events: JobEvent[];
  folderPath: string;
  editsByPage: Record<number, Record<number, string>>;
  onEditBubble: (pageNumber: number, bubbleId: number, text: string) => void;
};

export function InspectorPanel({ page, events, folderPath, editsByPage, onEditBubble }: Props) {
  const [format, setFormat] = useState<ExportFormat>("CBZ");
  const [exporting, setExporting] = useState(false);

  const MAX_ROWS = 12;

  const bubbles = page?.bubbles ?? [];
  const showEditor = page != null && bubbles.length > 0;
  const edits = page?.page != null ? editsByPage[page.page] ?? {} : {};
  const hasEdits = Object.keys(edits).length > 0;

  async function handleExport() {
    if (!folderPath.trim()) {
      toast.error("Chọn thư mục trước");
      return;
    }
    setExporting(true);
    try {
      const result = await exportArchive({ folder_path: folderPath.trim(), format });
      toast.success(`Đã export: ${result.archive_path}`);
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
      <header className="flex h-12 items-center justify-between border-b border-border bg-card px-4">
        <h2 className="font-mono text-xs uppercase tracking-tight text-foreground">
          So sánh bản dịch
        </h2>
        <span className="font-mono text-[10px] text-muted-foreground">
          {bubbles.length} phân đoạn
        </span>
      </header>

      {showEditor ? (
        <>
          <div className="flex border-b border-border bg-card font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
            <div className="w-1/2 border-r border-border p-2">GỐC (JP)</div>
            <div className="w-1/2 p-2">BẢN DỊCH (VI)</div>
          </div>
          <div className="flex-1 overflow-y-auto">
            {bubbles.map((bubble) => {
              const text = editsByPage[page.page]?.[bubble.id] ?? bubble.text_vi;

              return (
                <div
                  key={bubble.id}
                  className="flex border-b border-border transition-colors hover:bg-muted/50"
                >
                  <div className="w-1/2 border-r border-border bg-muted p-3 font-mono text-xs leading-relaxed text-muted-foreground select-none">
                    {bubble.text_jp}
                  </div>
                  <div className="w-1/2 p-3">
                    <textarea
                      aria-label={`Bản dịch cho bubble ${bubble.id}`}
                      value={text}
                      onChange={(event) => onEditBubble(page.page, bubble.id, event.target.value)}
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
                      className="w-full resize-none border-none bg-transparent p-0 font-mono text-xs leading-relaxed text-foreground focus:outline-none"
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
        <div className="flex items-center gap-2">
          <label className="font-mono text-[10px] uppercase tracking-widest text-muted-foreground">
            Định dạng:
          </label>
          <select
            aria-label="Định dạng export"
            value={format}
            onChange={(event) => setFormat(event.target.value as ExportFormat)}
            disabled={exporting}
            className="rounded border border-border bg-background px-2 py-1 text-xs text-foreground"
          >
            <option value="CBZ">CBZ</option>
            <option value="ZIP">ZIP</option>
          </select>
        </div>
        <Button
          type="button"
          variant="default"
          onClick={handleExport}
          disabled={exporting}
          className="w-full"
        >
          {exporting ? "Đang export..." : "Xuất file"}
        </Button>
        {hasEdits ? (
          <p
            className="rounded border border-destructive/40 bg-destructive/10 px-3 py-2 text-xs text-destructive"
            role="alert"
          >
            Có bản dịch đã chỉnh. Export sẽ KHÔNG ghi các thay đổi này.
          </p>
        ) : null}
      </footer>
    </aside>
  );
}
