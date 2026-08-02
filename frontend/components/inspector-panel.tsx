"use client";

import { useState, useSyncExternalStore } from "react";
import { PanelRightClose, PanelRightOpen } from "lucide-react";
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
import { useI18n } from "@/components/i18n-provider";
import { cn } from "@/lib/utils";

// Collapse state: session store + localStorage, pattern giống nav-rail.tsx.
const INSPECTOR_KEY = "manga-translator-inspector-collapsed";
let collapsedState = false;
if (typeof window !== "undefined") {
  try {
    collapsedState = window.localStorage.getItem(INSPECTOR_KEY) === "1";
  } catch {
    collapsedState = false;
  }
}
const collapseFollowers = new Set<() => void>();

function subscribeCollapse(follower: () => void) {
  collapseFollowers.add(follower);
  return () => {
    collapseFollowers.delete(follower);
  };
}

function setInspectorCollapsed(next: boolean) {
  collapsedState = next;
  try {
    window.localStorage.setItem(INSPECTOR_KEY, next ? "1" : "0");
  } catch {
    // storage bị chặn — vẫn giữ state trong session
  }
  collapseFollowers.forEach((follower) => follower());
}

function useInspectorCollapsed(): boolean {
  return useSyncExternalStore(
    subscribeCollapse,
    () => collapsedState,
    () => false,
  );
}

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
  const { t } = useI18n();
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
      toast.error(t("inspector.selectFolder"));
      return;
    }
    const pageEdits = editsByTarget[targetLanguage] ?? {};
    if (countEditsForTarget(editsByTarget, targetLanguage) === 0) {
      toast.error(t("inspector.noEdits"));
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
        formatWarning: (kind, params) => {
          const key = kind === "missingPageId"
            ? "inspector.warningMissingPageId"
            : kind === "missingBubbles"
              ? "inspector.warningMissingBubbles"
              : "inspector.warningNoEditsApplied";
          return t(key, params);
        },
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
          t("inspector.applied", { edits: result.totalApplied, pages: result.pages.length }),
        );
      }
      if (result.warnings.length > 0) {
        toast.warning(result.warnings.join(" "), { duration: 8000 });
      }
      if (result.totalApplied === 0 && result.warnings.length === 0) {
        toast.error(t("inspector.applyFailed"));
      }
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setApplying(false);
    }
  }

  async function handleExport() {
    if (!folderPath.trim()) {
      toast.error(t("inspector.selectFolder"));
      return;
    }
    if (totalEdits > 0) {
      toast.error(
        t("inspector.unsavedBeforeExport", { count: totalEdits }),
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
        t("inspector.exported", { path: result.archive_path, rendered: result.rendered_count ?? 0, preserved: result.preserved_count ?? 0 }),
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

  const collapsed = useInspectorCollapsed();
  const CollapseIcon = collapsed ? PanelRightOpen : PanelRightClose;

  return (
    <aside
      className={cn(
        "flex shrink-0 flex-col overflow-hidden border-l border-border bg-card transition-[width] duration-[180ms] ease-out",
        collapsed ? "w-12" : "w-[360px]",
      )}
      aria-label={t("inspector.title")}
    >
      {collapsed ? (
        <div className="flex flex-1 flex-col items-center gap-2 py-2">
          <button
            type="button"
            onClick={() => setInspectorCollapsed(false)}
            aria-label={t("inspector.expand")}
            className="flex size-8 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
          >
            <CollapseIcon className="size-[17px]" strokeWidth={1.75} aria-hidden="true" />
          </button>
          {bubbles.length > 0 ? (
            <span className="rounded-full bg-muted px-1.5 py-0.5 font-mono text-[10px] tabular-nums text-muted-foreground">
              {bubbles.length}
            </span>
          ) : null}
          <span
            className="mt-1 font-mono text-[10px] uppercase tracking-[0.14em] text-muted-foreground [writing-mode:vertical-rl]"
            aria-hidden="true"
          >
            {t("inspector.title")}
          </span>
        </div>
      ) : (
        <>
      <header className="flex h-11 items-center justify-between border-b border-border bg-card px-4">
        <h2 className="text-[13px] font-semibold tracking-tight text-foreground">
          {t("inspector.title")}
        </h2>
        <div className="flex items-center gap-2">
          <span className="font-mono text-[10px] tabular-nums text-muted-foreground">
            {t("inspector.segmentCount", { count: bubbles.length })}
          </span>
          <button
            type="button"
            onClick={() => setInspectorCollapsed(true)}
            aria-label={t("inspector.collapse")}
            className="flex size-7 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
          >
            <CollapseIcon className="size-[17px]" strokeWidth={1.75} aria-hidden="true" />
          </button>
        </div>
      </header>

      {showEditor ? (
        <>
          <div className="flex border-b border-border bg-muted/40 font-mono text-[10px] uppercase tracking-[0.12em] text-muted-foreground">
            <div className="w-1/2 border-r border-border px-3 py-2">{t("inspector.sourceColumn")}</div>
            <div className="w-1/2 px-3 py-2">{t("inspector.translationColumn", { language: targetLanguage.toUpperCase() })}</div>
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
                      aria-label={t("inspector.translationAria", { id: bubble.id })}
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
            {t("inspector.format")}
          </label>
          <select
            aria-label={t("inspector.exportFormat")}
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
            {applying ? t("inspector.applying") : t("inspector.apply", { count: totalEdits })}
          </Button>
        ) : null}
        <Button
          type="button"
          variant={totalEdits > 0 ? "outline" : "default"}
          onClick={() => void handleExport()}
          disabled={busy}
          className="w-full"
        >
          {exporting ? t("inspector.exporting") : t("inspector.export")}
        </Button>
        {totalEdits > 0 ? (
          <p
            className="rounded-md border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs leading-relaxed text-amber-700 dark:text-amber-400"
            role="status"
          >
            {t("inspector.exportBlocked", { count: totalEdits })}
          </p>
        ) : null}
      </footer>
        </>
      )}
    </aside>
  );
}
