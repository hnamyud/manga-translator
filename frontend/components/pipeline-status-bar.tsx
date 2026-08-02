"use client";

import { CheckCircle2, Circle, Loader2, type LucideIcon } from "lucide-react";
import { cn } from "@/lib/utils";
import { Stage } from "@/lib/api-client";
import { useI18n } from "@/components/i18n-provider";
import type { TranslationKey } from "@/lib/i18n";

const STAGES: ReadonlyArray<{ key: Exclude<Stage, "idle">; labelKey: TranslationKey }> = [
  { key: "ocr", labelKey: "pipeline.ocr" },
  { key: "inpaint", labelKey: "pipeline.inpaint" },
  { key: "translate", labelKey: "pipeline.translate" },
  { key: "render", labelKey: "pipeline.render" },
];

const ORDER: Record<Exclude<Stage, "idle">, number> = {
  ocr: 0,
  inpaint: 1,
  translate: 2,
  render: 3,
};

type Props = {
  stage: Stage;
  message?: string;
};

type SegState = "done" | "active" | "idle";

const SEG_BAR_CLASSES: Record<SegState, string> = {
  done: "bg-chart-3",
  active: "animate-pulse bg-chart-3",
  idle: "bg-muted",
};

const SEG_TEXT_CLASSES: Record<SegState, string> = {
  done: "text-foreground",
  active: "font-medium text-foreground",
  idle: "text-muted-foreground",
};

const SEG_ICONS: Record<SegState, LucideIcon> = {
  done: CheckCircle2,
  active: Loader2,
  idle: Circle,
};

const SEG_ICON_CLASSES: Record<SegState, string> = {
  done: "text-chart-3",
  active: "animate-spin text-chart-3",
  idle: "text-muted-foreground/60",
};

export function PipelineStatusBar({ stage, message }: Props) {
  const { t } = useI18n();
  const activeIndex = stage === "idle" ? -1 : ORDER[stage];

  function stateFor(index: number): SegState {
    if (activeIndex > index) return "done";
    if (activeIndex === index) return "active";
    return "idle";
  }

  return (
    <div
      className="pointer-events-none flex shrink-0 flex-col justify-center gap-2 border-t border-border bg-card px-8 py-2.5"
      aria-label={t("pipeline.status")}
    >
      <div className="flex items-center justify-between px-0.5">
        <span className="font-mono text-[10px] uppercase tracking-[0.14em] text-muted-foreground">
          {t("pipeline.status")}
        </span>
        <span className="font-mono text-[10px] uppercase tracking-[0.12em] text-muted-foreground">
          {stage === "idle"
            ? t("pipeline.ready")
            : t("pipeline.step", { step: activeIndex + 1, label: t(STAGES[activeIndex].labelKey) })}
        </span>
      </div>
      {/* Mỗi segment + label + icon trong 1 cột grid — label luôn căn đúng cột với bar phía trên. */}
      <div className="grid grid-cols-4 gap-x-3">
        {STAGES.map((s, idx) => {
          const state = stateFor(idx);
          const SegIcon = SEG_ICONS[state];
          return (
            <div key={s.key} className="flex min-w-0 flex-col gap-1">
              <div className={cn("h-1 rounded-full transition-colors duration-300", SEG_BAR_CLASSES[state])} />
              <div className={cn(
                "flex min-w-0 items-center gap-1 font-mono text-[9px] uppercase tracking-[0.08em] transition-colors duration-300",
                SEG_TEXT_CLASSES[state],
              )}>
                <SegIcon className={cn("size-3 shrink-0", SEG_ICON_CLASSES[state])} strokeWidth={2} aria-hidden="true" />
                <span className="truncate">{t(s.labelKey)}</span>
              </div>
            </div>
          );
        })}
      </div>
      {message && (
        <p className="truncate px-0.5 font-mono text-[10px] text-muted-foreground" title={message}>
          {message}
        </p>
      )}
    </div>
  );
}
