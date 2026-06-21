"use client";

import { cn } from "@/lib/utils";
import { Stage } from "@/lib/api-client";

const STAGES: ReadonlyArray<{ key: Exclude<Stage, "idle">; label: string }> = [
  { key: "ocr", label: "OCR Engine" },
  { key: "inpaint", label: "Inpaint Cloud" },
  { key: "translate", label: "LLM Translate" },
  { key: "render", label: "Render Core" },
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

export function PipelineStatusBar({ stage, message }: Props) {
  const activeIndex = stage === "idle" ? -1 : ORDER[stage];

  return (
    <div
      className="pointer-events-none flex h-20 shrink-0 flex-col justify-center gap-2 border-t border-border bg-card px-10"
      aria-label="Trạng thái pipeline"
    >
      <div className="flex items-center justify-between px-2">
        <span className="font-mono text-[10px] uppercase tracking-widest text-muted-foreground">
          Trạng thái quy trình
        </span>
        <span className="font-mono text-[10px] uppercase tracking-widest text-muted-foreground">
          {stage === "idle"
            ? "SẴN SÀNG"
            : `BƯỚC ${activeIndex + 1}/4: ${STAGES[activeIndex].label.toUpperCase()}`}
        </span>
      </div>
      <div className="flex items-center gap-2">
        <div className="flex h-1.5 flex-1 overflow-hidden rounded-full bg-muted">
          {STAGES.map((s, idx) => {
            const completed = activeIndex > idx;
            const active = activeIndex === idx;
            return (
              <div
                key={s.key}
                className={cn(
                  "h-full border-r border-background last:border-r-0",
                  completed && "bg-foreground",
                  active && "bg-foreground animate-pulse",
                  !completed && !active && "bg-muted",
                )}
                style={{ width: `${100 / STAGES.length}%` }}
              />
            );
          })}
        </div>
      </div>
      <div className="flex justify-between px-1 font-mono text-[9px] uppercase tracking-tighter text-muted-foreground">
        {STAGES.map((s) => (
          <span key={s.key} className={cn(activeIndex >= ORDER[s.key] && "text-foreground")}>
            {s.label}
          </span>
        ))}
      </div>
      {message && (
        <p className="truncate px-2 font-mono text-[10px] text-muted-foreground" title={message}>
          {message}
        </p>
      )}
    </div>
  );
}