"use client";

import * as React from "react";
import { cn } from "@/lib/utils";

/**
 * Khung layout chung cho 3 workbench: canvas preview + divider kéo giãn + panel.
 * - Trang dọc (portrait): 2 cột canvas | panel (khi container đủ rộng, xem globals.css).
 * - Trang ngang (landscape): canvas full-width trên, panel dải dưới.
 * `split` = tỉ lệ 0..1 phần diện tích cho canvas.
 */
export function WorkbenchSplit({
  preview,
  inspector,
  landscape,
  split,
  onSplitChange,
}: {
  preview: React.ReactNode;
  inspector: React.ReactNode;
  landscape: boolean;
  split: number;
  onSplitChange: (value: number) => void;
}) {
  return (
    <div
      className={cn(
        "workbench-container min-h-0 flex-1 overflow-hidden",
        landscape && "workbench-landscape",
      )}
    >
      <div
        className="workbench-split min-h-full"
        style={{ "--split": split } as React.CSSProperties}
      >
        <div className="workbench-preview flex min-h-0 flex-col overflow-hidden border-b border-border">
          {preview}
        </div>
        <Divider landscape={landscape} split={split} onSplitChange={onSplitChange} />
        <aside className="workbench-inspector flex min-h-0 flex-col overflow-hidden bg-card/20">
          {inspector}
        </aside>
      </div>
    </div>
  );
}

function Divider({
  landscape,
  split,
  onSplitChange,
}: {
  landscape: boolean;
  split: number;
  onSplitChange: (value: number) => void;
}) {
  const ref = React.useRef<HTMLDivElement>(null);
  const dragRef = React.useRef<{ start: number; base: number } | null>(null);

  return (
    <div
      ref={ref}
      role="separator"
      aria-orientation={landscape ? "horizontal" : "vertical"}
      className={cn(
        "shrink-0 bg-border/40 transition-colors hover:bg-foreground/30 active:bg-foreground/50",
        landscape ? "cursor-row-resize" : "cursor-col-resize",
      )}
      onPointerDown={(e) => {
        if (e.button !== 0) return;
        dragRef.current = { start: landscape ? e.clientY : e.clientX, base: split };
        e.currentTarget.setPointerCapture(e.pointerId);
      }}
      onPointerMove={(e) => {
        const d = dragRef.current;
        const parent = ref.current?.parentElement;
        if (!d || !parent) return;
        const rect = parent.getBoundingClientRect();
        const px = (landscape ? e.clientY : e.clientX) - d.start;
        const size = landscape ? rect.height : rect.width;
        if (size <= 0) return;
        const next = d.base + px / size;
        onSplitChange(Math.min(0.8, Math.max(0.3, next)));
      }}
      onPointerUp={(e) => {
        dragRef.current = null;
        e.currentTarget.releasePointerCapture(e.pointerId);
      }}
      onPointerCancel={() => {
        dragRef.current = null;
      }}
    />
  );
}
