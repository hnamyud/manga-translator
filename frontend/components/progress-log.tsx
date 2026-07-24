"use client";

import { useEffect, useRef } from "react";
import { JobEvent } from "@/lib/api-client";

function diagnosticSummary(event: JobEvent): string | null {
  const diagnostics = event.diagnostics;
  if (!diagnostics) return null;
  const { counts } = diagnostics;
  const parts = [
    `${counts.translated} dịch`,
    `${counts.eligible} đủ điều kiện`,
    `${counts.rendered} render`,
    `${counts.preserved} giữ gốc`,
  ];
  if (counts.review > 0) parts.push(`${counts.review} review`);
  if (counts.translation_invalid > 0) {
    parts.push(`${counts.translation_invalid} dịch lỗi`);
  }
  return parts.join(" · ");
}

export function ProgressLog({ events }: { events: JobEvent[] }) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
  }, [events]);

  return (
    <div
      ref={ref}
      className="min-h-0 flex-1 overflow-auto bg-[color-mix(in_srgb,var(--muted)_35%,var(--card))] p-3 font-mono text-[11px] leading-relaxed text-foreground"
    >
      {events.length === 0 ? (
        <div className="flex h-full min-h-40 items-center justify-center text-muted-foreground">
          Log pipeline hiện ở đây
        </div>
      ) : (
        <div className="space-y-1">
          {events.map((event, index) => {
            const summary = diagnosticSummary(event);
            const needsAttention = event.diagnostics?.quality !== "ok";
            return (
              <div
                key={`${event.type}-${index}`}
                className="rounded px-1.5 py-0.5 hover:bg-background/50"
              >
                {event.page != null && event.total != null ? (
                  <span className="tabular-nums text-muted-foreground">
                    [{event.page}/{event.total}]{" "}
                  </span>
                ) : null}
                <span>{event.message}</span>
                {summary ? (
                  <span
                    className={
                      needsAttention
                        ? "text-amber-700 dark:text-amber-400"
                        : "text-muted-foreground"
                    }
                  >
                    {` · ${summary}`}
                  </span>
                ) : null}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
