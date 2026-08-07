"use client";

import { useEffect, useRef } from "react";
import { JobEvent } from "@/lib/api-client";
import { useI18n } from "@/components/i18n-provider";
import type { TranslationKey } from "@/lib/i18n";

function diagnosticSummary(event: JobEvent, t: ReturnType<typeof useI18n>["t"]): string | null {
  const diagnostics = event.diagnostics;
  if (!diagnostics) return null;
  const { counts } = diagnostics;
  const parts = [t("progress.diagnostics", counts)];
  if (counts.review > 0) parts.push(t("progress.diagnosticsReview", { count: counts.review }));
  if (counts.translation_invalid > 0) {
    parts.push(t("progress.diagnosticsInvalid", { count: counts.translation_invalid }));
  }
  return parts.join(" · ");
}

function messageFor(event: JobEvent, t: ReturnType<typeof useI18n>["t"]): string {
  const eventType = event.message_descriptor?.key.split(".").at(-1);
  const key = eventType ? `job.event.${eventType}` as TranslationKey : null;
  if (key && [
    "job.event.page_started", "job.event.ocr_started", "job.event.ocr_done", "job.event.inpaint_started",
    "job.event.inpaint_done", "job.event.context_started", "job.event.context_done", "job.event.translate_started",
    "job.event.translate_done", "job.event.render_started", "job.event.page_done", "job.event.completed",
    "job.event.cancelled", "job.event.failed",
  ].includes(key)) {
    return t(key, event.message_descriptor?.params);
  }
  return event.message;
}

export function ProgressLog({ events }: { events: JobEvent[] }) {
  const { t } = useI18n();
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
          {t("progress.empty")}
        </div>
      ) : (
        <div className="space-y-1">
          {events.map((event, index) => {
            const summary = diagnosticSummary(event, t);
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
                <span>{messageFor(event, t)}</span>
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
