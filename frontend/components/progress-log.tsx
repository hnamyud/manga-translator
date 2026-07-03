"use client";

import { useEffect, useRef } from "react";
import { JobEvent } from "@/lib/api-client";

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
      className="h-72 overflow-auto rounded-md border bg-card p-3 font-mono text-xs text-foreground"
    >
      {events.length === 0 ? (
        <div className="text-muted-foreground">Log sẽ hiển thị ở đây...</div>
      ) : (
        events.map((event, index) => (
          <div key={`${event.type}-${index}`}>
            {event.page != null && event.total != null ? `[${event.page}/${event.total}] ` : ""}
            {event.message}
          </div>
        ))
      )}
    </div>
  );
}
