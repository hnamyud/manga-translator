import { JobEvent } from "@/lib/api-client";

export function ProgressLog({ events }: { events: JobEvent[] }) {
  return (
    <div className="h-72 overflow-auto rounded-md border bg-card p-3 font-mono text-xs text-foreground">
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
