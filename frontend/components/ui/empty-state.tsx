export function WorkbenchMessage({
  message,
  tone = "muted",
}: {
  message: string;
  tone?: "muted" | "error";
}) {
  return (
    <div className="flex flex-1 items-center justify-center bg-[radial-gradient(ellipse_at_center,color-mix(in_srgb,var(--muted)_45%,transparent)_0%,transparent_70%)] p-8">
      <div className="max-w-sm rounded-lg border border-dashed border-border bg-card/70 px-8 py-10 text-center shadow-[var(--shadow-panel)] backdrop-blur-sm">
        <p
          className={
            tone === "error"
              ? "text-sm text-destructive"
              : "text-sm leading-relaxed text-muted-foreground"
          }
        >
          {message}
        </p>
      </div>
    </div>
  );
}
