"use client";

import { GitBranch } from "lucide-react";

export function TopAppBar() {
  return (
    <header className="flex h-12 items-center justify-between border-b border-border bg-card px-3">
      <div className="flex items-center gap-2">
        <GitBranch className="size-4 text-foreground" aria-hidden="true" />
        <h1 className="font-mono text-[11px] tracking-tighter text-foreground">
          MangaPipeline v1.0
        </h1>
      </div>
      <div className="flex items-center gap-2">
        {/* Reserved for theme/panel toggles. Visual-only for now. */}
      </div>
    </header>
  );
}