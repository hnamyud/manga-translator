"use client";

import { GitBranch, Moon, Sun } from "lucide-react";
import { useTheme } from "next-themes";

export function TopAppBar() {
  const { resolvedTheme, setTheme } = useTheme();

  const isResolved = resolvedTheme === "light" || resolvedTheme === "dark";
  const isDark = resolvedTheme === "dark";
  const Icon = isDark ? Sun : Moon;
  const label = !isResolved
    ? "Đổi giao diện"
    : isDark
      ? "Chuyển sang Light mode"
      : "Chuyển sang Dark mode";

  return (
    <header className="flex h-12 items-center justify-between border-b border-border bg-card px-3">
      <div className="flex items-center gap-2">
        <GitBranch className="size-4 text-foreground" aria-hidden="true" />
        <h1 className="font-mono text-[11px] tracking-tighter text-foreground">
          MangaPipeline v1.0
        </h1>
      </div>
      <button
        type="button"
        onClick={() => isResolved && setTheme(isDark ? "light" : "dark")}
        aria-label={label}
        title={label}
        className="flex h-8 w-8 items-center justify-center rounded border border-border bg-background text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
        disabled={!isResolved}
      >
        {isResolved ? <Icon className="size-4" aria-hidden="true" /> : <span className="size-4" aria-hidden="true" />}
      </button>
    </header>
  );
}
