"use client";

import { useSyncExternalStore } from "react";
import { GitBranch, Moon, Sun } from "lucide-react";

import {
  getThemeMode,
  getThemeModeServerSnapshot,
  setThemeMode,
  subscribeThemeMode,
} from "@/lib/theme";

const APP_VERSION = "v1.0";

export function TopAppBar() {
  const themeMode = useSyncExternalStore(
    subscribeThemeMode,
    getThemeMode,
    getThemeModeServerSnapshot,
  );

  const isDark = themeMode === "dark";
  const Icon = isDark ? Sun : Moon;
  const label = isDark
    ? "Chuyển sang Light mode"
    : "Chuyển sang Dark mode";

  return (
    <header className="flex h-12 items-center justify-between border-b border-border bg-card px-3">
      <div className="flex items-center gap-2">
        <GitBranch className="size-4 text-foreground" aria-hidden="true" />
        <h1 className="font-mono text-[11px] tracking-tighter text-foreground">
          MangaPipeline {APP_VERSION}
        </h1>
      </div>
      <button
        type="button"
        onClick={() => setThemeMode(isDark ? "light" : "dark")}
        aria-label={label}
        title={label}
        className="flex h-8 w-8 items-center justify-center rounded border border-border bg-background text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
      >
        <Icon className="size-4" aria-hidden="true" />
      </button>
    </header>
  );
}
