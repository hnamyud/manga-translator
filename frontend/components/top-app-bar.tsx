"use client";

import { useSyncExternalStore } from "react";
import { ArrowLeft, Moon, Sun } from "lucide-react";

import {
  getThemeMode,
  getThemeModeServerSnapshot,
  setThemeMode,
  subscribeThemeMode,
} from "@/lib/theme";
import { useI18n } from "@/components/i18n-provider";

const APP_VERSION = "v1.0";

export function TopAppBar({
  focusMode = false,
  onToggleFocus,
  onOpenProjects,
  projectOpen = false,
  jobRunning = false,
}: {
  focusMode?: boolean;
  onToggleFocus?: () => void;
  onOpenProjects?: () => void;
  projectOpen?: boolean;
  jobRunning?: boolean;
}) {
  const { t } = useI18n();
  const themeMode = useSyncExternalStore(
    subscribeThemeMode,
    getThemeMode,
    getThemeModeServerSnapshot,
  );

  const isDark = themeMode === "dark";
  const Icon = isDark ? Sun : Moon;
  const label = isDark ? t("app.switchToLight") : t("app.switchToDark");
  const focusLabel = focusMode ? t("app.exitFocus") : t("app.focus");

  return (
    <header className="flex h-11 shrink-0 items-center justify-between border-b border-border bg-card px-3">
      <div className="flex items-center gap-2.5">
        <span
          className="flex size-6 items-center justify-center rounded bg-primary text-primary-foreground"
          aria-hidden="true"
        >
          <span className="font-mono text-[10px] font-semibold leading-none tracking-tighter">
            MP
          </span>
        </span>
        <div className="flex items-baseline gap-2">
          <h1 className="text-[13px] font-semibold tracking-tight text-foreground">
            MangaPipeline
          </h1>
          <span className="font-mono text-[10px] tabular-nums text-muted-foreground">
            {APP_VERSION}
          </span>
        </div>
      </div>
      <div className="flex items-center gap-1.5">
        {projectOpen && onOpenProjects ? <button type="button" onClick={onOpenProjects} disabled={jobRunning} className="flex h-8 items-center gap-1 rounded-md border border-border px-2.5 text-[11px] disabled:opacity-40"><ArrowLeft className="size-3.5" />{t("projects.back")}</button> : null}
        {onToggleFocus ? (
          <button
            type="button"
            onClick={onToggleFocus}
            aria-pressed={focusMode}
            aria-label={focusLabel}
            title={focusLabel}
            className="flex h-8 items-center rounded-md border border-border bg-background px-2.5 text-[11px] font-medium text-muted-foreground transition-all duration-200 hover:bg-muted hover:text-foreground active:scale-[0.97]"
          >
            {focusLabel}
          </button>
        ) : null}
        <button
          type="button"
          onClick={() => setThemeMode(isDark ? "light" : "dark")}
          aria-label={label}
          title={label}
          className="flex size-8 items-center justify-center rounded-md border border-border bg-background text-muted-foreground transition-all duration-200 hover:bg-muted hover:text-foreground active:scale-[0.97]"
        >
          <Icon className="size-3.5" strokeWidth={1.75} aria-hidden="true" />
        </button>
      </div>
    </header>
  );
}
