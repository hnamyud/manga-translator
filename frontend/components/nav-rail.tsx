"use client";

import { cn } from "@/lib/utils";
import {
  FolderOpen,
  ScanText,
  Paintbrush,
  Languages,
  Settings,
} from "lucide-react";
import { NAV_ITEMS, View } from "@/components/views";

const ICONS: Record<string, typeof FolderOpen> = {
  FolderOpen,
  ScanText,
  Paintbrush,
  Languages,
  Settings,
};

export function NavRail({
  active,
  onChange,
}: {
  active: View;
  onChange: (view: View) => void;
}) {
  const main = NAV_ITEMS.filter((item) => item.view !== "settings");
  const settings = NAV_ITEMS.find((item) => item.view === "settings")!;

  return (
    <aside
      className="flex w-14 shrink-0 flex-col items-center gap-4 border-r border-border bg-card py-4"
      aria-label="Điều hướng chính"
    >
      <div className="flex flex-1 flex-col items-center gap-4">
        {main.map((item) => {
          const Icon = ICONS[item.icon];
          const isActive = active === item.view;
          return (
            <button
              key={item.view}
              type="button"
              onClick={() => onChange(item.view)}
              aria-label={item.label}
              title={item.label}
              className={cn(
                "flex size-10 items-center justify-center rounded-lg transition-colors",
                isActive
                  ? "bg-muted text-foreground"
                  : "text-muted-foreground hover:bg-muted hover:text-foreground",
              )}
            >
              <Icon className="size-5" aria-hidden="true" />
            </button>
          );
        })}
      </div>
      <button
        type="button"
        onClick={() => onChange(settings.view)}
        aria-label={settings.label}
        title={settings.label}
        className={cn(
          "flex size-10 items-center justify-center rounded-lg transition-colors",
          active === "settings"
            ? "bg-muted text-foreground"
            : "text-muted-foreground hover:bg-muted hover:text-foreground",
        )}
      >
        <Settings className="size-5" aria-hidden="true" />
      </button>
    </aside>
  );
}