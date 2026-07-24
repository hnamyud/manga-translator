"use client";

import { cn } from "@/lib/utils";
import { FolderOpen, ScanText, Wand2, Languages, Settings as SettingsIcon } from "lucide-react";
import { NAV_ITEMS, View } from "@/components/views";
import { VIEW_SHORTCUTS } from "@/hooks/use-keyboard-shortcuts";

const ICONS: Record<string, typeof FolderOpen> = {
  FolderOpen,
  ScanText,
  Wand2,
  Languages,
  Settings: SettingsIcon,
};

const PIPELINE_ITEMS = NAV_ITEMS.filter((item) => item.group === "pipeline");
const SYSTEM_ITEMS = NAV_ITEMS.filter((item) => item.group === "system");

type NavItem = (typeof NAV_ITEMS)[number];

function NavButton({
  item,
  active,
  onChange,
}: {
  item: NavItem;
  active: View;
  onChange: (view: View) => void;
}) {
  const Icon = ICONS[item.icon];
  const isActive = active === item.view;
  return (
    <button
      type="button"
      onClick={() => onChange(item.view)}
      title={item.label}
      aria-current={isActive ? "page" : undefined}
      className={cn(
        "relative mx-2 flex w-[calc(100%-1rem)] items-center gap-2.5 rounded-md px-2.5 py-2 text-left transition-all duration-150",
        isActive
          ? "bg-muted text-foreground shadow-[inset_0_0_0_1px_color-mix(in_srgb,var(--border)_70%,transparent)] before:absolute before:inset-y-1.5 before:left-0 before:w-0.5 before:rounded-full before:bg-chart-3 before:content-['']"
          : "text-muted-foreground hover:bg-muted/55 hover:text-foreground",
      )}
    >
      <Icon className="size-[17px] shrink-0" strokeWidth={1.75} aria-hidden="true" />
      <span className="flex-1 truncate text-[13px] font-medium tracking-tight">
        {item.label}
      </span>
      <kbd className="rounded border border-border/80 bg-background/80 px-1.5 py-0.5 font-mono text-[10px] tabular-nums text-muted-foreground">
        {VIEW_SHORTCUTS[item.view]}
      </kbd>
    </button>
  );
}

export function NavRail({
  active,
  onChange,
}: {
  active: View;
  onChange: (view: View) => void;
}) {
  return (
    <nav
      className="flex w-52 shrink-0 flex-col border-r border-border bg-card py-3"
      aria-label="Điều hướng chính"
    >
      <div className="flex flex-col gap-0.5">
        <h3 className="mb-1.5 px-4 font-mono text-[10px] uppercase tracking-[0.14em] text-muted-foreground">
          Quy trình
        </h3>
        {PIPELINE_ITEMS.map((item) => (
          <NavButton key={item.view} item={item} active={active} onChange={onChange} />
        ))}
      </div>
      <div className="mt-auto flex flex-col gap-0.5 border-t border-border pt-3">
        <h3 className="mb-1.5 px-4 font-mono text-[10px] uppercase tracking-[0.14em] text-muted-foreground">
          Hệ thống
        </h3>
        {SYSTEM_ITEMS.map((item) => (
          <NavButton key={item.view} item={item} active={active} onChange={onChange} />
        ))}
      </div>
    </nav>
  );
}
