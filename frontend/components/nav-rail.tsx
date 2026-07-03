"use client";

import { cn } from "@/lib/utils";
import { FolderOpen, ScanText, Wand2, Languages, Settings as SettingsIcon } from "lucide-react";
import { NAV_ITEMS, View } from "@/components/views";

const ICONS: Record<string, typeof FolderOpen> = {
  FolderOpen,
  ScanText,
  Wand2,
  Languages,
  Settings: SettingsIcon,
};

const KBD: Record<View, string> = {
  workspace: "1",
  ocr: "2",
  inpaint: "3",
  translate: "4",
  settings: "5",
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
      aria-label={item.label}
      title={item.label}
      className={cn(
        "relative flex w-full items-center gap-2.5 px-3 py-2 transition-colors",
        isActive
          ? "bg-muted text-foreground before:absolute before:inset-y-1.5 before:left-0 before:w-0.5 before:bg-[var(--chart-3)] before:content-['']"
          : "text-muted-foreground hover:bg-muted/60 hover:text-foreground",
      )}
    >
      <Icon className="size-[18px]" strokeWidth={1.75} aria-hidden="true" />
      <span className="flex-1 truncate text-sm">{item.label}</span>
      <kbd className="rounded border border-border bg-background px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground">
        {KBD[item.view]}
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
      className="flex w-56 shrink-0 flex-col border-r border-border bg-card py-4"
      aria-label="Điều hướng chính"
    >
      <div className="flex flex-col gap-1">
        <h3 className="mb-2 px-3 font-mono text-[10px] uppercase tracking-widest text-muted-foreground">
          Quy trình
        </h3>
        {PIPELINE_ITEMS.map((item) => (
          <NavButton key={item.view} item={item} active={active} onChange={onChange} />
        ))}
      </div>
      <div className="mt-auto flex flex-col gap-1 border-t border-border pt-4">
        <h3 className="mb-2 px-3 font-mono text-[10px] uppercase tracking-widest text-muted-foreground">
          Hệ thống
        </h3>
        {SYSTEM_ITEMS.map((item) => (
          <NavButton key={item.view} item={item} active={active} onChange={onChange} />
        ))}
      </div>
    </nav>
  );
}
