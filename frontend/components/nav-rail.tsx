"use client";

import { useSyncExternalStore } from "react";
import { cn } from "@/lib/utils";
import {
  ChevronsLeft,
  ChevronsRight,
  FolderOpen,
  ScanText,
  Wand2,
  Languages,
  Settings as SettingsIcon,
} from "lucide-react";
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

// Collapse state: session store + localStorage, pattern giống lib/theme.ts (subscribe followers).
const COLLAPSE_KEY = "manga-translator-nav-collapsed";
let collapsedState = false;
if (typeof window !== "undefined") {
  try {
    collapsedState = window.localStorage.getItem(COLLAPSE_KEY) === "1";
  } catch {
    collapsedState = false;
  }
}
const followers = new Set<() => void>();

function subscribeFollower(follower: () => void) {
  followers.add(follower);
  return () => {
    followers.delete(follower);
  };
}

function setNavCollapsed(next: boolean) {
  collapsedState = next;
  try {
    window.localStorage.setItem(COLLAPSE_KEY, next ? "1" : "0");
  } catch {
    // storage đầy/bị chặn — vẫn giữ state trong session
  }
  followers.forEach((follower) => follower());
}

function useNavCollapsed(): boolean {
  return useSyncExternalStore(
    subscribeFollower,
    () => collapsedState,
    () => false,
  );
}

type NavItem = (typeof NAV_ITEMS)[number];

function NavButton({
  item,
  active,
  collapsed,
  onChange,
}: {
  item: NavItem;
  active: View;
  collapsed: boolean;
  onChange: (view: View) => void;
}) {
  const Icon = ICONS[item.icon];
  const isActive = active === item.view;
  const shortcut = VIEW_SHORTCUTS[item.view];
  return (
    <button
      type="button"
      onClick={() => onChange(item.view)}
      title={collapsed ? item.label : undefined}
      aria-current={isActive ? "page" : undefined}
      className={cn(
        "group relative mx-2 flex w-[calc(100%-1rem)] items-center rounded-md text-left transition-all duration-[180ms] ease-out",
        collapsed ? "justify-center px-0 py-2" : "gap-2.5 px-2.5 py-2",
        isActive
          ? "bg-muted text-foreground shadow-[inset_0_0_0_1px_color-mix(in_srgb,var(--border)_70%,transparent)] before:absolute before:inset-y-1.5 before:left-0 before:w-0.5 before:rounded-full before:bg-chart-3 before:content-['']"
          : "text-muted-foreground hover:bg-muted/55 hover:text-foreground",
      )}
    >
      <span className="relative shrink-0">
        <Icon className="size-[17px]" strokeWidth={1.75} aria-hidden="true" />
        {/* Badge → chấm khi collapsed */}
        <span
          className={cn(
            "absolute -right-1 -top-1 size-1.5 rounded-full bg-chart-3 transition-opacity duration-[180ms]",
            collapsed ? "opacity-100" : "opacity-0",
          )}
          aria-hidden="true"
        />
      </span>
      <span
        className={cn(
          "min-w-0 flex-1 overflow-hidden whitespace-nowrap text-[13px] font-medium tracking-tight transition-opacity duration-[180ms]",
          collapsed ? "w-0 opacity-0" : "opacity-100",
        )}
      >
        {item.label}
      </span>
      <kbd
        className={cn(
          "overflow-hidden whitespace-nowrap rounded border border-border/80 bg-background/80 px-1.5 py-0.5 font-mono text-[10px] tabular-nums text-muted-foreground transition-opacity duration-[180ms]",
          collapsed ? "hidden" : "inline-block",
        )}
      >
        {shortcut}
      </kbd>
      {/* Tooltip khi collapsed (title native không delay được) */}
      {collapsed ? (
        <span
          role="tooltip"
          className="pointer-events-none absolute left-full top-1/2 z-50 ml-2 -translate-y-1/2 whitespace-nowrap rounded border border-border bg-popover px-2 py-1 text-[11px] font-medium text-popover-foreground opacity-0 shadow-md transition-opacity delay-300 duration-150 group-hover:opacity-100"
        >
          {item.label}
          <span className="ml-1.5 font-mono text-[10px] text-muted-foreground">{shortcut}</span>
        </span>
      ) : null}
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
  const collapsed = useNavCollapsed();
  const ToggleIcon = collapsed ? ChevronsRight : ChevronsLeft;
  return (
    <nav
      className={cn(
        "flex shrink-0 flex-col border-r border-border bg-card py-3 transition-[width] duration-[180ms] ease-out",
        collapsed ? "w-16" : "w-[248px]",
      )}
      aria-label="Điều hướng chính"
    >
      <div className={cn("flex px-2 pb-2", collapsed ? "justify-center" : "justify-end")}>
        <button
          type="button"
          onClick={() => setNavCollapsed(!collapsed)}
          aria-expanded={!collapsed}
          aria-label={collapsed ? "Mở rộng thanh điều hướng" : "Thu gọn thanh điều hướng"}
          className="flex size-7 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
        >
          <ToggleIcon className="size-4" strokeWidth={1.75} aria-hidden="true" />
        </button>
      </div>

      <div className="flex flex-col gap-0.5">
        <h3
          className={cn(
            "mb-1.5 overflow-hidden whitespace-nowrap px-4 font-mono text-[10px] uppercase tracking-[0.14em] text-muted-foreground transition-opacity duration-[180ms]",
            collapsed ? "h-0 opacity-0" : "opacity-100",
          )}
        >
          Quy trình
        </h3>
        {PIPELINE_ITEMS.map((item) => (
          <NavButton key={item.view} item={item} active={active} collapsed={collapsed} onChange={onChange} />
        ))}
      </div>
      <div className="mt-auto flex flex-col gap-0.5 border-t border-border pt-3">
        <h3
          className={cn(
            "mb-1.5 overflow-hidden whitespace-nowrap px-4 font-mono text-[10px] uppercase tracking-[0.14em] text-muted-foreground transition-opacity duration-[180ms]",
            collapsed ? "h-0 opacity-0" : "opacity-100",
          )}
        >
          Hệ thống
        </h3>
        {SYSTEM_ITEMS.map((item) => (
          <NavButton key={item.view} item={item} active={active} collapsed={collapsed} onChange={onChange} />
        ))}
      </div>
    </nav>
  );
}
