"use client";

import { useEffect, useRef, useState, useSyncExternalStore } from "react";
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
import { useI18n } from "@/components/i18n-provider";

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
  badgeCount = 0,
  buttonRef,
  onChange,
  disabled = false,
}: {
  item: NavItem;
  active: View;
  collapsed: boolean;
  badgeCount?: number;
  buttonRef?: (el: HTMLButtonElement | null) => void;
  onChange: (view: View) => void;
  disabled?: boolean;
}) {
  const { t } = useI18n();
  const Icon = ICONS[item.icon];
  const label = t(item.labelKey);
  const isActive = active === item.view;
  const shortcut = VIEW_SHORTCUTS[item.view];
  return (
    <button
      ref={buttonRef}
      type="button"
      onClick={() => onChange(item.view)}
      disabled={disabled}
      // Không dùng title — tránh native tooltip chồng lên tooltip custom khi collapsed.
      // a11y: aria-label luôn đủ; aria-current cho trạng thái active.
      aria-label={collapsed ? label : undefined}
      aria-current={isActive ? "page" : undefined}
      className={cn(
        "group relative flex items-center rounded-md text-left transition-all duration-[180ms] ease-out",
        collapsed ? "size-8 justify-center" : "w-full gap-2.5 pl-[11.5px] pr-2.5 py-2",
        isActive
          ? "bg-muted/60 text-foreground"
          : "text-muted-foreground hover:bg-muted/55 hover:text-foreground",
        disabled && "cursor-not-allowed opacity-40 hover:bg-transparent",
      )}
    >
      <span className="relative shrink-0">
        <Icon className="size-[17px]" strokeWidth={1.75} aria-hidden="true" />
        {/* Badge → chấm khi collapsed; chỉ render khi có count thật > 0 */}
        {badgeCount > 0 ? (
          <span
            className={cn(
              "absolute -right-1 -top-1 size-1.5 rounded-full bg-chart-3 transition-opacity duration-[180ms]",
              collapsed ? "opacity-100" : "opacity-0",
            )}
            aria-hidden="true"
          />
        ) : null}
        {/* Tooltip: neo vào icon (không phải button) để thẳng hàng với icon khi collapsed.
            title native không delay được nên dùng span custom. */}
        {collapsed ? (
          <span
            role="tooltip"
            className="pointer-events-none absolute left-full top-1/2 z-50 ml-2.5 -translate-y-1/2 whitespace-nowrap rounded border border-border bg-popover px-2 py-1 text-[11px] font-medium text-popover-foreground opacity-0 shadow-md transition-opacity delay-300 duration-150 group-hover:opacity-100"
          >
            {label}
            <span className="ml-1.5 font-mono text-[10px] text-muted-foreground">{shortcut}</span>
          </span>
        ) : null}
      </span>
      <span
        className={cn(
          "min-w-0 flex-1 overflow-hidden whitespace-nowrap text-[13px] font-medium tracking-tight transition-opacity duration-[180ms]",
          // collapsed: hidden hoàn toàn — không dùng w-0 vì flex-1 vẫn giãn và đẩy icon lệch trái
          collapsed ? "hidden" : "opacity-100",
        )}
      >
        {label}
      </span>
      {badgeCount > 0 && !collapsed ? (
        <span className="rounded border border-border/80 bg-background/80 px-1.5 py-0.5 font-mono text-[10px] tabular-nums text-muted-foreground">
          {badgeCount}
        </span>
      ) : null}
    </button>
  );
}

export function NavRail({
  active,
  onChange,
  hasProject,
  jobRunning,
}: {
  active: View;
  onChange: (view: View) => void;
  hasProject: boolean;
  jobRunning: boolean;
}) {
  const { t } = useI18n();
  const collapsed = useNavCollapsed();
  const ToggleIcon = collapsed ? ChevronsRight : ChevronsLeft;
  const railRef = useRef<HTMLElement>(null);
  const buttonRefs = useRef<Map<View, HTMLButtonElement>>(new Map());
  // Vị trí bar active: đo trực tiếp nút tương ứng để bar sát mép rail,
  // không phụ thuộc padding/layout từng item.
  const [bar, setBar] = useState<{ top: number; height: number } | null>(null);

  useEffect(() => {
    const rail = railRef.current;
    if (!rail) return;
    function measure() {
      const button = buttonRefs.current.get(active);
      if (!rail || !button) {
        setBar(null);
        return;
      }
      const railRect = rail.getBoundingClientRect();
      const btnRect = button.getBoundingClientRect();
      setBar({
        top: btnRect.top - railRect.top + 4,
        height: btnRect.height - 8,
      });
    }
    measure();
    // Rail width animate khi toggle collapse → đo lại liên tục cho bar bám đúng.
    const ro = new ResizeObserver(measure);
    ro.observe(rail);
    return () => ro.disconnect();
  }, [active, collapsed]);

  function registerButton(view: View) {
    return (el: HTMLButtonElement | null) => {
      if (el) buttonRefs.current.set(view, el);
      else buttonRefs.current.delete(view);
    };
  }

  return (
    <nav
      ref={railRef}
      className={cn(
        "relative flex shrink-0 flex-col border-r border-border bg-card py-3 transition-[width] duration-[180ms] ease-out",
        collapsed ? "w-16" : "w-[248px]",
      )}
      aria-label={t("app.navigation")}
    >
      {/* Bar active: 1 dải duy nhất sát mép ngoài rail, nhô theo hàng đang chọn */}
      {bar ? (
        <span
          aria-hidden="true"
          className="pointer-events-none absolute left-0 w-0.5 rounded-r-full bg-chart-3 transition-all duration-[180ms] ease-out"
          style={{ top: bar.top, height: bar.height }}
        />
      ) : null}
      {/* Một trục dọc duy nhất: toggle + items; gap chung, không margin riêng */}
      <div className={cn("flex flex-col gap-1 px-3", collapsed ? "items-center" : "items-stretch")}>
        <button
          type="button"
          onClick={() => setNavCollapsed(!collapsed)}
          aria-expanded={!collapsed}
          aria-label={collapsed ? t("app.expandNavigation") : t("app.collapseNavigation")}
          className={cn(
            "flex size-8 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground",
            !collapsed && "self-end",
          )}
        >
          <ToggleIcon className="size-[17px]" strokeWidth={1.75} aria-hidden="true" />
        </button>
        {PIPELINE_ITEMS.map((item) => (
          <NavButton
            key={item.view}
            item={item}
            active={active}
            collapsed={collapsed}
            buttonRef={registerButton(item.view)}
            onChange={onChange}
            disabled={!hasProject}
          />
        ))}
      </div>
      <div className={cn("mt-auto flex flex-col gap-1 border-t border-border px-3 pt-3", collapsed ? "items-center" : "items-stretch")}>
        {SYSTEM_ITEMS.map((item) => (
          <NavButton
            key={item.view}
            item={item}
            active={active}
            collapsed={collapsed}
            badgeCount={0}
            buttonRef={registerButton(item.view)}
            onChange={onChange}
            disabled={item.view === "projects" && jobRunning}
          />
        ))}
      </div>
    </nav>
  );
}
