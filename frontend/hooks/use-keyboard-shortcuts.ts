"use client";

import { useEffect } from "react";
import { getThemeMode, setThemeMode, type ThemeMode } from "@/lib/theme";
import type { View } from "@/components/views";

const VIEW_KEYS: Record<string, View> = {
  "0": "projects",
  "1": "workspace",
  "2": "ocr",
  "3": "inpaint",
  "4": "translate",
  "5": "settings",
};

export const VIEW_SHORTCUTS: Record<View, string> = Object.fromEntries(
  Object.entries(VIEW_KEYS).map(([digit, view]) => [view, digit]),
) as Record<View, string>;

export function useKeyboardShortcuts(onChangeView: (view: View) => void) {
  useEffect(() => {
    function handler(event: KeyboardEvent) {
      if (event.defaultPrevented) return;
      const target = event.target as HTMLElement | null;
      if (target && /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName)) return;
      if (event.metaKey || event.ctrlKey || event.altKey) return;

      if (event.key === "t" || event.key === "T") {
        const current = getThemeMode();
        const next: ThemeMode = current === "dark" ? "light" : "dark";
        setThemeMode(next);
        return;
      }

      const view = VIEW_KEYS[event.key];
      if (view) {
        event.preventDefault();
        onChangeView(view);
      }
    }

    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [onChangeView]);
}
