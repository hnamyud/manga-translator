"use client";

import { useEffect, useState, type ReactNode } from "react";
import { TopAppBar } from "@/components/top-app-bar";
import { NavRail } from "@/components/nav-rail";
import { View } from "@/components/views";
import { useKeyboardShortcuts } from "@/hooks/use-keyboard-shortcuts";

export function AppShell({
  children,
}: {
  children: (view: View, ui: { focusMode: boolean }) => ReactNode;
}) {
  const [view, setView] = useState<View>("workspace");
  const [focusMode, setFocusMode] = useState(false);
  useKeyboardShortcuts(setView);

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      const t = event.target as HTMLElement | null;
      if (t && ["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName)) return;
      if (t?.isContentEditable) return;
      if (event.key === "f" || event.key === "F") {
        if (event.ctrlKey || event.metaKey || event.altKey) return;
        setFocusMode((v) => !v);
      }
      if (event.key === "Escape" && focusMode) {
        setFocusMode(false);
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [focusMode]);

  return (
    <div className="flex h-dvh min-h-dvh flex-col bg-background text-foreground">
      <TopAppBar
        focusMode={focusMode}
        onToggleFocus={() => setFocusMode((v) => !v)}
      />
      <div className="flex min-h-0 flex-1 overflow-hidden">
        {!focusMode ? <NavRail active={view} onChange={setView} /> : null}
        <main className="flex min-h-0 flex-1 overflow-hidden">
          {children(view, { focusMode })}
        </main>
      </div>
    </div>
  );
}
