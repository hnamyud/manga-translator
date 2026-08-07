"use client";

import { useEffect, useState, type ReactNode } from "react";
import { TopAppBar } from "@/components/top-app-bar";
import { NavRail } from "@/components/nav-rail";
import { View } from "@/components/views";
import { CommandPalette } from "@/components/command-palette";
import { useKeyboardShortcuts } from "@/hooks/use-keyboard-shortcuts";
import { useI18n } from "@/components/i18n-provider";

export function AppShell({
  children,
}: {
  children: (view: View, ui: { focusMode: boolean }) => ReactNode;
}) {
  const { t } = useI18n();
  const [view, setView] = useState<View>("workspace");
  const [focusMode, setFocusMode] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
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

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setPaletteOpen((v) => !v);
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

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
      <CommandPalette
        key={paletteOpen ? "open" : "closed"}
        open={paletteOpen}
        onOpenChange={setPaletteOpen}
        items={[
          { id: "workspace", label: t("command.openWorkspace"), hint: "1", run: () => setView("workspace") },
          { id: "ocr", label: t("command.openOcr"), hint: "2", run: () => setView("ocr") },
          { id: "inpaint", label: t("command.openInpaint"), hint: "3", run: () => setView("inpaint") },
          { id: "translate", label: t("command.openTranslate"), hint: "4", run: () => setView("translate") },
          { id: "settings", label: t("command.openSettings"), hint: "5", run: () => setView("settings") },
          { id: "focus", label: t("command.toggleFocus"), hint: "F", run: () => setFocusMode((v) => !v) },
        ]}
      />
    </div>
  );
}
