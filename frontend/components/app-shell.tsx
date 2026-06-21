"use client";

import { useState, type ReactNode } from "react";
import { TopAppBar } from "@/components/top-app-bar";
import { NavRail } from "@/components/nav-rail";
import { View } from "@/components/views";

export function AppShell({ children }: { children: (view: View) => ReactNode }) {
  const [view, setView] = useState<View>("workspace");

  return (
    <div className="flex h-screen flex-col bg-background text-foreground">
      <TopAppBar />
      <div className="flex flex-1 overflow-hidden">
        <NavRail active={view} onChange={setView} />
        <main className="flex flex-1 overflow-hidden">{children(view)}</main>
      </div>
    </div>
  );
}