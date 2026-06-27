"use client";

import { useMemo, useState } from "react";
import { Toaster } from "@/components/ui/sonner";
import { AppShell } from "@/components/app-shell";
import { WorkspaceSidebar } from "@/components/workspace-sidebar";
import { CompareCanvas } from "@/components/compare-canvas";
import { InspectorPanel } from "@/components/inspector-panel";
import { PipelineStatusBar } from "@/components/pipeline-status-bar";
import { SettingsView } from "@/components/settings-view";
import { View } from "@/components/views";
import { useTranslationJob } from "@/hooks/use-translation-job";
import { Provider, Style } from "@/lib/api-client";

export default function Home() {
  const job = useTranslationJob();
  const [folderPath, setFolderPath] = useState("");
  const [provider, setProvider] = useState<Provider>("anthropic");
  const [style, setStyle] = useState<Style>("scanlation");

  const selectedPage = useMemo(() => {
    if (job.selectedPageIndex == null) return null;
    return job.pages[job.selectedPageIndex] ?? null;
  }, [job.pages, job.selectedPageIndex]);

  const latestMessage = job.events.length > 0 ? job.events[job.events.length - 1].message : undefined;

  function renderView(view: View) {
    if (view === "settings") return <SettingsView />;
    if (view === "workspace") {
      if (job.backendReady === false) {
        return <BackendWaitingView />;
      }
      return <Workspace />;
    }
    return <PlaceholderView view={view} />;
  }

  function Workspace() {
    return (
      <div className="flex flex-1 overflow-hidden">
        <WorkspaceSidebar
          folderPath={folderPath}
          onFolderPathChange={setFolderPath}
          provider={provider}
          style={style}
          onProviderChange={setProvider}
          onStyleChange={setStyle}
          pages={job.pages}
          selectedPageIndex={job.selectedPageIndex}
          onSelectPage={job.selectPage}
          running={job.running}
          error={job.error}
          onStart={() =>
            job.start({ folder_path: folderPath.trim(), provider, style })
          }
          onCancel={job.cancel}
        />
        <div className="flex flex-1 flex-col overflow-hidden">
          <CompareCanvas page={selectedPage} />
          <PipelineStatusBar stage={job.stage} message={latestMessage} />
        </div>
        <InspectorPanel page={selectedPage} events={job.events} folderPath={folderPath} />
      </div>
    );
  }

  return (
    <>
      <AppShell>{renderView}</AppShell>
      <Toaster />
    </>
  );
}

function BackendWaitingView() {
  return (
    <div className="flex h-full flex-1 items-center justify-center bg-background text-foreground">
      <div className="rounded-lg border border-border bg-card/60 px-6 py-4 text-center shadow-sm">
        <p className="text-sm text-muted-foreground">Đang chờ backend khởi động…</p>
      </div>
    </div>
  );
}

function PlaceholderView({ view }: { view: View }) {
  const labels: Record<Exclude<View, "workspace" | "settings">, string> = {
    ocr: "Quy trình OCR",
    inpaint: "Trình chỉnh sửa Inpaint",
    translate: "Dịch thuật",
  };
  return (
    <div className="flex h-full flex-1 items-center justify-center bg-background text-foreground">
      <div className="rounded-lg border border-dashed border-border bg-card/40 px-12 py-16 text-center">
        <p className="font-mono text-xs uppercase tracking-widest text-muted-foreground">
          {labels[view as keyof typeof labels]}
        </p>
        <p className="mt-2 text-xs text-muted-foreground">Sắp ra mắt.</p>
      </div>
    </div>
  );
}
