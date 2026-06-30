"use client";

import { useEffect, useMemo, useState } from "react";
import { toast } from "sonner";
import { Toaster } from "@/components/ui/sonner";
import { Button } from "@/components/ui/button";
import { AppShell } from "@/components/app-shell";
import { WorkspaceSidebar } from "@/components/workspace-sidebar";
import { CompareCanvas } from "@/components/compare-canvas";
import { InspectorPanel } from "@/components/inspector-panel";
import { PipelineStatusBar } from "@/components/pipeline-status-bar";
import { SettingsView } from "@/components/settings-view";
import { OcrWorkbench } from "@/components/ocr-workbench";
import { InpaintWorkbench } from "@/components/inpaint-workbench";
import { TranslateWorkbench } from "@/components/translate-workbench";
import { View } from "@/components/views";
import { useTranslationJob } from "@/hooks/use-translation-job";
import { getSettings, Provider, Settings, Style } from "@/lib/api-client";

type WorkspaceViewProps = {
  folderPath: string;
  onFolderPathChange: (value: string) => void;
  provider: Provider;
  style: Style;
  modelName: string;
  onProviderChange: (value: Provider) => void;
  onStyleChange: (value: Style) => void;
  pages: ReturnType<typeof useTranslationJob>["pages"];
  selectedPageIndex: ReturnType<typeof useTranslationJob>["selectedPageIndex"];
  onSelectPage: ReturnType<typeof useTranslationJob>["selectPage"];
  running: ReturnType<typeof useTranslationJob>["running"];
  error: ReturnType<typeof useTranslationJob>["error"];
  onStart: () => void;
  onCancel: ReturnType<typeof useTranslationJob>["cancel"];
  selectedPage: ReturnType<typeof useTranslationJob>["pages"][number] | null;
  stage: ReturnType<typeof useTranslationJob>["stage"];
  latestMessage: string | undefined;
  events: ReturnType<typeof useTranslationJob>["events"];
  backendReady: ReturnType<typeof useTranslationJob>["backendReady"];
  onRetryBackendHealthCheck: ReturnType<typeof useTranslationJob>["retryBackendHealthCheck"];
  editsByPage: ReturnType<typeof useTranslationJob>["editsByPage"];
  onEditBubble: ReturnType<typeof useTranslationJob>["setBubbleEdit"];
};

function renderView(view: View, workspaceProps: WorkspaceViewProps) {
  if (view === "settings") return <SettingsView />;
  if (view === "workspace") {
    return workspaceProps.backendReady === false ? (
      <BackendWaitingView onRetry={workspaceProps.onRetryBackendHealthCheck} />
    ) : (
      <WorkspaceView {...workspaceProps} />
    );
  }
  if (view === "ocr") {
    return (
      <OcrWorkbench
        folderPath={workspaceProps.folderPath}
        selectedPage={workspaceProps.selectedPage}
      />
    );
  }
  if (view === "inpaint") {
    return (
      <InpaintWorkbench
        folderPath={workspaceProps.folderPath}
        selectedPage={workspaceProps.selectedPage}
      />
    );
  }
  if (view === "translate") {
    return (
      <TranslateWorkbench
        folderPath={workspaceProps.folderPath}
        selectedPage={workspaceProps.selectedPage}
        editsByPage={workspaceProps.editsByPage}
        onEditBubble={workspaceProps.onEditBubble}
        provider={workspaceProps.provider}
        style={workspaceProps.style}
        modelName={workspaceProps.modelName}
      />
    );
  }
  return <PlaceholderView view={view} />;
}

function WorkspaceView({
  folderPath,
  onFolderPathChange,
  provider,
  style,
  modelName,
  onProviderChange,
  onStyleChange,
  pages,
  selectedPageIndex,
  onSelectPage,
  running,
  error,
  onStart,
  onCancel,
  selectedPage,
  stage,
  latestMessage,
  events,
  editsByPage,
  onEditBubble,
}: WorkspaceViewProps) {
  return (
    <div className="flex flex-1 overflow-hidden">
      <WorkspaceSidebar
        folderPath={folderPath}
        onFolderPathChange={onFolderPathChange}
        provider={provider}
        style={style}
        modelName={modelName}
        onProviderChange={onProviderChange}
        onStyleChange={onStyleChange}
        pages={pages}
        selectedPageIndex={selectedPageIndex}
        onSelectPage={onSelectPage}
        running={running}
        error={error}
        onStart={onStart}
        onCancel={onCancel}
      />
      <div className="flex flex-1 flex-col overflow-hidden">
        <CompareCanvas page={selectedPage} />
        <PipelineStatusBar stage={stage} message={latestMessage} />
      </div>
      <InspectorPanel
        page={selectedPage}
        events={events}
        folderPath={folderPath}
        editsByPage={editsByPage}
        onEditBubble={onEditBubble}
      />
    </div>
  );
}

export default function Home() {
  const job = useTranslationJob();
  const [folderPath, setFolderPath] = useState("");
  const [provider, setProvider] = useState<Provider>("anthropic");
  const [style, setStyle] = useState<Style>("scanlation");
  const [settings, setSettings] = useState<Settings | null>(null);

  useEffect(() => {
    getSettings()
      .then((loaded) => {
        setSettings(loaded);
        setProvider(loaded.default_provider);
        setStyle(loaded.default_style);
      })
      .catch((exc) => toast.error(exc instanceof Error ? exc.message : String(exc)));
  }, []);

  const selectedPage = useMemo(() => {
    if (job.selectedPageIndex == null) return null;
    return job.pages[job.selectedPageIndex] ?? null;
  }, [job.pages, job.selectedPageIndex]);

  const latestMessage = job.events.length > 0 ? job.events[job.events.length - 1].message : undefined;
  const modelName = settings?.providers[provider]?.default_model ?? "";
  const workspaceProps: WorkspaceViewProps = {
    folderPath,
    onFolderPathChange: setFolderPath,
    provider,
    style,
    modelName,
    onProviderChange: setProvider,
    onStyleChange: setStyle,
    pages: job.pages,
    selectedPageIndex: job.selectedPageIndex,
    onSelectPage: job.selectPage,
    running: job.running,
    error: job.error,
    onStart: () => job.start({ folder_path: folderPath.trim(), provider, style }),
    onCancel: job.cancel,
    selectedPage,
    stage: job.stage,
    latestMessage,
    events: job.events,
    backendReady: job.backendReady,
    onRetryBackendHealthCheck: job.retryBackendHealthCheck,
    editsByPage: job.editsByPage,
    onEditBubble: job.setBubbleEdit,
  };

  return (
    <>
      <AppShell>{(view) => renderView(view, workspaceProps)}</AppShell>
      <Toaster />
    </>
  );
}

function BackendWaitingView({ onRetry }: { onRetry: () => void }) {
  return (
    <div className="flex h-full flex-1 items-center justify-center bg-background text-foreground">
      <div className="rounded-lg border border-border bg-card/60 px-6 py-4 text-center shadow-sm">
        <p className="text-sm text-muted-foreground">Đang chờ backend khởi động…</p>
        <Button type="button" variant="outline" className="mt-4" onClick={onRetry}>
          Thử lại
        </Button>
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
