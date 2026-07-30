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
import {
  getSettings,
  getTargetLanguages,
  isTargetLanguage,
  LEGACY_TARGET_LANGUAGE_REGISTRY,
  Provider,
  ReadingDirection,
  saveDefaultTargetLanguage,
  Settings,
  SourceLanguage,
  Style,
  TargetLanguage,
  TargetLanguageOption,
} from "@/lib/api-client";
import { findNextAttentionIndex } from "@/lib/page-diagnostics";

type WorkspaceViewProps = {
  folderPath: string;
  onFolderPathChange: (value: string) => void;
  provider: Provider;
  style: Style;
  sourceLanguage: SourceLanguage;
  targetLanguage: TargetLanguage;
  targetLanguageOptions: TargetLanguageOption[];
  initializationSettled: boolean;
  readingDirection: ReadingDirection;
  modelName: string;
  onProviderChange: (value: Provider) => void;
  onStyleChange: (value: Style) => void;
  onSourceLanguageChange: (value: SourceLanguage) => void;
  onTargetLanguageChange: (value: TargetLanguage) => void;
  onReadingDirectionChange: (value: ReadingDirection) => void;
  pages: ReturnType<typeof useTranslationJob>["pages"];
  selectedPageIndex: ReturnType<typeof useTranslationJob>["selectedPageIndex"];
  onSelectPage: ReturnType<typeof useTranslationJob>["selectPage"];
  running: ReturnType<typeof useTranslationJob>["running"];
  chapterState: ReturnType<typeof useTranslationJob>["chapterState"];
  backupPath: ReturnType<typeof useTranslationJob>["backupPath"];
  error: ReturnType<typeof useTranslationJob>["error"];
  onStart: (ignoreReviewWarnings: boolean) => Promise<boolean>;
  onStartOcr: (replaceExisting: boolean, ignoreReviewWarnings: boolean) => Promise<boolean>;
  onCancel: ReturnType<typeof useTranslationJob>["cancel"];
  selectedPage: ReturnType<typeof useTranslationJob>["pages"][number] | null;
  stage: ReturnType<typeof useTranslationJob>["stage"];
  latestMessage: string | undefined;
  events: ReturnType<typeof useTranslationJob>["events"];
  backendReady: ReturnType<typeof useTranslationJob>["backendReady"];
  onRetryBackendHealthCheck: ReturnType<typeof useTranslationJob>["retryBackendHealthCheck"];
  editsByTarget: ReturnType<typeof useTranslationJob>["editsByTarget"];
  onEditBubble: ReturnType<typeof useTranslationJob>["setBubbleEdit"];
  onPageBubblesChange: ReturnType<typeof useTranslationJob>["updatePageBubbles"];
  onClearTargetEdits: ReturnType<typeof useTranslationJob>["clearEdits"];
  focusMode?: boolean;
};

function renderView(
  view: View,
  workspaceProps: WorkspaceViewProps,
  focusMode = false,
) {
  if (view === "settings") return <SettingsView />;
  if (view === "workspace") {
    return workspaceProps.backendReady === false ? (
      <BackendWaitingView onRetry={workspaceProps.onRetryBackendHealthCheck} />
    ) : (
      <WorkspaceView {...workspaceProps} focusMode={focusMode} />
    );
  }
  if (view === "ocr") {
    return (
      <OcrWorkbench
        folderPath={workspaceProps.folderPath}
        onFolderPathChange={workspaceProps.onFolderPathChange}
        selectedPage={workspaceProps.selectedPage}
        pages={workspaceProps.pages}
        selectedPageIndex={workspaceProps.selectedPageIndex}
        onSelectPage={workspaceProps.onSelectPage}
        sourceLanguage={workspaceProps.sourceLanguage}
        onSourceLanguageChange={workspaceProps.onSourceLanguageChange}
        targetLanguage={workspaceProps.targetLanguage}
        targetLanguageOptions={workspaceProps.targetLanguageOptions}
        onTargetLanguageChange={workspaceProps.onTargetLanguageChange}
        readingDirection={workspaceProps.readingDirection}
        onReadingDirectionChange={workspaceProps.onReadingDirectionChange}
        running={workspaceProps.running}
        chapterState={workspaceProps.chapterState}
        backupPath={workspaceProps.backupPath}
        error={workspaceProps.error}
        onStartOcr={workspaceProps.onStartOcr}
        onCancel={workspaceProps.onCancel}
        onPageBubblesChange={workspaceProps.onPageBubblesChange}
      />
    );
  }
  if (view === "inpaint") {
    return (
      <InpaintWorkbench
        folderPath={workspaceProps.folderPath}
        selectedPage={workspaceProps.selectedPage}
        pages={workspaceProps.pages}
        selectedPageIndex={workspaceProps.selectedPageIndex}
        onSelectPage={workspaceProps.onSelectPage}
        provider={workspaceProps.provider}
        style={workspaceProps.style}
        sourceLanguage={workspaceProps.sourceLanguage}
        targetLanguage={workspaceProps.targetLanguage}
        running={workspaceProps.running}
        onPageBubblesChange={workspaceProps.onPageBubblesChange}
      />
    );
  }
  if (view === "translate") {
    return (
      <TranslateWorkbench
        folderPath={workspaceProps.folderPath}
        selectedPage={workspaceProps.selectedPage}
        pages={workspaceProps.pages}
        selectedPageIndex={workspaceProps.selectedPageIndex}
        onSelectPage={workspaceProps.onSelectPage}
        provider={workspaceProps.provider}
        style={workspaceProps.style}
        sourceLanguage={workspaceProps.sourceLanguage}
        targetLanguage={workspaceProps.targetLanguage}
        modelName={workspaceProps.modelName}
        onPageBubblesChange={workspaceProps.onPageBubblesChange}
      />
    );
  }
  return null;
}
function WorkspaceView({
  folderPath,
  onFolderPathChange,
  provider,
  style,
  sourceLanguage,
  targetLanguage,
  targetLanguageOptions,
  initializationSettled,
  readingDirection,
  modelName,
  onProviderChange,
  onStyleChange,
  onSourceLanguageChange,
  onTargetLanguageChange,
  onReadingDirectionChange,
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
  editsByTarget,
  onEditBubble,
  onPageBubblesChange,
  onClearTargetEdits,
  focusMode = false,
}: WorkspaceViewProps) {
  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      const t = event.target as HTMLElement | null;
      if (t && ["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName)) return;
      if (t?.isContentEditable) return;
      if (event.key === "j") {
        const idx = findNextAttentionIndex(pages, selectedPageIndex, 1);
        if (idx != null) onSelectPage(idx);
      }
      if (event.key === "k") {
        const idx = findNextAttentionIndex(pages, selectedPageIndex, -1);
        if (idx != null) onSelectPage(idx);
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [pages, selectedPageIndex, onSelectPage]);

  return (
    <div className="flex flex-1 overflow-hidden">
      {!focusMode ? (
        <WorkspaceSidebar
          folderPath={folderPath}
          onFolderPathChange={onFolderPathChange}
          provider={provider}
          style={style}
          sourceLanguage={sourceLanguage}
          targetLanguage={targetLanguage}
          targetLanguageOptions={targetLanguageOptions}
          initializationSettled={initializationSettled}
          readingDirection={readingDirection}
          modelName={modelName}
          onProviderChange={onProviderChange}
          onStyleChange={onStyleChange}
          onSourceLanguageChange={onSourceLanguageChange}
          onTargetLanguageChange={onTargetLanguageChange}
          onReadingDirectionChange={onReadingDirectionChange}
          pages={pages}
          selectedPageIndex={selectedPageIndex}
          onSelectPage={onSelectPage}
          running={running}
          error={error}
          onStart={onStart}
          onCancel={onCancel}
          onPageRegenerated={onPageBubblesChange}
        />
      ) : null}
      <div className="flex flex-1 flex-col overflow-hidden">
        <CompareCanvas
          page={selectedPage}
          sourceLanguage={sourceLanguage}
          targetLanguage={targetLanguage}
        />
        <PipelineStatusBar stage={stage} message={latestMessage} />
      </div>
      {!focusMode ? (
        <InspectorPanel
          page={selectedPage}
          events={events}
          folderPath={folderPath}
          targetLanguage={targetLanguage}
          sourceLanguage={sourceLanguage}
          provider={provider}
          style={style}
          pages={pages}
          editsByTarget={editsByTarget}
          onEditBubble={onEditBubble}
          onPageBubblesChange={onPageBubblesChange}
          onClearTargetEdits={onClearTargetEdits}
        />
      ) : null}
    </div>
  );
}

export default function Home() {
  const job = useTranslationJob();
  const hydratePhaseA = job.hydratePhaseA;
  const [folderPath, setFolderPath] = useState("");
  const [provider, setProvider] = useState<Provider>("anthropic");
  const [style, setStyle] = useState<Style>("scanlation");
  const [sourceLanguage, setSourceLanguage] = useState<SourceLanguage>("ja");
  const [targetLanguage, setTargetLanguage] = useState<TargetLanguage>("vi");
  const [targetLanguageOptions, setTargetLanguageOptions] = useState<TargetLanguageOption[]>(
    [...LEGACY_TARGET_LANGUAGE_REGISTRY.target_languages],
  );
  const [readingDirection, setReadingDirection] = useState<ReadingDirection>("rtl");
  const [settings, setSettings] = useState<Settings | null>(null);
  const [initializationSettled, setInitializationSettled] = useState(false);
  const [targetPreferenceSaving, setTargetPreferenceSaving] = useState(false);

  function handleSourceLanguageChange(language: SourceLanguage) {
    if (job.running || language === sourceLanguage) return;
    setSourceLanguage(language);
    setReadingDirection(language === "ja" ? "rtl" : "ltr");
  }

  function handleTargetLanguageChange(language: TargetLanguage) {
    if (
      !initializationSettled ||
      targetPreferenceSaving ||
      job.running ||
      language === targetLanguage
    ) return;
    setTargetLanguage(language);
    job.resetResultsForTarget(language);
    setTargetPreferenceSaving(true);
    saveDefaultTargetLanguage(language)
      .then((saved) => {
        setSettings(saved);
      })
      .catch((exc) => toast.error(exc instanceof Error ? exc.message : String(exc)))
      .finally(() => setTargetPreferenceSaving(false));
  }

  function handleFolderPathChange(path: string) {
    if (job.running || path === folderPath) return;
    setFolderPath(path);
    job.resetResultsForTarget(targetLanguage);
  }

  useEffect(() => {
    let cancelled = false;

    void Promise.allSettled([getSettings(), getTargetLanguages()]).then(
      ([settingsResult, languagesResult]) => {
        if (cancelled) return;

        let loadedTarget: TargetLanguage = "vi";
        if (settingsResult.status === "fulfilled") {
          const loaded = settingsResult.value;
          setSettings(loaded);
          setProvider(loaded.default_provider);
          setStyle(loaded.default_style);
          if (isTargetLanguage(loaded.default_target_language)) {
            loadedTarget = loaded.default_target_language;
          }
        } else {
          toast.error(
            settingsResult.reason instanceof Error
              ? settingsResult.reason.message
              : String(settingsResult.reason),
          );
        }

        if (languagesResult.status === "fulfilled") {
          const options = languagesResult.value.target_languages.filter((language) =>
            isTargetLanguage(language.code),
          );
          const availableOptions =
            options.length > 0
              ? options
              : [...LEGACY_TARGET_LANGUAGE_REGISTRY.target_languages];
          setTargetLanguageOptions(availableOptions);
          if (!availableOptions.some((language) => language.code === loadedTarget)) {
            loadedTarget = availableOptions[0]?.code ?? "vi";
          }
        } else {
          // An older backend does not expose the registry and only supports Vietnamese.
          setTargetLanguageOptions([...LEGACY_TARGET_LANGUAGE_REGISTRY.target_languages]);
          loadedTarget = "vi";
        }

        setTargetLanguage(loadedTarget);
        setInitializationSettled(true);
      },
    );

    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    // Hydrate only when no job is attached to this UI session. OCR jobs
    // reconcile explicitly in the shared hook; a completed A+B job must keep
    // its Phase B page projection instead of being replaced by Phase A data.
    if (!folderPath.trim() || job.running || job.jobId !== null) return;
    void hydratePhaseA(folderPath, targetLanguage).catch(() => undefined);
  }, [folderPath, targetLanguage, job.running, job.jobId, hydratePhaseA]);

  const selectedPage = useMemo(() => {
    if (job.selectedPageIndex == null) return null;
    return job.pages[job.selectedPageIndex] ?? null;
  }, [job.pages, job.selectedPageIndex]);

  const latestMessage = job.events.length > 0 ? job.events[job.events.length - 1].message : undefined;
  const modelName = settings?.providers[provider]?.default_model ?? "";
  const selectedTarget = targetLanguageOptions.find((language) => language.code === targetLanguage);
  const targetUnavailable = !selectedTarget || !selectedTarget.font_support.ready;
  const sourceMatchesTarget = sourceLanguage === targetLanguage;
  const workspaceProps: WorkspaceViewProps = {
    folderPath,
    onFolderPathChange: handleFolderPathChange,
    provider,
    style,
    sourceLanguage,
    targetLanguage,
    targetLanguageOptions,
    initializationSettled: initializationSettled && !targetPreferenceSaving,
    readingDirection,
    modelName,
    onProviderChange: setProvider,
    onStyleChange: setStyle,
    onSourceLanguageChange: handleSourceLanguageChange,
    onTargetLanguageChange: handleTargetLanguageChange,
    onReadingDirectionChange: setReadingDirection,
    pages: job.pages,
    selectedPageIndex: job.selectedPageIndex,
    onSelectPage: job.selectPage,
    running: job.running,
    chapterState: job.chapterState,
    backupPath: job.backupPath,
    error: job.error,
    onStart: async (ignoreReviewWarnings) => {
      if (!initializationSettled || targetPreferenceSaving) {
        toast.error("Đang tải cấu hình ngôn ngữ, vui lòng thử lại sau giây lát.");
        return false;
      }
      if (sourceMatchesTarget) {
        toast.error("Ngôn ngữ nguồn và ngôn ngữ đích phải khác nhau.");
        return false;
      }
      if (targetUnavailable) {
        toast.error("Font hiện tại chưa hỗ trợ ngôn ngữ đích này.");
        return false;
      }
      try {
        const chapter = await job.hydratePhaseA(folderPath.trim(), targetLanguage);
        if (chapter && chapter.state !== "none" && !window.confirm(
          "Chapter đã có Phase A. Chạy A+B sẽ sao lưu metadata/bản dịch tay và output cũ trước khi thay thế. Tiếp tục?",
        )) {
          return false;
        }
      } catch {
        toast.error("Không thể kiểm tra trạng thái Phase A hiện tại.");
        return false;
      }
      return job.start({
        folder_path: folderPath.trim(),
        provider,
        style,
        source_lang: sourceLanguage,
        target_lang: targetLanguage,
        reading_direction: readingDirection,
        ignore_review_warnings: ignoreReviewWarnings,
      });
    },
    onStartOcr: async (replaceExisting, ignoreReviewWarnings) => {
      if (!folderPath.trim()) {
        toast.error("Chọn thư mục trước khi chạy OCR.");
        return false;
      }
      let shouldReplace = replaceExisting;
      if (!shouldReplace) {
        try {
          const chapter = await job.hydratePhaseA(folderPath.trim(), targetLanguage);
          if (chapter && chapter.state !== "none") {
            shouldReplace = window.confirm(
              "Phase A hiện có sẽ được sao lưu; metadata mới sẽ bắt đầu với ô dịch tay trống. Tiếp tục chạy lại?",
            );
            if (!shouldReplace) return false;
          }
        } catch {
          toast.error("Không thể kiểm tra trạng thái Phase A hiện tại.");
          return false;
        }
      }
      return job.startOcr({
        folder_path: folderPath.trim(),
        source_lang: sourceLanguage,
        target_lang: targetLanguage,
        reading_direction: readingDirection,
        ignore_review_warnings: ignoreReviewWarnings,
        replace_existing: shouldReplace,
      });
    },
    onCancel: job.cancel,
    selectedPage,
    stage: job.stage,
    latestMessage,
    events: job.events,
    backendReady: job.backendReady,
    onRetryBackendHealthCheck: job.retryBackendHealthCheck,
    editsByTarget: job.editsByTarget,
    onEditBubble: job.setBubbleEdit,
    onPageBubblesChange: job.updatePageBubbles,
    onClearTargetEdits: job.clearEdits,
  };

  return (
    <>
      <AppShell>
        {(view, { focusMode }) => renderView(view, workspaceProps, focusMode)}
      </AppShell>
      <Toaster />
    </>
  );
}

function BackendWaitingView({ onRetry }: { onRetry: () => void }) {
  return (
    <div className="flex h-full flex-1 items-center justify-center bg-background text-foreground">
      <div className="rounded-lg border border-border bg-card px-8 py-6 text-center shadow-[var(--shadow-panel)]">
        <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-muted-foreground">
          Backend
        </p>
        <p className="mt-2 text-sm font-medium text-foreground">
          Đang chờ backend khởi động
        </p>
        <Button type="button" variant="outline" className="mt-4" onClick={onRetry}>
          Thử lại
        </Button>
      </div>
    </div>
  );
}
