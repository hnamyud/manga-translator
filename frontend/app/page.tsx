"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { Toaster } from "@/components/ui/sonner";
import { Button } from "@/components/ui/button";
import { AppShell } from "@/components/app-shell";
import { ProjectLibrary } from "@/components/project-library";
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
  getProjects,
  openProject,
  deleteProject,
  ProjectSummary,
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
import { useI18n } from "@/components/i18n-provider";
import { isUiLanguage } from "@/lib/i18n";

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
  const { setLocale, t } = useI18n();
  const job = useTranslationJob();
  const hydratePhaseA = job.hydratePhaseA;
  const [folderPath, setFolderPath] = useState("");
  const [view, setView] = useState<View>("projects");
  const [selectedProject, setSelectedProject] = useState<ProjectSummary | null>(null);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [projectsLoading, setProjectsLoading] = useState(true);
  const [projectsError, setProjectsError] = useState<string | null>(null);
  const [openingProject, setOpeningProject] = useState(false);
  const openSequenceRef = useRef(0);
  const [provider, setProvider] = useState<Provider>("anthropic");
  const [style, setStyle] = useState<Style>("scanlation");
  const [sourceLanguage, setSourceLanguage] = useState<SourceLanguage>("ja");
  const [targetLanguage, setTargetLanguage] = useState<TargetLanguage>("vi");
  const [targetLanguageOptions, setTargetLanguageOptions] = useState<TargetLanguageOption[]>(
    LEGACY_TARGET_LANGUAGE_REGISTRY.target_languages.map((language) => ({
      ...language,
      font_support: { ...language.font_support, ready: false },
    })),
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
    // Project switching is exclusively handled by the Library.
    changeView("projects");
  }

  const refreshProjects = useCallback(async () => {
    setProjectsLoading(true);
    setProjectsError(null);
    try {
      setProjects(await getProjects());
    } catch (exc) {
      setProjectsError(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setProjectsLoading(false);
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    void getProjects()
      .then((items) => { if (!cancelled) setProjects(items); })
      .catch((exc) => { if (!cancelled) setProjectsError(exc instanceof Error ? exc.message : String(exc)); })
      .finally(() => { if (!cancelled) setProjectsLoading(false); });
    return () => { cancelled = true; };
  }, []);

  function changeView(next: View) {
    if (next === "projects") {
      if (job.running || openingProject) return;
      ++openSequenceRef.current;
      job.resetResultsForTarget(targetLanguage);
      setSelectedProject(null);
      setFolderPath("");
      setView("projects");
      void refreshProjects();
      return;
    }
    if (next !== "settings" && !selectedProject) return;
    setView(next);
  }

  async function handleDeleteProject(project: ProjectSummary) {
    await deleteProject(project.id);
    setProjects((items) => items.filter((item) => item.id !== project.id));
    if (selectedProject?.id === project.id) {
      ++openSequenceRef.current;
      job.resetResultsForTarget(targetLanguage);
      setSelectedProject(null);
      setFolderPath("");
    }
  }

  async function handleOpenProject(path: string) {
    if (job.running || openingProject) return;
    const sequence = ++openSequenceRef.current;
    setOpeningProject(true);
    setProjectsError(null);
    try {
      const project = await openProject(path);
      if (sequence !== openSequenceRef.current) return;
      job.resetResultsForTarget(targetLanguage);
      setSelectedProject(project);
      setFolderPath(project.folder_path);
      setView("workspace");
    } catch (exc) {
      if (sequence === openSequenceRef.current) setProjectsError(exc instanceof Error ? exc.message : String(exc));
    } finally {
      if (sequence === openSequenceRef.current) setOpeningProject(false);
    }
  }

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      try {
        const loaded = await getSettings(true);
        if (cancelled) return;
        setSettings(loaded);
        if (isUiLanguage(loaded.ui_language)) setLocale(loaded.ui_language);
        setProvider(loaded.default_provider);
        setStyle(loaded.default_style);
        if (isTargetLanguage(loaded.default_target_language)) {
          setTargetLanguage(loaded.default_target_language);
        }
      } catch (exc) {
        if (!cancelled) toast.error(exc instanceof Error ? exc.message : String(exc));
      } finally {
        if (!cancelled) setInitializationSettled(true);
      }
      try {
        const registry = await getTargetLanguages();
        if (cancelled) return;
        const options = registry.target_languages.filter((language) => isTargetLanguage(language.code));
        if (options.length > 0) {
          setTargetLanguageOptions(options);
          setTargetLanguage((current) => options.some((language) => language.code === current)
            ? current : options[0].code);
        }
      } catch (exc) {
        if (!cancelled) toast.error(exc instanceof Error ? exc.message : String(exc));
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [setLocale]);

  useEffect(() => {
    // Hydrate only when no job is attached to this UI session. OCR jobs
    // reconcile explicitly in the shared hook; a completed A+B job must keep
    // its Phase B page projection instead of being replaced by Phase A data.
    if (!selectedProject || !folderPath.trim() || job.running || job.jobId !== null) return;
    const timeout = window.setTimeout(() => {
      void hydratePhaseA(folderPath, targetLanguage).catch(() => undefined);
    }, 300);
    return () => window.clearTimeout(timeout);
  }, [selectedProject, folderPath, targetLanguage, job.running, job.jobId, hydratePhaseA]);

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
        toast.error(t("job.languageSettingsLoading"));
        return false;
      }
      if (sourceMatchesTarget) {
        toast.error(t("job.sameLanguages"));
        return false;
      }
      if (targetUnavailable) {
        toast.error(t("job.targetFontUnavailable"));
        return false;
      }
      try {
        const chapter = await job.hydratePhaseA(folderPath.trim(), targetLanguage);
        if (!chapter) return false;
        if (chapter && chapter.state !== "none" && !window.confirm(
          t("job.replaceFullConfirm"),
        )) {
          return false;
        }
      } catch {
        toast.error(t("job.phaseACheckFailed"));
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
        toast.error(t("job.selectFolderForOcr"));
        return false;
      }
      let shouldReplace = replaceExisting;
      if (!shouldReplace) {
        try {
          const chapter = await job.hydratePhaseA(folderPath.trim(), targetLanguage);
          if (!chapter) return false;
          if (chapter && chapter.state !== "none") {
            shouldReplace = window.confirm(
              t("job.replaceOcrConfirm"),
            );
            if (!shouldReplace) return false;
          }
        } catch {
          toast.error(t("job.phaseACheckFailed"));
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
      <AppShell view={view} onViewChange={changeView} hasProject={selectedProject !== null} jobRunning={job.running}>
        {(activeView, { focusMode }) => activeView === "projects"
          ? <ProjectLibrary projects={projects} loading={projectsLoading} error={projectsError} opening={openingProject} provider={provider} style={style} sourceLanguage={sourceLanguage} targetLanguage={targetLanguage} readingDirection={readingDirection} onRefresh={() => void refreshProjects()} onOpen={handleOpenProject} onDelete={handleDeleteProject} />
          : renderView(activeView, workspaceProps, focusMode)}
      </AppShell>
      <Toaster />
    </>
  );
}

function BackendWaitingView({ onRetry }: { onRetry: () => void }) {
  const { t } = useI18n();
  return (
    <div className="flex h-full flex-1 items-center justify-center bg-background text-foreground">
      <div className="rounded-lg border border-border bg-card px-8 py-6 text-center shadow-[var(--shadow-panel)]">
        <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-muted-foreground">
          Backend
        </p>
        <p className="mt-2 text-sm font-medium text-foreground">
          {t("backend.waiting")}
        </p>
        <Button type="button" variant="outline" className="mt-4" onClick={onRetry}>
          {t("common.retry")}
        </Button>
      </div>
    </div>
  );
}
