"use client";

import { useRef, useState } from "react";
import { Clock3, FolderOpen, Image as ImageIcon, RefreshCw, Trash2, Upload } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { useI18n } from "@/components/i18n-provider";
import {
  importProjectArchive,
  pickMangaFolder,
  type ProjectSummary,
  type Provider,
  type ReadingDirection,
  type SourceLanguage,
  type Style,
  type TargetLanguage,
} from "@/lib/api-client";
import { BatchQueuePanel } from "@/components/batch-queue-panel";
import { cn } from "@/lib/utils";

type Props = {
  projects: ProjectSummary[];
  loading: boolean;
  error: string | null;
  opening: boolean;
  provider?: Provider;
  style?: Style;
  sourceLanguage?: SourceLanguage;
  targetLanguage?: TargetLanguage;
  readingDirection?: ReadingDirection;
  onRefresh: () => void;
  onOpen: (path: string) => Promise<void>;
  onDelete: (project: ProjectSummary) => Promise<void>;
};

export function ProjectLibrary({
  projects,
  loading,
  error,
  opening,
  provider = "anthropic",
  style = "scanlation",
  sourceLanguage = "ja",
  targetLanguage = "vi",
  readingDirection = "rtl",
  onRefresh,
  onOpen,
  onDelete,
}: Props) {
  const { t } = useI18n();
  const [path, setPath] = useState("");
  const [picking, setPicking] = useState(false);
  const [importing, setImporting] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [deleteTarget, setDeleteTarget] = useState<ProjectSummary | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [batchIds, setBatchIds] = useState<string[]>([]);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const busy = opening || picking || deleting || importing;

  async function confirmDelete() {
    if (!deleteTarget || deleting) return;
    setDeleting(true);
    try {
      await onDelete(deleteTarget);
      setBatchIds((prev) => prev.filter((id) => id !== deleteTarget.id));
      setDeleteTarget(null);
      toast.success(t("projects.deleted"));
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setDeleting(false);
    }
  }

  async function chooseFolder() {
    setPicking(true);
    try {
      const chosen = await pickMangaFolder(path);
      if (chosen !== null) {
        setPath(chosen);
        await onOpen(chosen);
      }
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setPicking(false);
    }
  }

  async function handleArchiveFile(file: File) {
    if (busy) return;
    const lower = file.name.toLowerCase();
    if (!lower.endsWith(".cbz") && !lower.endsWith(".zip") && !lower.endsWith(".pdf")) {
      toast.error(t("importArchive.invalidType"));
      return;
    }
    setImporting(true);
    try {
      const imported = await importProjectArchive(file);
      toast.success(t("importArchive.success", { name: imported.name, count: imported.page_count }));
      onRefresh();
      await onOpen(imported.folder_path);
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setImporting(false);
    }
  }

  function toggleBatch(id: string) {
    setBatchIds((prev) => (prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]));
  }

  const batchProjects = projects.filter((p) => batchIds.includes(p.id) && p.source_available);
  const recent = projects[0];

  return (
    <div className="flex flex-1 overflow-y-auto bg-background">
      <div className="mx-auto w-full max-w-5xl px-6 py-10 md:px-10">
        <div className="mb-8 flex items-start justify-between gap-4">
          <div>
            <p className="font-mono text-[11px] uppercase tracking-[0.2em] text-muted-foreground">MangaPipeline / Projects</p>
            <h2 className="mt-2 text-3xl font-semibold tracking-tight">{t("projects.title")}</h2>
            <p className="mt-2 text-sm text-muted-foreground">{t("projects.description")}</p>
          </div>
          <Button type="button" variant="outline" size="sm" onClick={onRefresh} disabled={loading || busy || !!deleteTarget} aria-label={t("projects.refresh")}>
            <RefreshCw className="mr-2 size-4" />{t("projects.refresh")}
          </Button>
        </div>

        <div className="grid gap-4 md:grid-cols-2">
          <section className="rounded-lg border border-border bg-card p-5">
            <h3 className="text-sm font-semibold">{t("projects.openFolder")}</h3>
            <p className="mt-1 text-xs text-muted-foreground">{t("projects.openHint")}</p>
            <form className="mt-4 flex flex-wrap gap-2" onSubmit={(event) => { event.preventDefault(); if (path.trim() && !busy) void onOpen(path.trim()); }}>
              <Input className="min-w-44 flex-1 font-mono text-xs" value={path} onChange={(event) => setPath(event.target.value)} placeholder="D:\\Manga\\Chapter01" aria-label={t("projects.folderPath")} disabled={busy} />
              <Button type="button" variant="outline" onClick={() => void chooseFolder()} disabled={busy}><FolderOpen className="mr-2 size-4" />{t("projects.choose")}</Button>
              <Button type="submit" disabled={!path.trim() || busy}>{t("projects.open")}</Button>
            </form>
          </section>

          <section
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              const file = e.dataTransfer.files?.[0];
              if (file) void handleArchiveFile(file);
            }}
            className={cn(
              "flex flex-col justify-between rounded-lg border border-dashed p-5 transition-colors",
              dragOver ? "border-primary bg-primary/5" : "border-border bg-card",
            )}
          >
            <div>
              <h3 className="text-sm font-semibold">{t("importArchive.title")}</h3>
              <p className="mt-1 text-xs text-muted-foreground">{t("importArchive.hint")}</p>
            </div>
            <div className="mt-4 flex items-center gap-2">
              <input
                ref={fileInputRef}
                type="file"
                accept=".cbz,.zip,.pdf"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  e.target.value = "";
                  if (file) void handleArchiveFile(file);
                }}
              />
              <Button type="button" variant="outline" disabled={busy} onClick={() => fileInputRef.current?.click()}>
                <Upload className="mr-2 size-4" />
                {importing ? t("importArchive.importing") : t("importArchive.button")}
              </Button>
            </div>
          </section>
        </div>

        {batchProjects.length > 0 ? (
          <div className="mt-6">
            <BatchQueuePanel
              selectedProjects={batchProjects}
              provider={provider}
              style={style}
              sourceLanguage={sourceLanguage}
              targetLanguage={targetLanguage}
              readingDirection={readingDirection}
              onClearSelection={() => setBatchIds([])}
              onRemoveProject={(id) => setBatchIds((prev) => prev.filter((item) => item !== id))}
              onBatchComplete={onRefresh}
            />
          </div>
        ) : null}

        {error ? <div role="alert" className="mt-5 rounded-md border border-destructive/40 bg-destructive/5 p-3 text-sm text-destructive">{error}</div> : null}
        <section className="mt-9">
          <h3 className="mb-4 text-sm font-semibold">{t("projects.saved")}</h3>
          {loading ? <p className="text-sm text-muted-foreground">{t("common.loading")}</p> : projects.length === 0 ? (
            <div className="rounded-lg border border-dashed border-border px-6 py-12 text-center text-sm text-muted-foreground">{t("projects.empty")}</div>
          ) : (
            <div className="space-y-3">
              {projects.map((project) => (
                <div key={project.id} className={`flex flex-wrap items-center gap-4 rounded-lg border bg-card p-4 ${project.id === recent?.id ? "border-primary/40" : "border-border"}`}>
                  <input
                    type="checkbox"
                    checked={batchIds.includes(project.id)}
                    disabled={!project.source_available || busy}
                    onChange={() => toggleBatch(project.id)}
                    aria-label={t("batchQueue.selectProject", { name: project.name })}
                    className="size-4 accent-primary"
                  />
                  <div className="flex size-11 shrink-0 items-center justify-center rounded-md bg-muted"><FolderOpen className="size-5 text-muted-foreground" /></div>
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-medium">{project.name}</span>
                      {project.id === recent?.id && project.last_opened_at ? <span className="rounded bg-primary/10 px-2 py-0.5 text-[10px] text-primary">{t("projects.recent")}</span> : null}
                    </div>
                    <p className="mt-1 truncate font-mono text-xs text-muted-foreground" title={project.folder_path}>{project.folder_path}</p>
                    <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
                      <span className="inline-flex items-center gap-1"><ImageIcon className="size-3" />{project.page_count} {t("projects.pages")}</span>
                      <span>Phase A: {project.phase_a_status}</span>
                      {project.last_opened_at ? <span className="inline-flex items-center gap-1"><Clock3 className="size-3" />{new Date(project.last_opened_at).toLocaleString()}</span> : null}
                    </div>
                    {project.warning ? <p className="mt-2 text-xs text-amber-700 dark:text-amber-400">{project.warning}</p> : null}
                  </div>
                  <div className="flex items-center gap-2">
                    <Button type="button" variant="outline" onClick={() => void onOpen(project.folder_path)} disabled={!project.source_available || busy}>{t("projects.open")}</Button>
                    <Button type="button" variant="outline" className="text-destructive hover:bg-destructive/10 hover:text-destructive" onClick={() => setDeleteTarget(project)} disabled={busy || loading} aria-label={t("projects.deleteLabel", { name: project.name })}>
                      <Trash2 className="mr-2 size-4" />{t("projects.delete")}
                    </Button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
      <Dialog open={deleteTarget !== null} onOpenChange={(open) => { if (!open && !deleting) setDeleteTarget(null); }}>
        <DialogContent showCloseButton={!deleting} onOpenAutoFocus={(event) => { event.preventDefault(); document.getElementById("cancel-project-delete")?.focus(); }}>
          <DialogHeader>
            <DialogTitle>{t("projects.deleteTitle", { name: deleteTarget?.name ?? "" })}</DialogTitle>
            <DialogDescription>{t("projects.deleteDescription")}</DialogDescription>
          </DialogHeader>
          <p className="break-all font-mono text-xs text-muted-foreground">{deleteTarget?.folder_path}</p>
          <DialogFooter>
            <Button id="cancel-project-delete" type="button" variant="outline" onClick={() => setDeleteTarget(null)} disabled={deleting}>{t("common.cancel")}</Button>
            <Button type="button" variant="destructive" onClick={() => void confirmDelete()} disabled={deleting}>
              <Trash2 className="mr-2 size-4" />{t(deleting ? "projects.deleting" : "projects.deleteConfirm")}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}
