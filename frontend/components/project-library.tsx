"use client";

import { useState } from "react";
import { Clock3, FolderOpen, Image as ImageIcon, RefreshCw } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useI18n } from "@/components/i18n-provider";
import { pickMangaFolder, type ProjectSummary } from "@/lib/api-client";

type Props = {
  projects: ProjectSummary[];
  loading: boolean;
  error: string | null;
  opening: boolean;
  onRefresh: () => void;
  onOpen: (path: string) => Promise<void>;
};

export function ProjectLibrary({ projects, loading, error, opening, onRefresh, onOpen }: Props) {
  const { t } = useI18n();
  const [path, setPath] = useState("");
  const [picking, setPicking] = useState(false);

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
          <Button type="button" variant="outline" size="sm" onClick={onRefresh} disabled={loading} aria-label={t("projects.refresh")}>
            <RefreshCw className="mr-2 size-4" />{t("projects.refresh")}
          </Button>
        </div>

        <section className="rounded-lg border border-border bg-card p-5">
          <h3 className="text-sm font-semibold">{t("projects.openFolder")}</h3>
          <p className="mt-1 text-xs text-muted-foreground">{t("projects.openHint")}</p>
          <form className="mt-4 flex flex-wrap gap-2" onSubmit={(event) => { event.preventDefault(); if (path.trim()) void onOpen(path.trim()); }}>
            <Input className="min-w-56 flex-1 font-mono text-xs" value={path} onChange={(event) => setPath(event.target.value)} placeholder="D:\\Manga\\Chapter01" aria-label={t("projects.folderPath")} disabled={opening || picking} />
            <Button type="button" variant="outline" onClick={() => void chooseFolder()} disabled={opening || picking}><FolderOpen className="mr-2 size-4" />{t("projects.choose")}</Button>
            <Button type="submit" disabled={!path.trim() || opening || picking}>{t("projects.open")}</Button>
          </form>
        </section>

        {error ? <div role="alert" className="mt-5 rounded-md border border-destructive/40 bg-destructive/5 p-3 text-sm text-destructive">{error}</div> : null}
        <section className="mt-9">
          <h3 className="mb-4 text-sm font-semibold">{t("projects.saved")}</h3>
          {loading ? <p className="text-sm text-muted-foreground">{t("common.loading")}</p> : projects.length === 0 ? (
            <div className="rounded-lg border border-dashed border-border px-6 py-12 text-center text-sm text-muted-foreground">{t("projects.empty")}</div>
          ) : (
            <div className="space-y-3">
              {projects.map((project) => (
                <div key={project.id} className={`flex flex-wrap items-center gap-4 rounded-lg border bg-card p-4 ${project.id === recent?.id ? "border-primary/40" : "border-border"}`}>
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
                  <Button type="button" variant="outline" onClick={() => void onOpen(project.folder_path)} disabled={!project.source_available || opening || picking}>{t("projects.open")}</Button>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
