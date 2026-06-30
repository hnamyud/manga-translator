"use client";

import { toast } from "sonner";
import { CheckCircle, Image as ImageIcon, Sparkles } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";
import { PageResult, Provider, Style } from "@/lib/api-client";

type Props = {
  folderPath: string;
  onFolderPathChange: (path: string) => void;
  provider: Provider;
  style: Style;
  modelName: string;
  onProviderChange: (provider: Provider) => void;
  onStyleChange: (style: Style) => void;
  pages: PageResult[];
  selectedPageIndex: number | null;
  onSelectPage: (index: number) => void;
  running: boolean;
  error: string | null;
  onStart: () => void;
  onCancel: () => void;
};

export function WorkspaceSidebar({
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
}: Props) {
  async function handlePickFolder() {
    if (typeof window === "undefined") return;
    try {
      const mod = await import("@tauri-apps/plugin-dialog");
      const selected = await mod.open({
        directory: true,
        multiple: false,
        title: "Chọn thư mục manga",
      });
      if (typeof selected === "string") {
        onFolderPathChange(selected);
      }
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    }
  }

  return (
    <aside
      className="flex w-[280px] shrink-0 flex-col border-r border-border bg-card"
      aria-label="Tệp tin workspace"
    >
      <div className="flex flex-col gap-3 p-4">
        <Button
          type="button"
          variant="outline"
          onClick={handlePickFolder}
          className="w-full"
        >
          Chọn thư mục
        </Button>
        <Input
          aria-label="Đường dẫn thư mục"
          value={folderPath}
          onChange={(event) => onFolderPathChange(event.target.value)}
          placeholder="D:\\Manga\\Chapter01"
          disabled={running}
          className="font-mono text-xs"
        />
        {folderPath && (
          <div className="rounded border border-border bg-background px-2 py-1">
            <p className="truncate font-mono text-[11px] text-muted-foreground">
              {folderPath}
            </p>
          </div>
        )}
        <div className="grid grid-cols-2 gap-2">
          <select
            aria-label="Provider"
            value={provider}
            onChange={(event) => onProviderChange(event.target.value as Provider)}
            disabled={running}
            className="rounded border border-border bg-background px-2 py-1 text-xs text-foreground"
          >
            <option value="anthropic">Anthropic</option>
            <option value="google">Google</option>
            <option value="openai">OpenAI</option>
          </select>
          <select
            aria-label="Phong cách"
            value={style}
            onChange={(event) => onStyleChange(event.target.value as Style)}
            disabled={running}
            className="rounded border border-border bg-background px-2 py-1 text-xs text-foreground"
          >
            <option value="scanlation">scanlation</option>
            <option value="literal">literal</option>
            <option value="casual">casual</option>
            <option value="formal">formal</option>
          </select>
        </div>
        {modelName && (
          <div className="rounded border border-border bg-background px-2 py-1">
            <p className="font-mono text-[10px] uppercase tracking-widest text-muted-foreground">
              Model
            </p>
            <p className="truncate font-mono text-[11px] text-foreground">{modelName}</p>
          </div>
        )}
      </div>

      <div className="flex-1 overflow-y-auto px-2 pb-4">
        <h3 className="mb-2 px-2 font-mono text-[10px] uppercase tracking-widest text-muted-foreground">
          Tệp tin Workspace
        </h3>
        <div className="space-y-px">
          {pages.length === 0 ? (
            <div className="px-2 py-2 text-xs text-muted-foreground">
              Chưa có trang nào.
            </div>
          ) : (
            pages.map((page, index) => {
              const isActive = index === selectedPageIndex;
              return (
                <button
                  key={`${page.page}-${page.name}`}
                  type="button"
                  onClick={() => onSelectPage(index)}
                  className={cn(
                    "group flex w-full items-center gap-3 rounded px-2 py-1.5 text-left transition-colors",
                    isActive
                      ? "bg-muted text-foreground"
                      : "text-muted-foreground hover:bg-muted hover:text-foreground",
                  )}
                >
                  <ImageIcon className="size-4 shrink-0" aria-hidden="true" />
                  <span className="flex-1 truncate font-mono text-xs">
                    {page.name || `Trang ${page.page}`}
                  </span>
                  {page.status === "done" && (
                    <CheckCircle
                      className="size-3.5 text-foreground"
                      aria-label="Hoàn tất"
                    />
                  )}
                  {page.status === "running" && (
                    <span
                      className="size-2 animate-pulse rounded-full bg-foreground"
                      aria-label="Đang xử lý"
                    />
                  )}
                  {page.status === "failed" && (
                    <span
                      className="size-2 rounded-full bg-destructive"
                      aria-label="Lỗi"
                    />
                  )}
                </button>
              );
            })
          )}
        </div>
      </div>

      <div className="flex flex-col gap-2 border-t border-border p-4">
        <div className="flex gap-2">
          <Button
            type="button"
            variant="outline"
            onClick={onStart}
            disabled={running}
            className="flex-1"
          >
            <Sparkles className="mr-1 size-4" aria-hidden="true" />
            Dịch tất cả
          </Button>
          <Button
            type="button"
            variant="secondary"
            onClick={onCancel}
            disabled={!running}
            className="flex-1"
          >
            Hủy
          </Button>
        </div>
        {error && (
          <p className="text-xs text-destructive" role="alert">
            {error}
          </p>
        )}
      </div>
    </aside>
  );
}
