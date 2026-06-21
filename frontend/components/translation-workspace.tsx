"use client";

import { useState } from "react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Progress } from "@/components/ui/progress";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { exportArchive, ExportFormat, Provider, Style } from "@/lib/api-client";
import { useTranslationJob } from "@/hooks/use-translation-job";
import { ProgressLog } from "@/components/progress-log";
import { ResultGallery } from "@/components/result-gallery";

export function TranslationWorkspace() {
  const [folderPath, setFolderPath] = useState("");
  const [provider, setProvider] = useState<Provider>("anthropic");
  const [style, setStyle] = useState<Style>("scanlation");
  const [format, setFormat] = useState<ExportFormat>("CBZ");
  const job = useTranslationJob();

  async function handleStart() {
    if (!folderPath.trim()) {
      toast.error("Nhập thư mục manga trước");
      return;
    }

    await job.start({
      folder_path: folderPath.trim(),
      provider,
      style,
    });
  }

  async function handleExport() {
    try {
      const result = await exportArchive({ folder_path: folderPath.trim(), format });
      toast.success(`Đã export: ${result.archive_path}`);
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    }
  }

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
        setFolderPath(selected);
      }
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    }
  }

  return (
    <div className="grid gap-6 lg:grid-cols-[360px_1fr]">
      <Card>
        <CardHeader>
          <CardTitle>Cấu hình dịch</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex gap-2">
            <Input
              value={folderPath}
              onChange={(event) => setFolderPath(event.target.value)}
              placeholder="D:\\Manga\\OnePiece\\Chapter001"
              aria-label="Thư mục manga"
            />
            <Button type="button" variant="outline" onClick={handlePickFolder}>
              Chọn
            </Button>
          </div>

          <Select value={provider} onValueChange={(value) => setProvider(value as Provider)}>
            <SelectTrigger aria-label="Provider">
              <SelectValue placeholder="Provider" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="anthropic">Anthropic</SelectItem>
              <SelectItem value="google">Google</SelectItem>
              <SelectItem value="openai">OpenAI / Compatible</SelectItem>
            </SelectContent>
          </Select>

          <Select value={style} onValueChange={(value) => setStyle(value as Style)}>
            <SelectTrigger aria-label="Phong cách">
              <SelectValue placeholder="Phong cách" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="scanlation">scanlation</SelectItem>
              <SelectItem value="literal">literal</SelectItem>
              <SelectItem value="casual">casual</SelectItem>
              <SelectItem value="formal">formal</SelectItem>
            </SelectContent>
          </Select>

          <div className="flex gap-2">
            <Button className="flex-1" onClick={handleStart} disabled={job.running}>
              {job.running ? "Đang dịch..." : "Bắt đầu dịch"}
            </Button>
            <Button variant="outline" onClick={job.cancel} disabled={!job.running}>
              Hủy
            </Button>
          </div>

          <Progress value={Math.round(job.progress * 100)} />

          <div className="flex items-center gap-2">
            <Select value={format} onValueChange={(value) => setFormat(value as ExportFormat)}>
              <SelectTrigger aria-label="Định dạng export">
                <SelectValue placeholder="Format" />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="CBZ">CBZ</SelectItem>
                <SelectItem value="ZIP">ZIP</SelectItem>
              </SelectContent>
            </Select>
            <Button variant="secondary" onClick={handleExport} disabled={job.images.length === 0 || job.running}>
              Export
            </Button>
          </div>

          {job.error && <Badge variant="destructive">{job.error}</Badge>}
        </CardContent>
      </Card>

      <div className="space-y-4">
        <ResultGallery images={job.images} />
        <ProgressLog events={job.events} />
      </div>
    </div>
  );
}
