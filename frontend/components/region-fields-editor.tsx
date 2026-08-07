"use client";

import { ReactNode, useEffect, useState } from "react";
import { FontProfile, getFonts, Region } from "@/lib/api-client";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";
import { useI18n } from "@/components/i18n-provider";

type JsonFieldName = "bbox" | "bubble_bbox" | "render_polygon" | "text_boxes" | "render" | "translation_segments";

export function RegionFieldsEditor({
  region,
  jsonDrafts,
  jsonErrors,
  onTextChange,
  onTypeChange,
  onProcessingStateChange,
  onRenderPatch,
  onJsonChange,
  extra,
}: {
  region: Region | null;
  jsonDrafts: Record<string, string>;
  jsonErrors: Record<string, string>;
  onTextChange: (sourceText: string) => void;
  onTypeChange: (type: string) => void;
  onProcessingStateChange: (state: "ready" | "review") => void;
  onRenderPatch: (patch: Record<string, unknown>) => void;
  onJsonChange: (field: JsonFieldName, value: string) => void;
  /** Slot chèn sau source_text (vd: ô dịch tay ở OCR workbench). */
  extra?: ReactNode;
}) {
  const { t } = useI18n();
  const [fonts, setFonts] = useState<FontProfile[]>([]);

  useEffect(() => {
    getFonts().then((result) => setFonts(result.fonts)).catch(() => setFonts([]));
  }, []);

  if (!region) return null;

  const render = region.render ?? {};
  const fontOverrideId = render.font_source === "settings"
    ? undefined
    : render.font_id;

  return (
    <section className="min-h-0 overflow-auto border-t border-border bg-background/80 p-4">
      <div className="mb-3 flex items-start justify-between gap-3">
        <div className="min-w-0">
          <h3 className="truncate font-mono text-xs uppercase tracking-tight text-foreground">
            {t("regionEditor.region", { id: region.id })}
          </h3>
          <p className="mt-1 text-[11px] text-muted-foreground">
            {t("regionEditor.description")}
          </p>
        </div>
        <div className="grid grid-cols-2 gap-2">
          <label className="grid gap-1 text-xs text-muted-foreground">
            <span>type</span>
            <Select value={String(region.type ?? "dialogue")} onValueChange={onTypeChange}>
              <SelectTrigger size="sm" className="w-full"><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="dialogue">dialogue</SelectItem>
                <SelectItem value="ambient">ambient</SelectItem>
                <SelectItem value="sfx">sfx</SelectItem>
              </SelectContent>
            </Select>
          </label>
          <label className="grid gap-1 text-xs text-muted-foreground">
            <span>state</span>
            <Select value={region.processing_state ?? "ready"} onValueChange={(value) => onProcessingStateChange(value as "ready" | "review")}>
              <SelectTrigger size="sm" className="w-full"><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="ready">ready</SelectItem>
                <SelectItem value="review">review</SelectItem>
              </SelectContent>
            </Select>
          </label>
        </div>
      </div>

      <div className="grid gap-3">
        <label className="grid gap-2 text-xs text-muted-foreground">
          <span>source_text</span>
          <Textarea
            value={String(region.source_text ?? "")}
            onChange={(event) => onTextChange(event.target.value)}
            className="field-sizing-fixed min-h-20 resize-y font-mono text-xs"
          />
          <span className="text-[11px]">
            {t("regionEditor.review", { reasons: (region.review_reasons ?? []).join(", ") || t("regionEditor.none") })}
          </span>
        </label>

        {extra}

        <div className="control-auto-grid">
          <label className="grid gap-1 text-xs text-muted-foreground">
            <span>font override</span>
            <select
              value={String(fontOverrideId ?? "default")}
              onChange={(event) => {
                const fontId = event.target.value === "default"
                  ? undefined
                  : event.target.value;
                onRenderPatch({
                  font_id: fontId,
                  font_source: fontId ? "override" : undefined,
                });
              }}
              className="h-8 rounded-md border border-input bg-background px-2 text-xs text-foreground shadow-xs outline-none focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50"
            >
              <option value="default">{t("regionEditor.fromSettings")}</option>
              {fonts.map((font) => (
                <option key={font.id} value={font.id}>{font.family} · {font.style}</option>
              ))}
            </select>
          </label>
          <label className="grid gap-1 text-xs text-muted-foreground">
            <span>layout mode</span>
            <select
              value={String(render.mode ?? "auto")}
              onChange={(event) => onRenderPatch({ mode: event.target.value === "auto" ? undefined : event.target.value, layout_engine: "v2" })}
              className="h-8 rounded-md border border-input bg-background px-2 text-xs text-foreground shadow-xs outline-none focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50"
            >
              <option value="auto">{t("regionEditor.auto")}</option>
              <option value="horizontal_wide">horizontal_wide</option>
              <option value="horizontal_columnar">horizontal_columnar</option>
            </select>
          </label>
          <label className="grid gap-1 text-xs text-muted-foreground">
            <span>case override</span>
            <select
              value={String(render.case_mode ?? "default")}
              onChange={(event) => onRenderPatch({ case_mode: event.target.value === "default" ? undefined : event.target.value })}
              className="h-8 rounded-md border border-input bg-background px-2 text-xs text-foreground shadow-xs outline-none focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50"
            >
              <option value="default">{t("regionEditor.fromSettings")}</option>
              <option value="preserve">{t("regionEditor.preserve")}</option>
              <option value="uppercase">{t("regionEditor.uppercase")}</option>
              <option value="lowercase">{t("regionEditor.lowercase")}</option>
            </select>
          </label>
        </div>

        <details className="rounded-md border border-border bg-card/40 p-3">
          <summary className="cursor-pointer font-mono text-[11px] uppercase tracking-wide text-muted-foreground">{t("regionEditor.advanced")}</summary>
          <div className="metadata-auto-grid mt-3">
            <JsonField field="bbox" value={region.bbox} draft={jsonDrafts[`${region.id}:bbox`]} error={jsonErrors[`${region.id}:bbox`]} onChange={onJsonChange} />
            <JsonField field="bubble_bbox" value={region.bubble_bbox} draft={jsonDrafts[`${region.id}:bubble_bbox`]} error={jsonErrors[`${region.id}:bubble_bbox`]} onChange={onJsonChange} />
            <JsonField field="render_polygon" value={region.render_polygon} draft={jsonDrafts[`${region.id}:render_polygon`]} error={jsonErrors[`${region.id}:render_polygon`]} onChange={onJsonChange} />
            <JsonField field="text_boxes" value={region.text_boxes} draft={jsonDrafts[`${region.id}:text_boxes`]} error={jsonErrors[`${region.id}:text_boxes`]} onChange={onJsonChange} />
            <JsonField field="render" value={region.render} draft={jsonDrafts[`${region.id}:render`]} error={jsonErrors[`${region.id}:render`]} onChange={onJsonChange} />
            <JsonField field="translation_segments" value={region.translation_segments} draft={jsonDrafts[`${region.id}:translation_segments`]} error={jsonErrors[`${region.id}:translation_segments`]} onChange={onJsonChange} />
          </div>
          <p className="mt-3 text-[11px] text-muted-foreground">
            {t("regionEditor.advancedHint")}
          </p>
        </details>
      </div>
    </section>
  );
}

function JsonField({
  field,
  value,
  draft,
  error,
  onChange,
}: {
  field: JsonFieldName;
  value: unknown;
  draft?: string;
  error?: string;
  onChange: (field: JsonFieldName, value: string) => void;
}) {
  return (
    <label className="grid min-w-0 gap-2 text-xs text-muted-foreground">
      <span className="truncate">{field}</span>
      <Textarea
        value={draft ?? formatJson(value)}
        spellCheck={false}
        onChange={(event) => onChange(field, event.target.value)}
        className={cn("field-sizing-fixed h-24 min-h-24 resize-y overflow-auto font-mono text-[11px]", error ? "border-destructive" : "")}
      />
      {error ? <span className="text-[11px] text-destructive">{error}</span> : null}
    </label>
  );
}

function formatJson(value: unknown): string {
  if (value == null) return "";
  return JSON.stringify(value, null, 2);
}
