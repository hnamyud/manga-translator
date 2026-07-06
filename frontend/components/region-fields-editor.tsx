"use client";

import { Region } from "@/lib/api-client";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";

type JsonFieldName = "bbox" | "bubble_bbox" | "text_boxes";

export function RegionFieldsEditor({
  region,
  jsonDrafts,
  jsonErrors,
  onTextChange,
  onTypeChange,
  onJsonChange,
}: {
  region: Region | null;
  jsonDrafts: Record<string, string>;
  jsonErrors: Record<string, string>;
  onTextChange: (sourceText: string) => void;
  onTypeChange: (type: string) => void;
  onJsonChange: (field: JsonFieldName, value: string) => void;
}) {
  if (!region) return null;

  return (
    <section className="border-t border-border bg-background/80 p-4">
      <div className="mb-3 flex items-start justify-between gap-3">
        <div className="min-w-0">
          <h3 className="truncate font-mono text-xs uppercase tracking-tight text-foreground">
            Vùng {region.id}
          </h3>
          <p className="mt-1 text-[11px] text-muted-foreground">
            Sửa text, loại vùng, bbox và vùng mask.
          </p>
        </div>
        <label className="grid gap-1 text-xs text-muted-foreground">
          <span>type</span>
          <Select value={String(region.type ?? "dialogue")} onValueChange={onTypeChange}>
            <SelectTrigger size="sm" className="w-32">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="dialogue">dialogue</SelectItem>
              <SelectItem value="ambient">ambient</SelectItem>
              <SelectItem value="sfx">sfx</SelectItem>
            </SelectContent>
          </Select>
        </label>
      </div>

      <div className="grid gap-3">
        <label className="grid gap-2 text-xs text-muted-foreground">
          <span>source_text</span>
          <Textarea
            value={String(region.source_text ?? "")}
            onChange={(event) => onTextChange(event.target.value)}
            className="min-h-20 resize-y font-mono text-xs"
          />
          <span className="text-[11px]">
            Inpaint chỉ xử lý vùng không phải sfx và có source_text.
          </span>
        </label>

        <div className="grid gap-3 md:grid-cols-3">
          <JsonField
            field="bbox"
            value={region.bbox}
            draft={jsonDrafts[`${region.id}:bbox`]}
            error={jsonErrors[`${region.id}:bbox`]}
            onChange={onJsonChange}
          />
          <JsonField
            field="bubble_bbox"
            value={region.bubble_bbox}
            draft={jsonDrafts[`${region.id}:bubble_bbox`]}
            error={jsonErrors[`${region.id}:bubble_bbox`]}
            onChange={onJsonChange}
          />
          <JsonField
            field="text_boxes"
            value={region.text_boxes}
            draft={jsonDrafts[`${region.id}:text_boxes`]}
            error={jsonErrors[`${region.id}:text_boxes`]}
            onChange={onJsonChange}
          />
        </div>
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
        className={cn("min-h-16 resize-y font-mono text-[11px]", error ? "border-destructive" : "")}
      />
      {error ? <span className="text-[11px] text-destructive">{error}</span> : null}
    </label>
  );
}

function formatJson(value: unknown): string {
  if (value == null) return "";
  return JSON.stringify(value, null, 2);
}
