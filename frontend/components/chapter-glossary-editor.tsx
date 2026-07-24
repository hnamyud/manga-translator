"use client";

import { useEffect, useState } from "react";
import { toast } from "sonner";
import {
  ChapterContext,
  ChapterTerm,
  getChapterContext,
  saveChapterContext,
  SourceLanguage,
  SUPPORTED_TARGET_LANGUAGES,
  TargetLanguage,
} from "@/lib/api-client";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";

export function ChapterGlossaryEditor({
  folderPath,
  sourceLanguage,
  targetLanguage,
}: {
  folderPath: string;
  sourceLanguage: SourceLanguage;
  targetLanguage: TargetLanguage;
}) {
  const [context, setContext] = useState<ChapterContext | null>(null);
  const [registerDraft, setRegisterDraft] = useState("{}");
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    let cancelled = false;
    getChapterContext(folderPath, sourceLanguage, targetLanguage)
      .then((loaded) => {
        if (cancelled) return;
        setContext(loaded);
        setRegisterDraft(JSON.stringify(loaded.register ?? {}, null, 2));
      })
      .catch((exc) => {
        if (!cancelled) toast.error(exc instanceof Error ? exc.message : String(exc));
      });
    return () => {
      cancelled = true;
    };
  }, [folderPath, sourceLanguage, targetLanguage]);

  function updateTerms(
    field: "glossary" | "canonical_names",
    updater: (terms: ChapterTerm[]) => ChapterTerm[],
  ) {
    setContext((current) =>
      current ? { ...current, [field]: updater(current[field]) } : current,
    );
  }

  async function handleSave() {
    if (!context) return;
    let register: Record<string, string>;
    try {
      const parsed: unknown = JSON.parse(registerDraft);
      if (!parsed || Array.isArray(parsed) || typeof parsed !== "object") {
        throw new Error("register phải là JSON object");
      }
      register = Object.fromEntries(
        Object.entries(parsed as Record<string, unknown>).map(([key, value]) => [key, String(value)]),
      );
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : "Register JSON không hợp lệ");
      return;
    }
    setSaving(true);
    try {
      const saved = await saveChapterContext(
        folderPath,
        sourceLanguage,
        targetLanguage,
        {
          ...context,
          source_language: sourceLanguage,
          target_language: targetLanguage,
          register,
          locked_register: Object.keys(register),
        },
      );
      setContext(saved);
      setRegisterDraft(JSON.stringify(saved.register ?? {}, null, 2));
      toast.success("Đã lưu glossary toàn chapter");
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setSaving(false);
    }
  }

  return (
    <details className="border-b border-border bg-background/60">
      <summary className="cursor-pointer px-4 py-3 font-mono text-[11px] uppercase tracking-widest text-foreground">
        Chapter glossary {context ? `· v${context.glossary_version}` : "· đang tải"}
      </summary>
      {context ? (
        <div className="space-y-5 border-t border-border p-4">
          <TermTable
            title="Thuật ngữ"
            terms={context.glossary}
            targetPlaceholder={targetLanguageLabel(targetLanguage)}
            onChange={(updater) => updateTerms("glossary", updater)}
          />
          <TermTable
            title="Tên chuẩn"
            terms={context.canonical_names}
            targetPlaceholder={targetLanguageLabel(targetLanguage)}
            onChange={(updater) => updateTerms("canonical_names", updater)}
          />
          <label className="grid gap-2 text-xs text-muted-foreground">
            <span>Register (JSON)</span>
            <Textarea
              value={registerDraft}
              onChange={(event) => setRegisterDraft(event.target.value)}
              className="min-h-20 font-mono text-[11px]"
              spellCheck={false}
            />
          </label>
          <div className="flex items-center justify-between gap-3">
            <p className="text-[11px] text-muted-foreground">
              Mục đã khóa luôn thắng entity extraction tự động ở lần chạy sau.
            </p>
            <Button size="sm" onClick={() => void handleSave()} disabled={saving}>
              {saving ? "Đang lưu" : "Lưu glossary"}
            </Button>
          </div>
        </div>
      ) : null}
    </details>
  );
}

function TermTable({
  title,
  terms,
  targetPlaceholder,
  onChange,
}: {
  title: string;
  terms: ChapterTerm[];
  targetPlaceholder: string;
  onChange: (updater: (terms: ChapterTerm[]) => ChapterTerm[]) => void;
}) {
  return (
    <section className="space-y-2">
      <div className="flex items-center justify-between">
        <h3 className="font-mono text-[10px] uppercase tracking-widest text-muted-foreground">{title}</h3>
        <Button
          size="sm"
          variant="outline"
          onClick={() => onChange((current) => [...current, { source: "", target: "", locked: true }])}
        >
          Thêm
        </Button>
      </div>
      {terms.map((term, index) => (
        <div key={`${index}:${term.source}`} className="grid grid-cols-[1fr_1fr_auto_auto] gap-2">
          <Input
            aria-label={`${title} nguồn ${index + 1}`}
            value={term.source}
            placeholder="Source"
            onChange={(event) =>
              onChange((current) => current.map((item, itemIndex) =>
                itemIndex === index ? { ...item, source: event.target.value, locked: true } : item,
              ))
            }
          />
          <Input
            aria-label={`${title} đích ${index + 1}`}
            value={term.target}
            placeholder={targetPlaceholder}
            onChange={(event) =>
              onChange((current) => current.map((item, itemIndex) =>
                itemIndex === index ? { ...item, target: event.target.value, locked: true } : item,
              ))
            }
          />
          <label className="flex items-center gap-1 px-1 text-[11px] text-muted-foreground">
            <input
              type="checkbox"
              checked={term.locked}
              onChange={(event) =>
                onChange((current) => current.map((item, itemIndex) =>
                  itemIndex === index ? { ...item, locked: event.target.checked } : item,
                ))
              }
            />
            khóa
          </label>
          <Button size="sm" variant="ghost" onClick={() => onChange((current) => current.filter((_, itemIndex) => itemIndex !== index))}>
            Xóa
          </Button>
        </div>
      ))}
    </section>
  );
}

function targetLanguageLabel(targetLanguage: TargetLanguage): string {
  return SUPPORTED_TARGET_LANGUAGES.find((language) => language.code === targetLanguage)?.label
    ?? targetLanguage.toUpperCase();
}
