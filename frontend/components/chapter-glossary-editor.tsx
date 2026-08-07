"use client";

import { useEffect, useState } from "react";
import { toast } from "sonner";
import {
  ChapterContext,
  ChapterTerm,
  PersonaCard,
  SceneContext,
  getChapterContext,
  saveChapterContext,
  SourceLanguage,
  TargetLanguage,
} from "@/lib/api-client";
import { useI18n } from "@/components/i18n-provider";
import { languageLabel } from "@/lib/i18n";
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
  const { locale, t } = useI18n();
  const [context, setContext] = useState<ChapterContext | null>(null);
  const [activeTab, setActiveTab] = useState<"lexicon" | "persona" | "scenes" | "drift">("lexicon");
  const [personaDefaultsDraft, setPersonaDefaultsDraft] = useState("{}");
  const [personaCardsDraft, setPersonaCardsDraft] = useState("[]");
  const [scenesDraft, setScenesDraft] = useState("[]");
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    let cancelled = false;
    getChapterContext(folderPath, sourceLanguage, targetLanguage)
      .then((loaded) => {
        if (cancelled) return;
        setContext(loaded);
        setPersonaDefaultsDraft(JSON.stringify(loaded.persona_defaults ?? {}, null, 2));
        setPersonaCardsDraft(JSON.stringify(loaded.persona_cards ?? [], null, 2));
        setScenesDraft(JSON.stringify(loaded.scenes ?? [], null, 2));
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
    let personaDefaults: Record<string, string>;
    let personaCards: PersonaCard[];
    let scenes: SceneContext[];
    try {
      const parsedDefaults: unknown = JSON.parse(personaDefaultsDraft);
      const parsedCards: unknown = JSON.parse(personaCardsDraft);
      const parsedScenes: unknown = JSON.parse(scenesDraft);
      if (!parsedDefaults || Array.isArray(parsedDefaults) || typeof parsedDefaults !== "object") {
        throw new Error(t("glossary.invalidRegisterObject"));
      }
      if (!Array.isArray(parsedCards) || !Array.isArray(parsedScenes)) {
        throw new Error(t("glossary.invalidRegister"));
      }
      personaDefaults = Object.fromEntries(
        Object.entries(parsedDefaults as Record<string, unknown>).map(([key, value]) => [key, String(value)]),
      );
      personaCards = parsedCards as PersonaCard[];
      scenes = parsedScenes as SceneContext[];
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : t("glossary.invalidRegister"));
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
          persona_defaults: personaDefaults,
          persona_cards: personaCards,
          scenes,
        },
        context.context_hash,
      );
      setContext(saved);
      setPersonaDefaultsDraft(JSON.stringify(saved.persona_defaults ?? {}, null, 2));
      setPersonaCardsDraft(JSON.stringify(saved.persona_cards ?? [], null, 2));
      setScenesDraft(JSON.stringify(saved.scenes ?? [], null, 2));
      toast.success(t("glossary.saved"));
    } catch (exc) {
      const message = exc instanceof Error ? exc.message : String(exc);
      toast.error(message.includes("409") ? t("glossary.contextChanged") : message);
    } finally {
      setSaving(false);
    }
  }

  return (
    <details className="border-b border-border bg-background/60">
      <summary className="cursor-pointer px-4 py-3 font-mono text-[11px] uppercase tracking-widest text-foreground">
        {t("glossary.title")} {context ? `· v${context.glossary_version}` : `· ${t("glossary.loading")}`}
      </summary>
      {context ? (
        <div className="space-y-5 border-t border-border p-4">
          <div className="flex flex-wrap gap-1" role="tablist">
            {(["lexicon", "persona", "scenes", "drift"] as const).map((tab) => (
              <Button key={tab} type="button" size="sm" variant={activeTab === tab ? "default" : "outline"} onClick={() => setActiveTab(tab)}>
                {t(`glossary.${tab}` as Parameters<typeof t>[0])}
              </Button>
            ))}
          </div>
          {activeTab === "lexicon" ? <>
            <TermTable title={t("glossary.terms")} terms={context.glossary} targetPlaceholder={languageLabel(locale, targetLanguage)} onChange={(updater) => updateTerms("glossary", updater)} />
            <TermTable title={t("glossary.canonicalNames")} terms={context.canonical_names} targetPlaceholder={languageLabel(locale, targetLanguage)} onChange={(updater) => updateTerms("canonical_names", updater)} />
          </> : null}
          {activeTab === "persona" ? <>
            <JsonField label={t("glossary.personaDefaults")} value={personaDefaultsDraft} onChange={setPersonaDefaultsDraft} />
            <JsonField label={t("glossary.personaCards")} value={personaCardsDraft} onChange={setPersonaCardsDraft} />
          </> : null}
          {activeTab === "scenes" ? <JsonField label={t("glossary.scenesData")} value={scenesDraft} onChange={setScenesDraft} /> : null}
          {activeTab === "drift" ? <DriftPanel context={context} onChange={setContext} emptyLabel={t("glossary.driftNone")} /> : null}
          <div className="flex items-center justify-between gap-3">
            <p className="text-[11px] text-muted-foreground">
              {t("glossary.lockedHint")}
            </p>
            <Button size="sm" onClick={() => void handleSave()} disabled={saving}>
              {saving ? t("glossary.saving") : t("glossary.save")}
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
  const { t } = useI18n();
  return (
    <section className="space-y-2">
      <div className="flex items-center justify-between">
        <h3 className="font-mono text-[10px] uppercase tracking-widest text-muted-foreground">{title}</h3>
        <Button
          size="sm"
          variant="outline"
          onClick={() => onChange((current) => [...current, { source: "", target: "", locked: true }])}
        >
          {t("glossary.add")}
        </Button>
      </div>
      {terms.map((term, index) => (
        <div key={`${index}:${term.source}`} className="grid grid-cols-[1fr_1fr_auto_auto] gap-2">
          <Input
            aria-label={t("glossary.sourceAria", { title, index: index + 1 })}
            value={term.source}
            placeholder="Source"
            onChange={(event) =>
              onChange((current) => current.map((item, itemIndex) =>
                itemIndex === index ? { ...item, source: event.target.value, locked: true } : item,
              ))
            }
          />
          <Input
            aria-label={t("glossary.targetAria", { title, index: index + 1 })}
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
            {t("glossary.locked")}
          </label>
          <Button size="sm" variant="ghost" onClick={() => onChange((current) => current.filter((_, itemIndex) => itemIndex !== index))}>
            {t("glossary.delete")}
          </Button>
        </div>
      ))}
    </section>
  );
}

function JsonField({ label, value, onChange }: { label: string; value: string; onChange: (value: string) => void }) {
  return (
    <label className="grid gap-2 text-xs text-muted-foreground">
      <span>{label}</span>
      <Textarea value={value} onChange={(event) => onChange(event.target.value)} className="min-h-32 font-mono text-[11px]" spellCheck={false} />
    </label>
  );
}

function DriftPanel({ context, onChange, emptyLabel }: { context: ChapterContext; onChange: (value: ChapterContext | null) => void; emptyLabel: string }) {
  const pending = (context.term_drift ?? []).filter((entry) => entry.status === "pending");
  if (!pending.length) return <p className="text-xs text-muted-foreground">{emptyLabel}</p>;
  return (
    <div className="space-y-3">
      {pending.map((entry) => (
        <div key={entry.id} className="rounded border border-border p-3 text-xs">
          <p className="font-medium text-foreground">{entry.source} → {entry.target}</p>
          <p className="mt-1 text-muted-foreground">{entry.reason} · {(entry.similarity * 100).toFixed(0)}% · {entry.conflicts_with.join(", ")}</p>
          <div className="mt-2 flex flex-wrap gap-1">
            {(["merge_alias", "keep_separate", "replace", "rejected"] as const).map((status) => (
              <Button key={status} type="button" size="sm" variant="outline" onClick={() => onChange({
                ...context,
                term_drift: (context.term_drift ?? []).map((candidate) => candidate.id === entry.id ? { ...candidate, status } : candidate),
              })}>{status.replace("_", " ")}</Button>
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}
