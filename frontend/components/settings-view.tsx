"use client";

import { useEffect, useRef, useState } from "react";
import { BookOpenText, Monitor, Palette, Terminal, Type } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  fontPreviewUrl,
  getFonts,
  getSettings,
  FontRegistry,
  InpaintEngine,
  OcrEngine,
  Provider,
  saveSettings,
  Settings,
  Style,
  SUPPORTED_TARGET_LANGUAGES,
  TargetLanguage,
} from "@/lib/api-client";
import { useI18n } from "@/components/i18n-provider";
import type { UiLanguage } from "@/lib/i18n";

const EMPTY_SETTINGS: Settings = {
  providers: {
    anthropic: { api_key: "", default_model: "claude-sonnet-4-20250514" },
    google: { api_key: "", default_model: "gemini-2.0-flash" },
    openai: { api_key: "", default_model: "gpt-4o-mini", base_url: "" },
  },
  iopaint_port: 8081,
  ocr: { engine: "auto" },
  inpaint: { engine: "iopaint_lama" },
  rendering: {
    dialogue_font_id: "",
    narration_font_id: "",
    case_mode: "preserve",
    layout_engine_v2: false,
  },
  default_provider: "anthropic",
  default_style: "scanlation",
  default_target_language: "vi",
  ui_language: "vi",
  context: {
    scene_persona_enabled: true,
    rolling_state_enabled: true,
  },
  semantic_qa: {
    mode: "risk_only",
    fail_closed: true,
    sample_rate: 0.05,
  },
};

export function SettingsView() {
  const { locale, setLocale, t } = useI18n();
  const [settings, setSettings] = useState<Settings>(EMPTY_SETTINGS);
  const [original, setOriginal] = useState<Settings>(EMPTY_SETTINGS);
  const [saving, setSaving] = useState(false);
  const [fontRegistry, setFontRegistry] = useState<FontRegistry | null>(null);
  const [editingProvider, setEditingProvider] = useState<Provider>(EMPTY_SETTINGS.default_provider);
  const committedLocale = useRef<UiLanguage>(locale);
  const dirty = JSON.stringify(settings) !== JSON.stringify(original);

  useEffect(() => () => setLocale(committedLocale.current), [setLocale]);

  useEffect(() => {
    getSettings()
      .then((s) => {
        setSettings(s);
        setOriginal(s);
        setEditingProvider(s.default_provider);
        committedLocale.current = s.ui_language ?? "vi";
      })
      .catch((exc) => toast.error(exc instanceof Error ? exc.message : String(exc)));
    getFonts()
      .then(setFontRegistry)
      .catch((exc) => toast.error(exc instanceof Error ? exc.message : String(exc)));
  }, []);

  function updateProvider(provider: string, key: string, value: string) {
    setSettings((current) => ({
      ...current,
      providers: {
        ...current.providers,
        [provider]: {
          ...(current.providers[provider] ?? {}),
          [key]: value,
        },
      },
    }));
  }

  async function handleSave() {
    setSaving(true);
    try {
      const saved = await saveSettings(settings);
      setSettings(saved);
      setOriginal(saved);
      committedLocale.current = saved.ui_language ?? "vi";
      toast.success(t("settings.saved"));
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="flex h-full flex-1 flex-col bg-background text-foreground">
      <header className="flex h-14 items-center border-b border-border bg-card px-8">
        <div>
          <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-muted-foreground">
            {t("settings.system")}
          </p>
          <h1 className="text-base font-semibold tracking-tight text-foreground">
            {t("settings.title")}
          </h1>
        </div>
      </header>

      <div className="flex-1 overflow-y-auto">
        <div className="mx-auto flex max-w-3xl flex-col gap-6 px-8 py-8 pb-8">

          <Section icon={<BookOpenText className="size-5 text-foreground" aria-hidden="true" />} title={t("settings.translationModels")}>
            <div className="grid grid-cols-1 gap-x-8 gap-y-6 md:grid-cols-2">
              <Field label={t("settings.defaultProvider")}>
                <select
                  aria-label={t("settings.defaultProvider")}
                  value={settings.default_provider}
                  onChange={(event) =>
                    setSettings((current) => ({
                      ...current,
                      default_provider: event.target.value as Provider,
                    }))
                  }
                  className={fieldControlClass}
                >
                  <option value="anthropic">Anthropic</option>
                  <option value="google">Google</option>
                  <option value="openai">OpenAI / Compatible</option>
                </select>
              </Field>
              <Field label={t("settings.defaultStyle")}>
                <select
                  aria-label={t("settings.defaultStyle")}
                  value={settings.default_style}
                  onChange={(event) =>
                    setSettings((current) => ({
                      ...current,
                      default_style: event.target.value as Style,
                    }))
                  }
                  className={fieldControlClass}
                >
                  <option value="scanlation">scanlation</option>
                  <option value="literal">literal</option>
                  <option value="casual">casual</option>
                  <option value="formal">formal</option>
                </select>
              </Field>

              <Field label={t("settings.defaultTargetLanguage")}>
                <select
                  aria-label={t("settings.defaultTargetLanguage")}
                  value={settings.default_target_language ?? "vi"}
                  onChange={(event) =>
                    setSettings((current) => ({
                      ...current,
                      default_target_language: event.target.value as TargetLanguage,
                    }))
                  }
                  className={fieldControlClass}
                >
                  {SUPPORTED_TARGET_LANGUAGES.map((language) => (
                    <option key={language.code} value={language.code}>
                      {t(`language.${language.code}` as Parameters<typeof t>[0])}
                    </option>
                  ))}
                </select>
              </Field>

              <Field label={t("settings.providerConfig")}>
                <select
                  aria-label={t("settings.providerConfig")}
                  value={editingProvider}
                  onChange={(event) => setEditingProvider(event.target.value as Provider)}
                  className={fieldControlClass}
                >
                  <option value="anthropic">Anthropic</option>
                  <option value="google">Google</option>
                  <option value="openai">OpenAI / Compatible</option>
                </select>
              </Field>

              {editingProvider === "anthropic" ? (
                <div className="md:col-span-2">
                  <Field label="Anthropic API Key">
                    <Input
                      type="password"
                      placeholder="sk-ant-..."
                      aria-label="Anthropic API Key"
                      value={settings.providers.anthropic?.api_key ?? ""}
                      onChange={(event) => updateProvider("anthropic", "api_key", event.target.value)}
                    />
                  </Field>
                  <Field label="Anthropic Model">
                    <Input
                      aria-label="Anthropic default model"
                      value={settings.providers.anthropic?.default_model ?? ""}
                      onChange={(event) => updateProvider("anthropic", "default_model", event.target.value)}
                    />
                  </Field>
                </div>
              ) : null}

              {editingProvider === "google" ? (
                <div className="md:col-span-2">
                  <Field label="Google API Key">
                    <Input
                      type="password"
                      placeholder="AIza..."
                      aria-label="Google API Key"
                      value={settings.providers.google?.api_key ?? ""}
                      onChange={(event) => updateProvider("google", "api_key", event.target.value)}
                    />
                  </Field>
                  <Field label="Google Model">
                    <Input
                      aria-label="Google default model"
                      value={settings.providers.google?.default_model ?? ""}
                      onChange={(event) => updateProvider("google", "default_model", event.target.value)}
                    />
                  </Field>
                </div>
              ) : null}

              {editingProvider === "openai" ? (
                <div className="md:col-span-2">
                  <Field label="OpenAI / Compatible API Key">
                    <Input
                      type="password"
                      placeholder="sk-..."
                      aria-label="OpenAI API Key"
                      value={settings.providers.openai?.api_key ?? ""}
                      onChange={(event) => updateProvider("openai", "api_key", event.target.value)}
                    />
                  </Field>
                  <Field label="OpenAI Model">
                    <Input
                      aria-label="OpenAI default model"
                      value={settings.providers.openai?.default_model ?? ""}
                      onChange={(event) => updateProvider("openai", "default_model", event.target.value)}
                    />
                  </Field>
                  <Field label="OpenAI Base URL">
                    <Input
                      placeholder="https://api.openai.com/v1"
                      aria-label="OpenAI Base URL"
                      value={settings.providers.openai?.base_url ?? ""}
                      onChange={(event) => updateProvider("openai", "base_url", event.target.value)}
                    />
                  </Field>
                </div>
              ) : null}
            </div>
          </Section>

          <Section icon={<Palette className="size-5 text-foreground" aria-hidden="true" />} title={t("settings.translationStyle")}>
            <p className="text-xs text-muted-foreground">
              {t("settings.styleDescription", { path: "pipeline/translate.py" })}
            </p>
          </Section>

          <Section icon={<Type className="size-5 text-foreground" aria-hidden="true" />} title={t("settings.typographyLayout")}>
            <div className="grid grid-cols-1 gap-x-8 gap-y-6 md:grid-cols-2">
              <Field label={t("settings.dialogueFont")}>
                <select
                  aria-label={t("settings.dialogueFont")}
                  value={settings.rendering.dialogue_font_id}
                  onChange={(event) =>
                    setSettings((current) => ({
                      ...current,
                      rendering: { ...current.rendering, dialogue_font_id: event.target.value },
                    }))
                  }
                  className={fieldControlClass}
                >
                  {fontRegistry?.fonts
                    .filter((font) => font.roles.includes("dialogue"))
                    .map((font) => (
                      <option key={font.id} value={font.id}>
                        {font.family} · {font.style} ({font.origin})
                      </option>
                    ))}
                </select>
              </Field>

              <Field label={t("settings.narrationFont")}>
                <select
                  aria-label={t("settings.narrationFont")}
                  value={settings.rendering.narration_font_id}
                  onChange={(event) =>
                    setSettings((current) => ({
                      ...current,
                      rendering: { ...current.rendering, narration_font_id: event.target.value },
                    }))
                  }
                  className={fieldControlClass}
                >
                  {fontRegistry?.fonts
                    .filter((font) => font.roles.includes("narration"))
                    .map((font) => (
                      <option key={font.id} value={font.id}>
                        {font.family} · {font.style} ({font.origin})
                      </option>
                    ))}
                </select>
              </Field>

              <Field label={t("settings.letterCase")}>
                <select
                  aria-label={t("settings.letterCase")}
                  value={settings.rendering.case_mode}
                  onChange={(event) =>
                    setSettings((current) => ({
                      ...current,
                      rendering: {
                        ...current.rendering,
                        case_mode: event.target.value as Settings["rendering"]["case_mode"],
                      },
                    }))
                  }
                  className={fieldControlClass}
                >
                  <option value="preserve">{t("settings.casePreserve")}</option>
                  <option value="uppercase">{t("settings.caseUpper")}</option>
                  <option value="lowercase">{t("settings.caseLower")}</option>
                </select>
              </Field>

              <label className="flex items-center gap-3 self-end rounded-md border border-border bg-background px-3 py-2 text-sm shadow-xs">
                <input
                  type="checkbox"
                  checked={settings.rendering.layout_engine_v2}
                  onChange={(event) =>
                    setSettings((current) => ({
                      ...current,
                      rendering: { ...current.rendering, layout_engine_v2: event.target.checked },
                    }))
                  }
                  className="size-3.5 accent-[var(--chart-3)]"
                />
                {t("settings.enableLayoutV2")}
              </label>
            </div>

            {settings.rendering.dialogue_font_id ? (
              // eslint-disable-next-line @next/next/no-img-element
              <img
                src={fontPreviewUrl(settings.rendering.dialogue_font_id)}
                alt={t("settings.dialogueFontPreview")}
                className="w-full rounded-md border border-border bg-white shadow-[var(--shadow-panel)]"
              />
            ) : null}

            <p className="font-mono text-[10px] leading-relaxed text-muted-foreground">
              {t("settings.customFonts", {
                extensions: fontRegistry?.accepted_extensions.join(" / ") ?? ".ttf / .otf",
                directory: fontRegistry?.user_font_directory ?? "app-data/fonts",
              })}
            </p>
          </Section>

          <Section icon={<Terminal className="size-5 text-foreground" aria-hidden="true" />} title={t("settings.pipeline")}>
<Field label={t("settings.iopaintPort")}>
              <Input
                type="number"
                aria-label={t("settings.iopaintPort")}
                value={String(settings.iopaint_port)}
                onChange={(event) =>
                  setSettings((current) => ({
                    ...current,
                    iopaint_port: Math.max(1, Math.min(65535, Number(event.target.value) || 8081)),
                  }))
                }
              />
            </Field>
            <Field label={t("settings.ocrEngine")}>
              <select
                aria-label={t("settings.ocrEngine")}
                value={settings.ocr?.engine ?? "auto"}
                onChange={(event) =>
                  setSettings((current) => ({
                    ...current,
                    ocr: { ...current.ocr, engine: event.target.value as OcrEngine },
                  }))
                }
                className={fieldControlClass}
              >
                <option value="auto">{t("settings.ocrEngineAuto")}</option>
                <option value="easyocr">{t("settings.ocrEngineEasyocr")}</option>
                <option value="hayai">{t("settings.ocrEngineHayai")}</option>
              </select>
            </Field>
            <Field label={t("settings.inpaintEngine")}>
              <select
                aria-label={t("settings.inpaintEngine")}
                value={settings.inpaint?.engine ?? "iopaint_lama"}
                onChange={(event) =>
                  setSettings((current) => ({
                    ...current,
                    inpaint: { ...current.inpaint, engine: event.target.value as InpaintEngine },
                  }))
                }
                className={fieldControlClass}
              >
                <option value="iopaint_lama">{t("settings.inpaintEngineLama")}</option>
                <option value="aot">{t("settings.inpaintEngineAot")}</option>
              </select>
            </Field>
            <p className="font-mono text-[10px] uppercase tracking-widest text-muted-foreground">
              {t("settings.restartBackend")}
            </p>
            <div className="grid gap-3 border-t border-border pt-4 text-sm">
              <p className="font-medium text-foreground">{t("settings.contextV2")}</p>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={settings.context?.scene_persona_enabled ?? true}
                  onChange={(event) => setSettings((current) => ({
                    ...current,
                    context: { ...current.context, scene_persona_enabled: event.target.checked },
                  }))}
                />
                {t("settings.scenePersona")}
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={settings.context?.rolling_state_enabled ?? true}
                  disabled={!(settings.context?.scene_persona_enabled ?? true)}
                  onChange={(event) => setSettings((current) => ({
                    ...current,
                    context: { ...current.context, rolling_state_enabled: event.target.checked },
                  }))}
                />
                {t("settings.rollingState")}
              </label>
              <label className="grid gap-1">
                <span>{t("settings.qaMode")}</span>
                <select
                  value={settings.semantic_qa?.mode ?? "risk_only"}
                  onChange={(event) => setSettings((current) => ({
                    ...current,
                    semantic_qa: { ...current.semantic_qa, mode: event.target.value as "off" | "risk_only" | "all" },
                  }))}
                  className={fieldControlClass}
                >
                  <option value="off">{t("settings.qaOff")}</option>
                  <option value="risk_only">{t("settings.qaRisk")}</option>
                  <option value="all">{t("settings.qaAll")}</option>
                </select>
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={settings.semantic_qa?.fail_closed ?? true}
                  onChange={(event) => setSettings((current) => ({
                    ...current,
                    semantic_qa: { ...current.semantic_qa, fail_closed: event.target.checked },
                  }))}
                />
                {t("settings.qaFailClosed")}
              </label>
            </div>
          </Section>

          <Section icon={<Monitor className="size-5 text-foreground" aria-hidden="true" />} title={t("settings.application")}>
            <p className="text-xs text-muted-foreground">
              {t("settings.themeDescription")}
            </p>
            <Field label={t("settings.interfaceLanguage")}>
              <div className="flex w-fit rounded-md border border-input bg-background p-1" role="group" aria-label={t("settings.interfaceLanguage")}>
                {(["vi", "en"] as const).map((value) => (
                  <Button
                    key={value}
                    type="button"
                    size="sm"
                    variant={settings.ui_language === value ? "default" : "ghost"}
                    aria-pressed={settings.ui_language === value}
                    onClick={() => {
                      setSettings((current) => ({ ...current, ui_language: value }));
                      setLocale(value);
                    }}
                  >
                    {value === "vi" ? t("common.language.vietnamese") : t("common.language.english")}
                  </Button>
                ))}
              </div>
              <p className="text-xs text-muted-foreground">{t("settings.interfaceLanguageHint")}</p>
            </Field>
          </Section>

          <div className="sticky bottom-0 -mx-8 flex justify-end gap-3 border-t border-border bg-background/90 px-8 py-4 backdrop-blur-sm">
            <Button
              type="button"
              variant="outline"
              onClick={() => {
                setSettings(original);
                setEditingProvider(original.default_provider);
                setLocale(original.ui_language ?? "vi");
              }}
              disabled={saving || !dirty}
            >
              {t("common.cancel")}
            </Button>
            <Button type="button" variant="default" onClick={handleSave} disabled={saving || !dirty}>
              {saving ? t("common.saving") : t("common.saveChanges")}
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
}

const fieldControlClass =
  "h-9 w-full rounded-md border border-input bg-background px-2.5 text-sm text-foreground shadow-xs outline-none transition-[color,box-shadow] focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50 disabled:cursor-not-allowed disabled:opacity-50";

function Section({ icon, title, children }: { icon: React.ReactNode; title: string; children: React.ReactNode }) {
  return (
    <section className="flex flex-col gap-5 rounded-md border border-border bg-card p-5 shadow-[var(--shadow-panel)]">
      <div className="flex items-center gap-2.5 border-b border-border pb-3">
        <span className="flex size-8 items-center justify-center rounded-md bg-muted text-foreground">
          {icon}
        </span>
        <h2 className="text-sm font-semibold tracking-tight text-foreground">{title}</h2>
      </div>
      <div className="flex flex-col gap-4">{children}</div>
    </section>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-1.5">
      <label className="font-mono text-[10px] uppercase tracking-[0.12em] text-muted-foreground">
        {label}
      </label>
      {children}
    </div>
  );
}
