"use client";

import { useEffect, useState } from "react";
import { BookOpenText, Monitor, Palette, Terminal, Type } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  fontPreviewUrl,
  getFonts,
  getSettings,
  FontRegistry,
  Provider,
  saveSettings,
  Settings,
  Style,
  SUPPORTED_TARGET_LANGUAGES,
  TargetLanguage,
} from "@/lib/api-client";

const EMPTY_SETTINGS: Settings = {
  providers: {
    anthropic: { api_key: "", default_model: "claude-sonnet-4-20250514" },
    google: { api_key: "", default_model: "gemini-2.0-flash" },
    openai: { api_key: "", default_model: "gpt-4o-mini", base_url: "" },
  },
  iopaint_port: 8081,
  rendering: {
    dialogue_font_id: "",
    narration_font_id: "",
    case_mode: "preserve",
    layout_engine_v2: false,
  },
  default_provider: "anthropic",
  default_style: "scanlation",
  default_target_language: "vi",
};

export function SettingsView() {
  const [settings, setSettings] = useState<Settings>(EMPTY_SETTINGS);
  const [original, setOriginal] = useState<Settings>(EMPTY_SETTINGS);
  const [saving, setSaving] = useState(false);
  const [fontRegistry, setFontRegistry] = useState<FontRegistry | null>(null);
  const [editingProvider, setEditingProvider] = useState<Provider>(EMPTY_SETTINGS.default_provider);
  const dirty = JSON.stringify(settings) !== JSON.stringify(original);

  useEffect(() => {
    getSettings()
      .then((s) => {
        setSettings(s);
        setOriginal(s);
        setEditingProvider(s.default_provider);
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
      toast.success("Đã lưu cài đặt");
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
            Hệ thống
          </p>
          <h1 className="text-base font-semibold tracking-tight text-foreground">
            Cài đặt
          </h1>
        </div>
      </header>

      <div className="flex-1 overflow-y-auto">
        <div className="mx-auto flex max-w-3xl flex-col gap-6 px-8 py-8 pb-8">

          <Section icon={<BookOpenText className="size-5 text-foreground" aria-hidden="true" />} title="Translation Models">
            <div className="grid grid-cols-1 gap-x-8 gap-y-6 md:grid-cols-2">
              <Field label="Default Provider">
                <select
                  aria-label="Default Provider"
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
              <Field label="Default Style">
                <select
                  aria-label="Default Style"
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

              <Field label="Default Target Language">
                <select
                  aria-label="Default Target Language"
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
                      {language.label}
                    </option>
                  ))}
                </select>
              </Field>

              <Field label="Provider Config">
                <select
                  aria-label="Provider Config"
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

          <Section icon={<Palette className="size-5 text-foreground" aria-hidden="true" />} title="Translation Style">
            <p className="text-xs text-muted-foreground">
              Các phong cách dịch được định nghĩa sẵn bởi pipeline. Bạn có thể chỉnh sửa style
              prompt trong <code className="rounded bg-muted px-1 py-0.5">pipeline/translate.py</code>.
            </p>
          </Section>

          <Section icon={<Type className="size-5 text-foreground" aria-hidden="true" />} title="Typography & Layout">
            <div className="grid grid-cols-1 gap-x-8 gap-y-6 md:grid-cols-2">
              <Field label="Dialogue font">
                <select
                  aria-label="Dialogue font"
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

              <Field label="Narration font">
                <select
                  aria-label="Narration font"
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

              <Field label="Letter case">
                <select
                  aria-label="Letter case"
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
                  <option value="preserve">Giữ nguyên</option>
                  <option value="uppercase">IN HOA</option>
                  <option value="lowercase">chữ thường</option>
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
                Bật layout engine v2
              </label>
            </div>

            {settings.rendering.dialogue_font_id ? (
              // eslint-disable-next-line @next/next/no-img-element
              <img
                src={fontPreviewUrl(settings.rendering.dialogue_font_id)}
                alt="Xem trước font thoại"
                className="w-full rounded-md border border-border bg-white shadow-[var(--shadow-panel)]"
              />
            ) : null}

            <p className="font-mono text-[10px] leading-relaxed text-muted-foreground">
              Font riêng: chép file {fontRegistry?.accepted_extensions.join(" / ") ?? ".ttf / .otf"} vào{" "}
              <span className="break-all text-foreground">{fontRegistry?.user_font_directory ?? "app-data/fonts"}</span>.
              Font Yuki được dùng local-only; bản build chỉ đóng gói font có license hợp lệ.
            </p>
          </Section>

          <Section icon={<Terminal className="size-5 text-foreground" aria-hidden="true" />} title="Pipeline">
            <Field label="IOPaint port">
              <Input
                type="number"
                aria-label="IOPaint port"
                value={String(settings.iopaint_port)}
                onChange={(event) =>
                  setSettings((current) => ({
                    ...current,
                    iopaint_port: Math.max(1, Math.min(65535, Number(event.target.value) || 8081)),
                  }))
                }
              />
            </Field>
            <p className="font-mono text-[10px] uppercase tracking-widest text-muted-foreground">
              Restart backend sau khi đổi port.
            </p>
          </Section>

          <Section icon={<Monitor className="size-5 text-foreground" aria-hidden="true" />} title="Application">
            <p className="text-xs text-muted-foreground">
              Theme: dùng toggle <span className="text-foreground">Light / Dark</span> trên top bar để đổi giao diện.
            </p>
          </Section>

          <div className="sticky bottom-0 -mx-8 flex justify-end gap-3 border-t border-border bg-background/90 px-8 py-4 backdrop-blur-sm">
            <Button
              type="button"
              variant="outline"
              onClick={() => {
                setSettings(original);
                setEditingProvider(original.default_provider);
              }}
              disabled={saving || !dirty}
            >
              Hủy thay đổi
            </Button>
            <Button type="button" variant="default" onClick={handleSave} disabled={saving || !dirty}>
              {saving ? "Đang lưu…" : "Lưu thay đổi"}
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
