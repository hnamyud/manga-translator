"use client";

import { useEffect, useState } from "react";
import { BookOpenText, Monitor, Sparkles, Terminal } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { getSettings, Provider, saveSettings, Settings, Style } from "@/lib/api-client";

const EMPTY_SETTINGS: Settings = {
  providers: {
    anthropic: { api_key: "", default_model: "claude-sonnet-4-20250514" },
    google: { api_key: "", default_model: "gemini-2.0-flash" },
    openai: { api_key: "", default_model: "gpt-4o-mini", base_url: "" },
  },
  iopaint_port: 8081,
  default_provider: "anthropic",
  default_style: "scanlation",
};

export function SettingsView() {
  const [settings, setSettings] = useState<Settings>(EMPTY_SETTINGS);
  const [original, setOriginal] = useState<Settings>(EMPTY_SETTINGS);
  const [saving, setSaving] = useState(false);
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
      <header className="flex h-16 items-center border-b border-border bg-card px-8">
        <h1 className="font-mono text-sm uppercase tracking-tight text-foreground">
          MangaPipeline Settings
        </h1>
      </header>

      <div className="flex-1 overflow-y-auto">
        <div className="mx-auto flex max-w-3xl flex-col gap-12 px-8 py-10 pb-32">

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
                  className="rounded border border-border bg-background px-3 py-2 text-sm text-foreground"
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
                  className="rounded border border-border bg-background px-3 py-2 text-sm text-foreground"
                >
                  <option value="scanlation">scanlation</option>
                  <option value="literal">literal</option>
                  <option value="casual">casual</option>
                  <option value="formal">formal</option>
                </select>
              </Field>

              <Field label="Provider Config">
                <select
                  aria-label="Provider Config"
                  value={editingProvider}
                  onChange={(event) => setEditingProvider(event.target.value as Provider)}
                  className="rounded border border-border bg-background px-3 py-2 text-sm text-foreground"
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

          <Section icon={<Sparkles className="size-5 text-foreground" aria-hidden="true" />} title="Translation Style">
            <p className="text-xs text-muted-foreground">
              Các phong cách dịch được định nghĩa sẵn bởi pipeline. Bạn có thể chỉnh sửa style
              prompt trong <code className="rounded bg-muted px-1 py-0.5">pipeline/translate.py</code>.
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

          <div className="flex justify-end gap-4 border-t border-border pt-8">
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
              {saving ? "Đang lưu..." : "Lưu thay đổi"}
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
}

function Section({ icon, title, children }: { icon: React.ReactNode; title: string; children: React.ReactNode }) {
  return (
    <section className="flex flex-col gap-6">
      <div className="flex items-center gap-3 border-b border-border pb-2">
        {icon}
        <h2 className="font-mono text-sm uppercase tracking-tight text-foreground">{title}</h2>
      </div>
      <div className="flex flex-col gap-4">{children}</div>
    </section>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-1">
      <label className="font-mono text-[10px] uppercase tracking-widest text-muted-foreground">{label}</label>
      {children}
    </div>
  );
}
