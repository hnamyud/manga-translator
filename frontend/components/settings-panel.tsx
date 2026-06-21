"use client";

import { useEffect, useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { getSettings, saveSettings, Settings } from "@/lib/api-client";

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

export function SettingsPanel() {
  const [settings, setSettings] = useState<Settings>(EMPTY_SETTINGS);

  useEffect(() => {
    getSettings()
      .then(setSettings)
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
    try {
      const saved = await saveSettings(settings);
      setSettings(saved);
      toast.success("Đã lưu cài đặt");
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    }
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Cài đặt</CardTitle>
      </CardHeader>
      <CardContent className="grid gap-4 lg:grid-cols-2">
        <div className="space-y-3">
          <h3 className="font-medium">Anthropic</h3>
          <Input
            type="password"
            placeholder="sk-ant-..."
            aria-label="Anthropic API key"
            value={settings.providers.anthropic?.api_key ?? ""}
            onChange={(event) => updateProvider("anthropic", "api_key", event.target.value)}
          />
          <Input
            aria-label="Anthropic default model"
            value={settings.providers.anthropic?.default_model ?? ""}
            onChange={(event) => updateProvider("anthropic", "default_model", event.target.value)}
          />
        </div>

        <div className="space-y-3">
          <h3 className="font-medium">Google</h3>
          <Input
            type="password"
            placeholder="AIza..."
            aria-label="Google API key"
            value={settings.providers.google?.api_key ?? ""}
            onChange={(event) => updateProvider("google", "api_key", event.target.value)}
          />
          <Input
            aria-label="Google default model"
            value={settings.providers.google?.default_model ?? ""}
            onChange={(event) => updateProvider("google", "default_model", event.target.value)}
          />
        </div>

        <div className="space-y-3">
          <h3 className="font-medium">OpenAI / Compatible</h3>
          <Input
            type="password"
            placeholder="sk-..."
            aria-label="OpenAI API key"
            value={settings.providers.openai?.api_key ?? ""}
            onChange={(event) => updateProvider("openai", "api_key", event.target.value)}
          />
          <Input
            aria-label="OpenAI default model"
            value={settings.providers.openai?.default_model ?? ""}
            onChange={(event) => updateProvider("openai", "default_model", event.target.value)}
          />
          <Input
            placeholder="https://api.openai.com/v1"
            aria-label="OpenAI base URL"
            value={settings.providers.openai?.base_url ?? ""}
            onChange={(event) => updateProvider("openai", "base_url", event.target.value)}
          />
        </div>

        <div className="space-y-3">
          <h3 className="font-medium">IOPaint</h3>
          <Input
            type="number"
            aria-label="IOPaint port"
            value={settings.iopaint_port}
            onChange={(event) =>
              setSettings((current) => ({
                ...current,
                iopaint_port: Number(event.target.value || 8081),
              }))
            }
          />
          <Button onClick={handleSave}>Lưu cài đặt</Button>
        </div>
      </CardContent>
    </Card>
  );
}
