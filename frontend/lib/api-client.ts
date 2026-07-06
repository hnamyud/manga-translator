export type Provider = "anthropic" | "google" | "openai";
export type Style = "scanlation" | "literal" | "casual" | "formal";
export type ExportFormat = "ZIP" | "CBZ";

export type Settings = {
  providers: Record<string, Record<string, string>>;
  iopaint_port: number;
  default_provider: Provider;
  default_style: Style;
};

export type BubbleTranslation = {
  id: number;
  text_jp: string;
  text_vi: string;
};

export type RegionType = "dialogue" | "ambient" | "sfx";

export type Region = {
  id: string | number;
  numeric_id?: number;
  type?: RegionType | string;
  source_text?: string;
  confidence?: number;
  bbox?: unknown;
  bubble_bbox?: unknown;
  text_boxes?: unknown;
  translations?: Record<string, string>;
  render?: Record<string, unknown>;
  [key: string]: unknown;
};

export type PageMetadata = {
  regions?: Region[];
  [key: string]: unknown;
};

export type PageArtifacts = {
  page_id: string;
  source_image_path: string | null;
  metadata_path: string | null;
  detect_debug_path: string | null;
  mask_debug_path: string | null;
  clean_image_path: string | null;
  final_image_path: string | null;
};

export type PageResult = {
  page: number;
  name: string;
  page_id?: string | null;
  source_image_path?: string | null;
  image_path?: string | null;
  bubbles: BubbleTranslation[];
  status: "pending" | "running" | "done" | "failed";
};

export type Stage = "ocr" | "inpaint" | "translate" | "render" | "idle";

export type JobEvent = {
  type: string;
  job_id: string;
  page?: number | null;
  total?: number | null;
  message: string;
  image_path?: string | null;
  progress: number;
  page_name?: string | null;
  page_id?: string | null;
  source_image_path?: string | null;
  bubbles?: BubbleTranslation[] | null;
  error?: string | null;
};

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const WS_BASE = API_BASE.replace(/^http/, "ws");

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });

  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API error ${res.status}: ${text}`);
  }

  return res.json() as Promise<T>;
}

export async function getSettings(): Promise<Settings> {
  return requestJson<Settings>("/api/settings");
}

export async function saveSettings(settings: Settings): Promise<Settings> {
  return requestJson<Settings>("/api/settings", {
    method: "PUT",
    body: JSON.stringify(settings),
  });
}

export async function startTranslateJob(input: {
  folder_path: string;
  provider: Provider;
  style: Style;
}, signal?: AbortSignal): Promise<{ job_id: string }> {
  return requestJson<{ job_id: string }>("/api/jobs/translate", {
    method: "POST",
    body: JSON.stringify(input),
    signal,
  });
}

export async function cancelJob(jobId: string, signal?: AbortSignal): Promise<{ cancelled: boolean }> {
  return requestJson<{ cancelled: boolean }>(`/api/jobs/${jobId}/cancel`, {
    method: "POST",
    signal,
  });
}

export async function checkBackendHealth(signal?: AbortSignal): Promise<boolean> {
  const res = await fetch(`${API_BASE}/api/health`, { signal });
  return res.ok;
}

export async function exportArchive(input: {
  folder_path: string;
  format: ExportFormat;
}): Promise<{ archive_path: string }> {
  return requestJson<{ archive_path: string }>("/api/export", {
    method: "POST",
    body: JSON.stringify(input),
  });
}

export async function getPageArtifacts(input: {
  folder_path: string;
  page_id: string;
}): Promise<PageArtifacts> {
  const params = new URLSearchParams(input);
  return requestJson<PageArtifacts>(`/api/pages/artifacts?${params.toString()}`);
}

export async function getPageMetadata(input: {
  folder_path: string;
  page_id: string;
}): Promise<PageMetadata> {
  const params = new URLSearchParams(input);
  return requestJson<PageMetadata>(`/api/pages/metadata?${params.toString()}`);
}

export async function savePageMetadata(input: {
  folder_path: string;
  page_id: string;
  metadata: PageMetadata;
}): Promise<PageMetadata> {
  return requestJson<PageMetadata>("/api/pages/metadata", {
    method: "PUT",
    body: JSON.stringify(input),
  });
}

export async function regeneratePage(input: {
  folder_path: string;
  page_id: string;
  target_lang: string;
  style: Style;
  provider: Provider;
  translate_missing: boolean;
}): Promise<{ artifacts: PageArtifacts; bubbles: BubbleTranslation[] }> {
  return requestJson<{ artifacts: PageArtifacts; bubbles: BubbleTranslation[] }>("/api/pages/regenerate", {
    method: "POST",
    body: JSON.stringify(input),
  });
}

export function imageUrl(path: string): string {
  return `${API_BASE}/api/files/image?path=${encodeURIComponent(path)}`;
}

export function downloadUrl(path: string): string {
  return `${API_BASE}/api/files/download?path=${encodeURIComponent(path)}`;
}

export function subscribeProgress(
  jobId: string,
  onUpdate: (event: JobEvent) => void,
  onError: (error: Event) => void,
  onParseError?: (err: unknown, raw: string) => void,
  onClose?: (event: CloseEvent) => void,
): () => void {
  const ws = new WebSocket(`${WS_BASE}/ws/progress/${jobId}`);
  ws.onmessage = (event) => {
    try {
      onUpdate(JSON.parse(event.data) as JobEvent);
    } catch (err) {
      onParseError?.(err, String(event.data));
    }
  };
  ws.onerror = onError;
  ws.onclose = onClose ?? null;
  return () => ws.close();
}
