export type Provider = "anthropic" | "google" | "openai";
export type Style = "scanlation" | "literal" | "casual" | "formal";
export type ExportFormat = "ZIP" | "CBZ" | "PDF";
export type ExportImageFormat = "png" | "webp" | "jpeg";
export type SourceLanguage = "ja" | "en" | "ko" | "zh";
export type TargetLanguage = "vi" | "en" | "es" | "fr" | "de" | "pt" | "id" | "it";
export type ReadingDirection = "rtl" | "ltr";
export type UiLanguage = "vi" | "en";

export type ProjectSummary = {
  id: string;
  name: string;
  folder_path: string;
  source_available: boolean;
  page_count: number;
  phase_a_status: string;
  last_opened_at: string | null;
  warning: string | null;
};

export type OcrEngine = "auto" | "easyocr" | "hayai";
export type InpaintEngine = "iopaint_lama" | "aot";

export type OcrSettings = {
  engine?: OcrEngine;
};

export type InpaintSettings = {
  engine?: InpaintEngine;
};

export type TargetLanguageOption = {
  code: TargetLanguage;
  label: string;
  prompt_name: string;
  font_support: {
    dialogue: boolean;
    narration: boolean;
    ready: boolean;
    dialogue_font_id?: string | null;
    narration_font_id?: string | null;
  };
};

export type TargetLanguageRegistry = {
  target_languages: TargetLanguageOption[];
  default_target_language: TargetLanguage;
};

export const SUPPORTED_TARGET_LANGUAGES: readonly TargetLanguageOption[] = [
  { code: "vi", label: "Tiếng Việt", prompt_name: "Vietnamese", font_support: { dialogue: true, narration: true, ready: true } },
  { code: "en", label: "Tiếng Anh", prompt_name: "English", font_support: { dialogue: true, narration: true, ready: true } },
  { code: "es", label: "Tiếng Tây Ban Nha", prompt_name: "Spanish", font_support: { dialogue: true, narration: true, ready: true } },
  { code: "fr", label: "Tiếng Pháp", prompt_name: "French", font_support: { dialogue: true, narration: true, ready: true } },
  { code: "de", label: "Tiếng Đức", prompt_name: "German", font_support: { dialogue: true, narration: true, ready: true } },
  { code: "pt", label: "Tiếng Bồ Đào Nha", prompt_name: "Portuguese", font_support: { dialogue: true, narration: true, ready: true } },
  { code: "id", label: "Tiếng Indonesia", prompt_name: "Indonesian", font_support: { dialogue: true, narration: true, ready: true } },
  { code: "it", label: "Tiếng Ý", prompt_name: "Italian", font_support: { dialogue: true, narration: true, ready: true } },
] as const;

export const LEGACY_TARGET_LANGUAGE_REGISTRY: TargetLanguageRegistry = {
  target_languages: [SUPPORTED_TARGET_LANGUAGES[0]],
  default_target_language: "vi",
};

export function isTargetLanguage(value: unknown): value is TargetLanguage {
  return SUPPORTED_TARGET_LANGUAGES.some((language) => language.code === value);
}

export type Settings = {
  providers: Record<string, Record<string, string>>;
  iopaint_port: number;
  rendering: {
    dialogue_font_id: string;
    narration_font_id: string;
    case_mode: "preserve" | "uppercase" | "lowercase";
    layout_engine_v2: boolean;
    min_font_ratio?: number;
    max_font_ratio?: number;
    target_height_occupancy?: number;
  };
  ocr?: OcrSettings;
  inpaint?: InpaintSettings;
  text_detection?: Record<string, unknown>;
  default_provider: Provider;
  default_style: Style;
  default_target_language?: TargetLanguage;
  ui_language?: UiLanguage;
  context?: {
    scene_persona_enabled?: boolean;
    rolling_state_enabled?: boolean;
  };
  semantic_qa?: {
    mode?: "off" | "risk_only" | "all";
    fail_closed?: boolean;
    sample_rate?: number;
  };
};

export type FontProfile = {
  id: string;
  path: string;
  origin: "bundled" | "user" | "development";
  sha256: string;
  family: string;
  style: string;
  roles: string[];
  vietnamese_supported: boolean;
  punctuation_supported: boolean;
  supported_target_languages?: string[];
  uppercase_only: boolean;
  distributable: boolean;
  license_id: string;
};

export type FontRegistry = {
  fonts: FontProfile[];
  recommended_dialogue_font_id: string | null;
  recommended_narration_font_id: string | null;
  accepted_extensions: string[];
  user_font_directory: string;
};

export type FontMatch = {
  current_font_id: string | null;
  missing_glyphs: string[];
  fonts: FontProfile[];
  recommended_font_id: string | null;
};

export type ChapterTerm = {
  source: string;
  target: string;
  locked: boolean;
};

export type ChapterContext = {
  schema_version: number;
  source_language: string;
  target_language: string;
  glossary_version: number;
  glossary: ChapterTerm[];
  canonical_names: ChapterTerm[];
  register: Record<string, string>;
  locked_register: string[];
  persona_defaults?: Record<string, string>;
  persona_cards?: PersonaCard[];
  scenes?: SceneContext[];
  rolling_checkpoints?: Record<string, RollingCheckpoint>;
  term_drift?: TermDrift[];
  persona_version?: number;
  scene_version?: number;
  rolling_state_version?: number;
  context_hash?: string;
};

export type PersonaRelationship = {
  id: string;
  listener_id: string | null;
  from_scene_order: number;
  to_scene_order: number | null;
  self_reference: string;
  address_term: string;
  politeness: string;
  tone: string;
  confidence: number;
  locked: boolean;
};

export type PersonaCard = {
  id: string;
  canonical_name: string;
  aliases: string[];
  default_voice: Record<string, string>;
  locked: boolean;
  legacy_review?: boolean;
  relationships: PersonaRelationship[];
};

export type SceneContext = {
  id: string;
  order: number;
  region_ids: string[];
  participants: string[];
  attributions: Array<{ region_id: string; speaker_id: string; listener_id: string | null; confidence: number; locked: boolean }>;
  summary: string;
  locked: boolean;
};

export type RollingCheckpoint = {
  scene_id: string;
  summary: string;
  participants: string[];
  active_speaker: string;
  mood: string;
  open_references: string[];
  stale: boolean;
};

export type TermDrift = {
  id: string;
  kind: "glossary" | "canonical_names" | string;
  source: string;
  target: string;
  conflicts_with: string[];
  similarity: number;
  reason: string;
  status: "pending" | "merge_alias" | "keep_separate" | "replace" | "rejected";
};

export type BubbleTranslation = {
  id: number;
  source_text?: string;
  translated_text?: string;
  source_language?: string;
  target_language?: string;
  /** Legacy compatibility alias. */
  text_jp?: string;
  /** Legacy compatibility alias for Vietnamese jobs. */
  text_vi?: string;
};

export function bubbleSourceText(bubble: BubbleTranslation): string {
  return String(bubble.source_text ?? bubble.text_jp ?? "");
}

export function bubbleTranslatedText(
  bubble: BubbleTranslation,
  targetLanguage: TargetLanguage,
): string {
  if (bubble.translated_text != null) {
    if (!bubble.target_language || bubble.target_language === targetLanguage) {
      return String(bubble.translated_text);
    }
  }
  return targetLanguage === "vi" ? String(bubble.text_vi ?? "") : "";
}

export type RegionType = "dialogue" | "ambient" | "sfx";

export type Region = {
  id: string | number;
  numeric_id?: number;
  type?: RegionType | string;
  processing_state?: "ready" | "review";
  review_reasons?: string[];
  source_text?: string;
  confidence?: number;
  bbox?: unknown;
  polygon?: unknown;
  render_polygon?: unknown;
  bubble_bbox?: unknown;
  text_boxes?: unknown;
  translations?: Record<string, string>;
  translation_diagnostics?: Record<string, RegionTranslationDiagnostics>;
  render?: Record<string, unknown>;
  [key: string]: unknown;
};

export type RegionTranslationDiagnostics = {
  status?: string;
  stage?: string;
  attempts?: number;
  cache_hit?: boolean;
  errors?: string[];
  provider?: string;
  model?: string;
  [key: string]: unknown;
};

export type PageMetadata = {
  regions?: Region[];
  [key: string]: unknown;
};

export type PageArtifacts = {
  page_id: string;
  target_language?: string;
  source_image_path: string | null;
  metadata_path: string | null;
  detect_debug_path: string | null;
  bubble_mask_debug_path: string | null;
  mask_debug_path: string | null;
  clean_image_path: string | null;
  final_image_path: string | null;
};

export type ProcessingSummary = {
  rendered_count?: number;
  preserved_count?: number;
  review_count?: number;
  warnings?: string[];
  warning_descriptors?: LocalizedMessage[];
};

export type LocalizedMessage = {
  key: string;
  params: Record<string, string | number | boolean>;
};

export type PageDiagnosticCounts = {
  total: number;
  eligible: number;
  translated: number;
  rendered: number;
  preserved: number;
  review: number;
  sfx_excluded: number;
  translation_invalid: number;
  render_eligible?: number;
  translated_unrendered?: number;
};

export type PageDiagnostics = {
  schema_version: number;
  page_id: string;
  target_language: string;
  quality: "ok" | "partial" | "review" | "preserved" | string;
  counts: PageDiagnosticCounts;
  skip_reason_counts: Record<string, number>;
  review_reason_counts: Record<string, number>;
  validation: {
    status: string;
    attempts: number;
    cache_hit: boolean;
    error_codes: string[] | Record<string, number>;
    affected_region_ids: string[];
  };
};

export type RegeneratePageResult = ProcessingSummary & {
  artifacts: PageArtifacts;
  bubbles: BubbleTranslation[];
  diagnostics?: PageDiagnostics | null;
  target_language?: string;
};

export type RedetectPageResult = {
  artifacts: PageArtifacts;
  metadata: PageMetadata;
  bubbles: BubbleTranslation[];
  backup_path: string | null;
  ready_count: number;
  review_count: number;
  preserved_count: number;
  warnings: string[];
  target_language?: string;
};

export type PageResult = {
  page: number;
  name: string;
  page_id?: string | null;
  source_image_path?: string | null;
  image_path?: string | null;
  preview_kind?: "rendered" | "clean";
  preview_revision?: string | null;
  bubbles: BubbleTranslation[];
  status: "pending" | "running" | "done" | "failed";
  diagnostics?: PageDiagnostics | null;
  target_language?: TargetLanguage | string | null;
};

export type Stage = "ocr" | "inpaint" | "translate" | "render" | "idle";
export type JobKind = "ocr" | "translate";
export type ChapterState = "none" | "running" | "partial" | "complete";

export type PhaseAChapter = {
  state: ChapterState;
  pages: PageResult[];
  input_total: number;
  completed_inputs: number;
  backup_path: string | null;
  warning?: string | null;
};

export type JobEvent = {
  type: string;
  job_id: string;
  page?: number | null;
  total?: number | null;
  message: string;
  message_descriptor?: LocalizedMessage | null;
  image_path?: string | null;
  progress: number;
  page_name?: string | null;
  page_id?: string | null;
  source_image_path?: string | null;
  bubbles?: BubbleTranslation[] | null;
  error?: string | null;
  error_descriptor?: LocalizedMessage | null;
  diagnostics?: PageDiagnostics | null;
  target_language?: TargetLanguage | string | null;
  job_kind?: JobKind | null;
  chapter_state?: ChapterState | null;
  backup_path?: string | null;
};

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";
const WS_BASE = API_BASE.replace(/^http/, "ws");

export class ApiError extends Error {
  constructor(
    message: string,
    public readonly status: number,
    public readonly detail: unknown,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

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
    let detail: unknown = text;
    try {
      const parsed = JSON.parse(text) as { detail?: unknown };
      detail = parsed.detail ?? parsed;
    } catch {
      // Preserve non-JSON server failures verbatim.
    }
    const description = typeof detail === "string" ? detail : JSON.stringify(detail);
    throw new ApiError(`API error ${res.status}: ${description}`, res.status, detail);
  }

  return res.json() as Promise<T>;
}

export async function getSettings(fast = false): Promise<Settings> {
  return requestJson<Settings>(fast ? "/api/settings?fast=true" : "/api/settings");
}

export async function pickMangaFolder(currentPath?: string): Promise<string | null> {
  const result = await requestJson<{ path: string | null }>("/api/system/pick-folder", {
    method: "POST",
    headers: { "X-Manga-UI": "1" },
    body: JSON.stringify({ current_path: currentPath || null }),
  });
  return result.path;
}

export async function getProjects(): Promise<ProjectSummary[]> {
  const result = await requestJson<{ projects: ProjectSummary[] }>("/api/projects");
  return result.projects;
}

export async function openProject(folderPath: string): Promise<ProjectSummary> {
  return requestJson<ProjectSummary>("/api/projects/open", {
    method: "POST",
    body: JSON.stringify({ folder_path: folderPath }),
  });
}

export async function deleteProject(projectId: string): Promise<void> {
  await requestJson<{ deleted: string }>(`/api/projects/${encodeURIComponent(projectId)}`, {
    method: "DELETE",
  });
}

export async function getTargetLanguages(): Promise<TargetLanguageRegistry> {
  return requestJson<TargetLanguageRegistry>("/api/languages");
}

export async function saveSettings(settings: Settings): Promise<Settings> {
  return requestJson<Settings>("/api/settings", {
    method: "PUT",
    body: JSON.stringify(settings),
  });
}

export async function saveDefaultTargetLanguage(
  targetLanguage: TargetLanguage,
): Promise<Settings> {
  return requestJson<Settings>("/api/settings/default-target-language", {
    method: "PATCH",
    body: JSON.stringify({ target_lang: targetLanguage }),
  });
}

export async function startTranslateJob(input: {
  folder_path: string;
  provider: Provider;
  style: Style;
  source_lang?: SourceLanguage;
  target_lang?: TargetLanguage;
  reading_direction?: ReadingDirection;
  ignore_review_warnings?: boolean;
  focus_region_ids?: string[];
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
  target_lang?: TargetLanguage;
  image_format?: ExportImageFormat;
  image_quality?: number;
}): Promise<{ archive_path: string } & ProcessingSummary> {
  return requestJson<{ archive_path: string } & ProcessingSummary>("/api/export", {
    method: "POST",
    body: JSON.stringify(input),
  });
}

export async function getPageArtifacts(input: {
  folder_path: string;
  page_id: string;
  target_lang?: TargetLanguage;
}): Promise<PageArtifacts> {
  const params = new URLSearchParams({
    folder_path: input.folder_path,
    page_id: input.page_id,
  });
  if (input.target_lang) params.set("target_lang", input.target_lang);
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
  source_lang?: SourceLanguage;
  target_lang: TargetLanguage;
  style: Style;
  provider: Provider;
  translate_missing: boolean;
  review_override_region_ids?: string[];
  focus_region_ids?: string[];
}): Promise<RegeneratePageResult> {
  return requestJson<RegeneratePageResult>("/api/pages/regenerate", {
    method: "POST",
    body: JSON.stringify(input),
  });
}

export async function getFonts(): Promise<FontRegistry> {
  return requestJson<FontRegistry>("/api/fonts");
}

export async function matchFont(input: {
  text: string;
  role: "dialogue" | "narration";
  current_font_id?: string;
}): Promise<FontMatch> {
  return requestJson<FontMatch>("/api/fonts/match", {
    method: "POST",
    body: JSON.stringify(input),
  });
}

export async function startOcrJob(input: {
  folder_path: string;
  source_lang: SourceLanguage;
  reading_direction: ReadingDirection;
  target_lang: TargetLanguage;
  ignore_review_warnings?: boolean;
  replace_existing?: boolean;
  focus_region_ids?: string[];
}, signal?: AbortSignal): Promise<{ job_id: string }> {
  return requestJson<{ job_id: string }>("/api/jobs/ocr", {
    method: "POST",
    body: JSON.stringify(input),
    signal,
  });
}

export async function getPhaseAChapter(input: {
  folder_path: string;
  target_lang: TargetLanguage;
}): Promise<PhaseAChapter> {
  const params = new URLSearchParams(input);
  return requestJson<PhaseAChapter>(`/api/chapters/phase-a?${params.toString()}`);
}

export function fontPreviewUrl(fontId: string): string {
  return `${API_BASE}/api/fonts/${encodeURIComponent(fontId)}/preview`;
}

export async function getChapterContext(
  folderPath: string,
  sourceLang: SourceLanguage,
  targetLang: TargetLanguage,
): Promise<ChapterContext> {
  const params = new URLSearchParams({
    folder_path: folderPath,
    source_lang: sourceLang,
    target_lang: targetLang,
  });
  return requestJson<ChapterContext>(`/api/chapters/context?${params.toString()}`);
}

export async function saveChapterContext(
  folderPath: string,
  sourceLang: SourceLanguage,
  targetLang: TargetLanguage,
  context: ChapterContext,
  baseContextHash?: string,
): Promise<ChapterContext> {
  return requestJson<ChapterContext>("/api/chapters/context", {
    method: "PUT",
    body: JSON.stringify({
      folder_path: folderPath,
      source_lang: sourceLang,
      target_lang: targetLang,
      context,
      base_context_hash: baseContextHash,
    }),
  });
}

export async function redetectPage(input: {
  folder_path: string;
  page_id: string;
  source_lang?: SourceLanguage;
  reading_direction?: ReadingDirection;
  target_lang?: TargetLanguage;
}): Promise<RedetectPageResult> {
  return requestJson<RedetectPageResult>("/api/pages/redetect", {
    method: "POST",
    body: JSON.stringify({
      source_lang: "ja",
      reading_direction: "rtl",
      target_lang: "vi",
      ...input,
    }),
  });
}

export type ChapterUsageStage = {
  input_tokens: number;
  output_tokens: number;
  calls: number;
  estimated_cost_usd: number;
};

export type ChapterUsageModel = ChapterUsageStage & {
  provider: string;
};

export type ChapterUsage = {
  schema_version: number;
  total_input_tokens: number;
  total_output_tokens: number;
  total_calls: number;
  estimated_cost_usd: number;
  by_stage: Record<string, ChapterUsageStage>;
  by_model: Record<string, ChapterUsageModel>;
  updated_at: string | null;
};

export type ReviewQueueItem = {
  page_index: number;
  page_id: string;
  page_name: string;
  region_id: string;
  numeric_id: number | null;
  type: string;
  source_text: string;
  translated_text: string;
  review_reasons: string[];
  bbox: number[];
};

export type ChapterReviewQueue = {
  total_review_regions: number;
  pages_with_review: number;
  items: ReviewQueueItem[];
};

export type RetranslateRegionResult = {
  region_id: string;
  target_lang: string;
  translated_text: string;
  metadata: PageMetadata;
};

export type OcrRegionResult = {
  source_text: string;
  confidence: number;
};

export type InpaintMaskResult = {
  artifacts: PageArtifacts;
  mode: "inpaint" | "restore";
};

export async function importProjectArchive(file: File): Promise<ProjectSummary> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE}/api/projects/import-archive`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const text = await res.text();
    let detail: unknown = text;
    try {
      const parsed = JSON.parse(text) as { detail?: unknown };
      detail = parsed.detail ?? parsed;
    } catch {
      // Preserve non-JSON server failures verbatim.
    }
    const description = typeof detail === "string" ? detail : JSON.stringify(detail);
    throw new ApiError(`API error ${res.status}: ${description}`, res.status, detail);
  }
  return res.json() as Promise<ProjectSummary>;
}

export async function getChapterUsage(folderPath: string): Promise<ChapterUsage> {
  const params = new URLSearchParams({ folder_path: folderPath });
  return requestJson<ChapterUsage>(`/api/chapters/usage?${params.toString()}`);
}

export async function getChapterReviewQueue(
  folderPath: string,
  targetLang: TargetLanguage,
): Promise<ChapterReviewQueue> {
  const params = new URLSearchParams({ folder_path: folderPath, target_lang: targetLang });
  return requestJson<ChapterReviewQueue>(`/api/chapters/review-queue?${params.toString()}`);
}

export async function retranslateRegion(input: {
  folder_path: string;
  page_id: string;
  region_id: string;
  instruction?: string;
  source_lang: SourceLanguage;
  target_lang: TargetLanguage;
  style: Style;
  provider: Provider;
}): Promise<RetranslateRegionResult> {
  return requestJson<RetranslateRegionResult>("/api/pages/retranslate-region", {
    method: "POST",
    body: JSON.stringify(input),
  });
}

export async function ocrRegion(input: {
  folder_path: string;
  page_id: string;
  bbox: [number, number, number, number];
  source_lang: SourceLanguage;
}): Promise<OcrRegionResult> {
  return requestJson<OcrRegionResult>("/api/pages/ocr-region", {
    method: "POST",
    body: JSON.stringify(input),
  });
}

export async function inpaintCustomMask(input: {
  folder_path: string;
  page_id: string;
  target_lang: TargetLanguage;
  mask_png_base64: string;
  mode: "inpaint" | "restore";
}): Promise<InpaintMaskResult> {
  return requestJson<InpaintMaskResult>("/api/pages/inpaint-mask", {
    method: "POST",
    body: JSON.stringify(input),
  });
}

export function imageUrl(path: string, revision?: string | null): string {
  const suffix = revision ? `&v=${encodeURIComponent(revision)}` : "";
  return `${API_BASE}/api/files/image?path=${encodeURIComponent(path)}${suffix}`;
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
