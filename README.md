# Manga Translator

Desktop app + Python pipeline for translating Japanese or English manga pages
to Vietnamese. Korean and Chinese OCR are also exposed as experimental source
options.

Pipeline: Phase A detect/OCR/inpaint once per source page → Phase B translate/render per target language → ZIP/CBZ export.

UI: Tauri 2 desktop shell hosting a Next.js + shadcn frontend. FastAPI backend serves the pipeline over HTTP and WebSocket.

## Requirements

- Windows (primary target) with Python 3.11.
- Rust toolchain (cargo) for Tauri.
- Node.js 20+ for the frontend.
- Internet for MangaOCR/IOPaint first-time downloads and Claude/Gemini/OpenAI
  API calls. EasyOCR models for English, Korean, and Simplified Chinese are
  bundled for offline use.
- API key from at least one LLM provider.

## Setup

### Python

Use `.venv` for all dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If your Python distribution creates a POSIX-style venv layout on Windows, run pip through the venv interpreter directly:

```powershell
.\.venv\bin\python.exe -m pip install --upgrade pip
.\.venv\bin\python.exe -m pip install -r requirements.txt
```

### Frontend

```powershell
cd frontend
npm install
```

## Run (dev mode)

Three terminals.

### Terminal 1 — Backend

```powershell
py -3.11 -m uvicorn backend.main:app --reload --port 8000
```

Swagger UI: `http://127.0.0.1:8000/docs`

### Terminal 2 — Frontend (web)

```powershell
cd frontend
npm run dev
```

Open `http://localhost:3000`.

### Terminal 3 — Tauri desktop shell (optional)

```powershell
cd frontend
npx @tauri-apps/cli dev
```

Tauri spawns the FastAPI sidecar binary automatically; the Python interpreter is not required at runtime for this path.

## Configuration

The settings UI (Cài đặt tab) writes `config.json`. In dev mode this file lives at the project root; in Tauri builds it lives at:

- Windows: `%APPDATA%\com.mangatranslator.app\config.json`
- macOS: `~/Library/Application Support/com.mangatranslator.app/config.json`
- Linux: `~/.local/share/com.mangatranslator.app/config.json`

Translate cache (`translations.db`) and output images follow the same rule.

Before starting a chapter, choose the source language and reading direction in
the Workspace sidebar. English pages must use `Nguồn: Anh` + `Trái → phải` so
Phase A uses left-to-right ordering. English, Korean, and Simplified Chinese
use one full-page Comic ONNX pass, bounded multi-scale tiles, and a
language-specific EasyOCR CRAFT pass fused as secondary evidence. EasyOCR also
recognizes the resulting crops. Japanese keeps Comic ONNX detection and
MangaOCR recognition.

The desktop shell reads the bundled models from its resource directory and
passes that path to the sidecar as
`MANGA_TRANSLATOR_EASYOCR_MODEL_DIR`. Packaged readers set
`download_enabled=False`, so the first OCR run is fully offline.

## Build (release)

```powershell
# Backend tests
py -3.11 -m pytest tests/ -v

# Frontend lint + build
cd frontend
npm run lint
npm run build

# Rebuild the FastAPI sidecar binary if Python deps changed
cd ..
py -3.11 -m PyInstaller --clean --noconfirm manga-backend.spec

# Re-fetch and checksum-verify the official EasyOCR resources only
# when updating model artifacts
frontend\src-tauri\scripts\fetch-easyocr-models.ps1

# Verify that the frozen binary can load the licensed bundled fallback font
dist\manga-backend.exe --font-smoke

# Verify all frozen EasyOCR readers without network/model downloads
$env:MANGA_TRANSLATOR_EASYOCR_MODEL_DIR = (Resolve-Path frontend\src-tauri\resources\easyocr).Path
dist\manga-backend.exe --easyocr-smoke

# Copy the sidecar binary into the Tauri bundle
Copy-Item -Force dist\manga-backend.exe frontend\src-tauri\binaries\manga-backend-x86_64-pc-windows-msvc.exe

# Tauri release build
cd frontend
npx @tauri-apps/cli build
```

Installer/artifact lands in `frontend/src-tauri/target/release/bundle/`.

## Architecture

```
Tauri shell (Rust)
  └── WebView → Next.js static export (frontend/out)
       └── HTTP/WS → FastAPI sidecar (manga-backend.exe)
            └── Pipeline: Phase A detect/OCR/inpaint → Phase B translate/render
```

The Python pipeline under `pipeline/` is the source of truth for AI logic. UI changes do not touch it. Adding a new LLM provider = one new function in `pipeline/translate.py`.

## Tests

```powershell
py -3.11 -m pytest -q
```

The CPU-only PR gate runs synthetic pipeline fixtures plus the P0-P4 contracts
on Windows and Linux without model downloads or provider calls. External manga
pages stay outside Git; point `MANGA_BENCH_ROOT` at the corpus and run
`py -3.11 -m benchmarks.runner` to produce `metrics.json`, `report.html`, and
debug overlays.

## Fonts

The release bundles only allow-listed fonts whose binary hash and license are
declared in `assets/fonts/manifest.json`. Noto Sans Condensed SemiBold is the
licensed text fallback and Noto Sans Symbols 2 supplies missing symbol glyphs.
Local fonts (`.ttf` or `.otf`) can be copied into the `fonts` directory under
app-data; in development, unmanifested files in `assets/fonts` are treated as
local-only. They are listed in Settings after a backend restart. A local
`Yuki-Burobu.ttf` is preferred on first setup, but no Yuki font is included in
a release until redistribution rights are verified.

## Notes

- First `manga-ocr` run may download model weights (~400 MB).
- The release includes EasyOCR CRAFT plus English, Korean, and Simplified
  Chinese Gen2 recognizers (about 136.3 MB). Their official source URLs,
  archive/file checksums, and Apache-2.0 license are recorded in
  `frontend/src-tauri/resources/easyocr/manifest.json`.
- `opencv-contrib-python` and `opencv-python-headless` are locked to
  `4.10.0.84`. IOPaint declares the separate `opencv-python` distribution, so
  pip may also install that package transitively; it is intentionally not a
  second direct project pin.
- IOPaint subprocess is skipped in PyInstaller-bundled binaries (frozen `sys.executable`); inpaint uses the deterministic flat-fill/Telea fallback clipped to the committed authoritative mask.
- Frontend dev URL `http://localhost:3000` must match `NEXT_PUBLIC_API_URL` default or be overridden via env. For Tauri prod, set `NEXT_PUBLIC_API_URL` to the sidecar port before `npm run build`.
