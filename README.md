# Manga Translator

Desktop app + Python pipeline for translating manga pages from JP to VI.

Pipeline: OCR (manga-ocr) → inpaint (IOPaint/LaMa) → translate (Claude/Gemini/OpenAI) → render Vietnamese text → ZIP/CBZ export.

UI: Tauri 2 desktop shell hosting a Next.js + shadcn frontend. FastAPI backend serves the pipeline over HTTP and WebSocket.

## Requirements

- Windows (primary target) with Python 3.11.
- Rust toolchain (cargo) for Tauri.
- Node.js 20+ for the frontend.
- Internet for first model downloads and Claude/Gemini/OpenAI API calls.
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

## Run (legacy Gradio UI)

The original Gradio interface still works as a fallback:

```powershell
python app.py
```

Open `http://localhost:7860`.

## Configuration

The settings UI (Cài đặt tab) writes `config.json`. In dev mode this file lives at the project root; in Tauri builds it lives at:

- Windows: `%APPDATA%\com.mangatranslator.app\config.json`
- macOS: `~/Library/Application Support/com.mangatranslator.app/config.json`
- Linux: `~/.local/share/com.mangatranslator.app/config.json`

Translate cache (`translations.db`) and output images follow the same rule.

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
py -3.11 -m PyInstaller --onefile --name manga-backend --paths . --collect-all manga_ocr --collect-all cv2 --collect-all PIL --collect-all pydantic --collect-all fastapi --hidden-import=uvicorn.logging --hidden-import=uvicorn.loops --hidden-import=uvicorn.loops.auto --hidden-import=uvicorn.protocols --hidden-import=uvicorn.protocols.http --hidden-import=uvicorn.protocols.http.auto --hidden-import=uvicorn.protocols.websockets --hidden-import=uvicorn.protocols.websockets.auto --hidden-import=uvicorn.lifespan --hidden-import=uvicorn.lifespan.on --collect-all backend --collect-all pipeline backend/run_server.py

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
            └── Pipeline: OCR → inpaint → translate → render
```

The Python pipeline under `pipeline/` is the source of truth for AI logic. UI changes do not touch it. Adding a new LLM provider = one new function in `pipeline/translate.py`.

## Tests

```powershell
py -3.11 -m pytest tests/ -v
```

15 tests cover backend service layer, FastAPI endpoints, configuration data-dir resolution, and pipeline helpers.

## Notes

- First `manga-ocr` run may download model weights (~400 MB).
- IOPaint subprocess is skipped in PyInstaller-bundled binaries (frozen `sys.executable`); inpaint falls back to cv2 rectangle fill. Bundle size stays manageable.
- Frontend dev URL `http://localhost:3000` must match `NEXT_PUBLIC_API_URL` default or be overridden via env. For Tauri prod, set `NEXT_PUBLIC_API_URL` to the sidecar port before `npm run build`.