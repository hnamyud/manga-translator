# Manga Translator

Manga Translator is a local web app and Python pipeline for translating Japanese manga into Vietnamese. It is built around Japanese manga using Comic ONNX for text detection and MangaOCR for recognition.

English, Korean, and Simplified Chinese are also available as secondary OCR options. They are best-effort paths and have lower accuracy for detection, reading order, and translation than Japanese.

The pipeline runs in two phases: Phase A detects text, runs OCR, and inpaints each source page once, then Phase B translates and renders each target language before exporting to ZIP or CBZ.

The frontend runs with Next.js and shadcn at `http://localhost:3000`. A local FastAPI server runs at `http://127.0.0.1:8000` and exposes the pipeline over HTTP and WebSocket, so the app runs directly in your browser without a desktop wrapper or `.exe`.

## Requirements

- Windows (primary target) with Python 3.11.
- Node.js 20+ for the frontend.
- Internet access for first-time MangaOCR and IOPaint downloads, and for Claude, Gemini, or OpenAI API calls. EasyOCR models for English, Korean, and Simplified Chinese are already stored in `assets/models/easyocr` for offline use.
- An API key from at least one LLM provider.

## Translation scope

Use `Nguồn: Nhật` with the chapter's Japanese reading direction for the most reliable output.

`Nguồn: Anh` is included for occasional English pages. It uses left-to-right ordering and EasyOCR, so dense lettering, stylized fonts, and complex layouts usually need more manual review.

## Setup

### Python

Install dependencies into `.venv`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If your Python installation creates a POSIX-style venv layout on Windows, run pip through the venv interpreter directly:

```powershell
.\.venv\bin\python.exe -m pip install --upgrade pip
.\.venv\bin\python.exe -m pip install -r requirements.txt
```

### Frontend

```powershell
cd frontend
npm install
```

### GPU acceleration (dev, NVIDIA only)

You can enable optional CUDA acceleration for the four local model stages: comic text detection (ONNX), MangaOcr, EasyOCR, and LaMa inpaint (IOPaint).

Requirements:

- An NVIDIA GPU with a recent driver. ONNX Runtime 1.27 needs CUDA 13 and cuDNN 9. Check your driver with `nvidia-smi` (look at the `CUDA UMD Version` line). You do not need to install the CUDA Toolkit because the pip wheels include the required DLLs.
- About 3 GB of extra disk space (mostly for the torch cu121 wheel).

Install the GPU wheels separately from `-r requirements.txt` because the CPU lock file is incremental and cannot be fully re-resolved (see the header of `requirements-gpu.txt`):

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip uninstall onnxruntime
python -m pip install -r requirements-gpu.txt
```

Verify the setup:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

Both commands should report CUDA (`True` and `CUDAExecutionProvider`).

Runtime behavior:

- The backend selects a device automatically, caches it for the process, and logs one startup line: `Device: cuda — <GPU name> (ONNX: CUDAExecutionProvider, CPUExecutionProvider)` or `Device: cpu — <reason>`.
- If CUDA fails (broken driver, OOM during model load, or missing DLL), the pipeline logs a warning and falls back to CPU instead of crashing. EasyOCR and the ONNX detector keep that CPU fallback for the rest of the process.
- Set `MANGA_TRANSLATOR_DEVICE=cpu` to force CPU on any machine (this also excludes the CUDA ONNX provider).
- To switch back to CPU builds, run the revert command listed in `requirements-gpu.txt`.

## Run (dev mode)

### Start backend and frontend with the PowerShell script

After finishing the Python and frontend setup, run this from the project root:

```powershell
.\run-dev.ps1
```

The script launches the FastAPI backend and Next.js frontend in two PowerShell windows using these default addresses:

- Frontend: `http://localhost:3000`
- Backend API and Swagger: `http://127.0.0.1:8000/docs`

If PowerShell blocks local scripts, bypass execution policy for that single run:

```powershell
powershell -ExecutionPolicy Bypass -File .\run-dev.ps1
```

Pass custom ports if the defaults are already taken:

```powershell
.\run-dev.ps1 -BackendPort 8001 -FrontendPort 3001
```

The script checks for `frontend\node_modules`; run `npm install` inside `frontend` first if it is missing. It picks `.venv\Scripts\python.exe` when present and falls back to `py -3.11`.

### Run services manually

Start each service in its own terminal.

### Terminal 1: Backend

```powershell
py -3.11 -m uvicorn backend.main:app --reload --port 8000
```

Swagger UI: `http://127.0.0.1:8000/docs`

### Terminal 2: Frontend (web)

```powershell
cd frontend
npm run dev
```

Open `http://localhost:3000`.

The app opens on the Project Library. From there, open a saved project or pick a manga folder to create one; opening a project does not start translation on its own. Settings are accessible before you open a project. Use "Back to Library" to switch projects (switching is disabled while a job is running, though Cancel stays active). Refreshing the browser brings you back to the Library.

The folder-picker button in the Library asks the local backend to open a native Windows folder dialog and fills in the path field. It starts in whatever path is already in the field, or the last folder you picked. On headless or non-Windows machines the dialog is unavailable, and you can type a path manually.

When you reopen a previously translated source folder, the app reloads its saved pages and rendered images for the selected language. Project ownership lives in `projects.json` in the data directory and `project.json` inside each output folder. Two source folders that share a basename get separate output folders. Existing output is reused only when its saved originals match the source images; if legacy output cannot be matched safely, the app leaves it untouched and creates a separate project with a warning. Keep the source folder at the same path if you want to reopen it later.

IOPaint loads in the background so you can still browse the UI and edit basic settings while the model starts. Font discovery is cached and refreshes whenever font files change.

## Configuration

The settings UI (the `Cài đặt` tab) writes `config.json` in the project root by default. Set `MANGA_TRANSLATOR_DATA_DIR` to move `config.json`, `translations.db`, and output images to another directory.

Before running a chapter, pick the source language and reading direction in the Workspace sidebar. Japanese uses Comic ONNX detection with MangaOCR. For English pages, select `Nguồn: Anh` and `Trái → phải` so Phase A orders bubbles left to right. English, Korean, and Simplified Chinese run one full-page Comic ONNX pass, bounded multi-scale tiles, and a language-specific EasyOCR CRAFT pass combined as secondary evidence, then pass the crops to EasyOCR.

English, Korean, and Simplified Chinese EasyOCR readers load the checked-in models from `assets/models/easyocr` with downloads turned off. Set `MANGA_TRANSLATOR_EASYOCR_MODEL_DIR` to point somewhere else. Japanese EasyOCR still downloads its own model if you select it.

## Build and serve locally

```powershell
# Backend tests
py -3.11 -m pytest tests/ -v

# Frontend lint + build
cd frontend
npm run lint
npm run build

npm run start
```

Run the backend separately from the project root with `py -3.11 -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`. `npm run start` serves the exported frontend on `localhost:3000` using the local static server. If your backend is not at `http://127.0.0.1:8000`, set `NEXT_PUBLIC_API_URL` before running the frontend build.

To refresh the checked-in EasyOCR assets from their verified upstream archives, run `.\fetch-easyocr-models.ps1` from the project root.

## Architecture

```
Browser → Next.js static export (frontend/out, localhost:3000)
  └── HTTP/WS → FastAPI (127.0.0.1:8000)
       └── Pipeline: Phase A detect/OCR/inpaint → Phase B translate/render
```

All AI and image-processing logic lives under `pipeline/`, independent of the frontend UI. Adding a new LLM provider requires writing one new function in `pipeline/translate.py`.

## Tests

```powershell
py -3.11 -m pytest -q
```

The CPU-only PR gate runs synthetic pipeline fixtures and the P0-P4 contracts on Windows and Linux without model downloads or API calls. External manga pages stay outside Git; set `MANGA_BENCH_ROOT` to your corpus path and run `py -3.11 -m benchmarks.runner` to generate `metrics.json`, `report.html`, and debug overlays.

## Fonts

The repository ships only allow-listed fonts whose binary hashes and licenses are listed in `assets/fonts/manifest.json`. Noto Sans Condensed SemiBold handles fallback text, and Noto Sans Symbols 2 fills in missing symbol glyphs. You can drop local `.ttf` or `.otf` files into the `fonts` directory inside your data directory (files in `assets/fonts` that are not in the manifest are treated as local-only), and they will appear in Settings after a backend restart. On first setup, the app prefers a local `Yuki-Burobu.ttf` if you provide one, but no Yuki font is bundled because of redistribution rights.

## Notes

- The first `manga-ocr` run downloads about 400 MB of model weights.
- Checked-in EasyOCR assets include CRAFT plus English, Korean, and Simplified Chinese Gen2 recognizers (about 136.3 MB total). Their upstream URLs, checksums, and Apache-2.0 license are recorded in `assets/models/easyocr/manifest.json`.
- `opencv-contrib-python` and `opencv-python-headless` are pinned to `4.10.0.84`. IOPaint depends on the separate `opencv-python` package, so pip may install it transitively; the project intentionally does not add a second direct pin for it.
- The frontend URL `http://localhost:3000` must match `MANGA_FRONTEND_ORIGIN` on the backend (`run-dev.ps1` sets both automatically). When using custom ports, set `MANGA_FRONTEND_ORIGIN` and `NEXT_PUBLIC_API_URL` consistently before building.
