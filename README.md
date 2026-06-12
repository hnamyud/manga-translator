# Manga Translator

Python app for translating manga pages from a local image folder. The pipeline is:

1. Detect and OCR manga text.
2. Remove original text with IOPaint/LaMa when available.
3. Translate Japanese to Vietnamese with Claude.
4. Render Vietnamese text back onto the page.
5. Export translated pages as ZIP or CBZ.

## Requirements

- Windows with Python 3.11.
- Internet for first model downloads and Claude API calls.
- `ANTHROPIC_API_KEY` from Anthropic.

## Setup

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

Create `.env` from the sample:

```powershell
Copy-Item .env.example .env
```

Then edit `.env`:

```dotenv
ANTHROPIC_API_KEY=sk-ant-...
IOPAINT_PORT=8081
```

## Fonts

For Vietnamese text rendering, place a Unicode font in:

```text
assets/fonts/NotoSans-Regular.ttf
```

or:

```text
assets/fonts/NotoSansCJK-Regular.ttf
```

If neither file exists, the app falls back to common Windows fonts such as Arial or Segoe UI.

## Run

```powershell
.\.venv\Scripts\Activate.ps1
python app.py
```

For POSIX-style venv layout on Windows:

```powershell
.\.venv\bin\python.exe app.py
```

Open:

```text
http://localhost:7860
```

## Usage

1. Enter a folder path containing manga images.
2. Choose a translation style.
3. Click translate.
4. Review the gallery and log.
5. Export as CBZ or ZIP.

Supported image extensions: `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tiff`.

## Notes

- The first `manga-ocr` run may download model weights and take several minutes.
- IOPaint runs as a local subprocess. If the configured port is busy, the app tries the next free port.
- If IOPaint is unavailable, the app uses a white-fill fallback for speech bubbles.
- Translation results are cached in `cache/translations.db` by image perceptual hash and style.
