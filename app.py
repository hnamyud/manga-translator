# app.py — Legacy Gradio entry point.
# The desktop app now uses Tauri + Next.js; this entry is kept as a fallback.
# See README.md "Run (legacy Gradio UI)" section.

"""
app.py — Manga Translator Gradio UI.

Entry point:  python app.py  →  http://localhost:7860

Tabs
----
- Dịch     : main translation workflow
- Cài đặt  : API keys, models, IOPaint port — saved to config.json
"""

from __future__ import annotations

import logging
import shutil
import time
import zipfile
from pathlib import Path

import cv2

import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
from dotenv import load_dotenv

load_dotenv()   # still honoured as env-var fallback

# ──────────────────────────────────────────────
# Setup
# ──────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-24s  %(levelname)-5s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("app")

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}

_PROVIDER_KEY = {
    "Anthropic (Claude)":  "anthropic",
    "Google (Gemini)":     "google",
    "OpenAI / Compatible": "openai",
}


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _scan_images(folder: str) -> list[Path]:
    p = Path(folder)
    if not p.is_dir():
        raise gr.Error(f"Thư mục không tồn tại: {folder}")
    files = sorted(
        [f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS],
        key=lambda f: f.name,
    )
    if not files:
        raise gr.Error(f"Không tìm thấy ảnh trong: {folder}")
    return files


# ──────────────────────────────────────────────
# Settings save / load helpers (UI ↔ config.json)
# ──────────────────────────────────────────────

def _load_settings_to_ui():
    """
    Return initial values for all Settings fields from config.json.
    Order matches the outputs list in app.load().
    """
    from pipeline.config import load
    cfg = load()
    p = cfg["providers"]
    return (
        p["anthropic"]["api_key"],
        p["anthropic"]["default_model"],
        p["google"]["api_key"],
        p["google"]["default_model"],
        p["openai"]["api_key"],
        p["openai"]["default_model"],
        p["openai"]["base_url"],
        str(cfg["iopaint_port"]),
        cfg["default_provider"],
        cfg["default_style"],
    )


def _save_settings(
    ant_key, ant_model,
    ggl_key, ggl_model,
    oai_key, oai_model, oai_url,
    iopaint_port,
    default_provider,
    default_style,
):
    """Persist all Settings fields to config.json."""
    try:
        from pipeline.config import load, save as _save
        cfg = load()
        cfg["providers"]["anthropic"]["api_key"]       = (ant_key or "").strip()
        cfg["providers"]["anthropic"]["default_model"]  = (ant_model or "").strip()
        cfg["providers"]["google"]["api_key"]           = (ggl_key or "").strip()
        cfg["providers"]["google"]["default_model"]     = (ggl_model or "").strip()
        cfg["providers"]["openai"]["api_key"]           = (oai_key or "").strip()
        cfg["providers"]["openai"]["default_model"]     = (oai_model or "").strip()
        cfg["providers"]["openai"]["base_url"]          = (oai_url or "").strip()
        try:
            cfg["iopaint_port"] = int(iopaint_port or 8081)
        except (ValueError, TypeError):
            pass
        if default_provider:
            cfg["default_provider"] = default_provider
        if default_style:
            cfg["default_style"] = default_style
        _save(cfg)
        return "✅ Đã lưu vào config.json"
    except Exception as exc:
        logger.error("Save settings failed: %s", exc, exc_info=True)
        return f"❌ Lỗi khi lưu: {exc}"


# ──────────────────────────────────────────────
# Main translation pipeline
# ──────────────────────────────────────────────

def translate_manga(
    folder_path: str,
    style: str,
    provider_label: str,
    progress=gr.Progress(),
):
    """
    Run OCR → Inpaint → Translate → Render for every image in the folder.
    API key / model / base_url are read automatically from config.json.
    Yields (gallery, log) after each page.
    """
    from pipeline.ocr import extract_text
    from pipeline.inpaint import remove_text
    from pipeline.translate import translate_page
    from pipeline.render import render_text

    images = _scan_images(folder_path)
    manga_name = Path(folder_path).name
    out_dir = OUTPUT_DIR / manga_name
    out_dir.mkdir(parents=True, exist_ok=True)

    provider = _PROVIDER_KEY.get(provider_label, "anthropic")
    results: list[str] = []
    log_lines: list[str] = []

    for idx, img_path in enumerate(images):
        page_num = idx + 1
        progress(idx / len(images), desc=f"Trang {page_num}/{len(images)}")
        log_lines.append(f"── Trang {page_num}: {img_path.name} ──")

        try:
            log_lines.append("  OCR ...")
            bubbles = extract_text(img_path)
            log_lines.append(f"  {len(bubbles)} bubble(s) found")

            if not bubbles:
                out_path = out_dir / img_path.name
                shutil.copy2(img_path, out_path)
                results.append(str(out_path))
                log_lines.append("  Không có text — giữ nguyên ảnh gốc")
                yield results, "\n".join(log_lines)
                continue

            log_lines.append("  Xóa text gốc ...")
            inpainted = remove_text(img_path, bubbles)

            log_lines.append(f"  Dịch [{provider_label}] ...")
            translations = translate_page(
                img_path, bubbles, style,
                provider=provider,
                # api_key / model / base_url resolved from config.json inside translate_page
            )
            log_lines.append(f"  Dịch xong ({len(translations)}/{len(bubbles)} bubbles)")

            log_lines.append("  Render text ...")
            final = render_text(inpainted, translations, bubbles)

            out_path = out_dir / img_path.name
            cv2.imwrite(str(out_path), final)
            results.append(str(out_path))
            log_lines.append(f"  Lưu: {out_path.name}")

        except Exception as exc:
            log_lines.append(f"  LỖI: {exc}")
            out_path = out_dir / img_path.name
            shutil.copy2(img_path, out_path)
            results.append(str(out_path))

        time.sleep(0.5)
        yield results, "\n".join(log_lines)

    log_lines.append(f"\nHOAN TAT: {len(results)}/{len(images)} trang")
    log_lines.append(f"Output: {out_dir}")
    progress(1.0, desc="Hoàn tất!")
    yield results, "\n".join(log_lines)


# ──────────────────────────────────────────────
# Export
# ──────────────────────────────────────────────

def export_archive(folder_path: str, fmt: str) -> str:
    manga_name = Path(folder_path).name
    out_dir = OUTPUT_DIR / manga_name
    if not out_dir.is_dir() or not any(out_dir.iterdir()):
        raise gr.Error("Chưa có kết quả dịch. Hãy dịch trước khi export.")
    ext = ".cbz" if fmt == "CBZ" else ".zip"
    archive_path = OUTPUT_DIR / f"{manga_name}{ext}"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for img in sorted(out_dir.iterdir()):
            if img.suffix.lower() in IMAGE_EXTS:
                zf.write(img, img.name)
    return str(archive_path)


# ──────────────────────────────────────────────
# UI
# ──────────────────────────────────────────────

def build_ui() -> gr.Blocks:
    custom_css = """
    * { font-family: Inter, Segoe UI, Arial, sans-serif !important; }

    .gradio-container { max-width: 1200px !important; margin: auto !important; }

    .main-header { text-align: center; padding: 1.4rem 0 0.4rem; }
    .main-header h1 {
        font-size: 1.85rem; font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .main-header p { color: #888; font-size: 0.88rem; margin-top: 0.15rem; }

    .section-label {
        font-size: 0.72rem; font-weight: 600;
        letter-spacing: 0.08em; text-transform: uppercase;
        color: #888; margin: 1rem 0 0.35rem 0;
    }

    .save-status { font-size: 0.88rem; color: #4caf50; font-weight: 500; }

    .log-box textarea {
        font-family: Consolas, 'Fira Code', monospace !important;
        font-size: 0.8rem !important; line-height: 1.5 !important;
    }

    footer { display: none !important; }
    """

    with gr.Blocks(
        title="Manga Translator",
        css=custom_css,
        theme=gr.themes.Soft(
            primary_hue=gr.themes.colors.indigo,
            secondary_hue=gr.themes.colors.purple,
        ),
    ) as app:

        gr.HTML("""
        <div class="main-header">
            <h1>Manga Translator</h1>
            <p>OCR · Inpaint · Translate JP → VI · Render</p>
        </div>
        """)

        with gr.Tabs():

            # ════════════════════════════════════
            # TAB 1 — Dịch
            # ════════════════════════════════════
            with gr.Tab("Dịch"):
                with gr.Row(equal_height=False):

                    # ── Left ─────────────────────
                    with gr.Column(scale=1, min_width=280):

                        gr.HTML('<p class="section-label">Nguồn ảnh</p>')
                        folder_input = gr.Textbox(
                            label="Thư mục manga",
                            placeholder=r"D:\Manga\OnePiece\Chapter001",
                            info="JPG / PNG / WebP, sắp xếp theo tên file",
                        )

                        gr.HTML('<p class="section-label">Cấu hình dịch</p>')
                        provider_radio = gr.Radio(
                            choices=list(_PROVIDER_KEY.keys()),
                            value="Anthropic (Claude)",
                            label="Provider",
                            container=False,
                        )
                        style_dropdown = gr.Dropdown(
                            choices=["scanlation", "literal", "casual", "formal"],
                            value="scanlation",
                            label="Phong cách",
                            info="scanlation · literal · casual · formal",
                        )

                        translate_btn = gr.Button(
                            "Bắt đầu dịch", variant="primary", size="lg"
                        )

                        gr.HTML('<p class="section-label">Export</p>')
                        with gr.Row():
                            export_format = gr.Radio(
                                choices=["ZIP", "CBZ"], value="CBZ",
                                label="Định dạng", container=False,
                            )
                            export_btn = gr.Button("Export", variant="secondary", size="sm")
                        export_file = gr.File(label="Tải xuống")

                    # ── Right ────────────────────
                    with gr.Column(scale=2):
                        gallery = gr.Gallery(
                            label="Kết quả dịch",
                            columns=3, object_fit="contain", height=490,
                        )
                        log_output = gr.Textbox(
                            label="Log",
                            lines=12, max_lines=30,
                            interactive=False,
                            elem_classes=["log-box"],
                        )

                translate_btn.click(
                    fn=translate_manga,
                    inputs=[folder_input, style_dropdown, provider_radio],
                    outputs=[gallery, log_output],
                )
                export_btn.click(
                    fn=export_archive,
                    inputs=[folder_input, export_format],
                    outputs=[export_file],
                )

            # ════════════════════════════════════
            # TAB 2 — Cài đặt
            # ════════════════════════════════════
            with gr.Tab("Cài đặt"):
                with gr.Row():
                    with gr.Column(scale=1, min_width=360):

                        # — Anthropic ————————————
                        gr.HTML('<p class="section-label">Anthropic (Claude)</p>')
                        ant_key = gr.Textbox(
                            label="API Key",
                            placeholder="sk-ant-...",
                            type="password",
                        )
                        ant_model = gr.Textbox(
                            label="Model mặc định",
                            placeholder="claude-sonnet-4-20250514",
                        )

                        # — Google ———————————————
                        gr.HTML('<p class="section-label">Google (Gemini)</p>')
                        ggl_key = gr.Textbox(
                            label="API Key",
                            placeholder="AIza...",
                            type="password",
                        )
                        ggl_model = gr.Textbox(
                            label="Model mặc định",
                            placeholder="gemini-2.0-flash",
                        )

                        # — OpenAI / Compatible ——
                        gr.HTML('<p class="section-label">OpenAI / Compatible</p>')
                        oai_key = gr.Textbox(
                            label="API Key",
                            placeholder="sk-...",
                            type="password",
                        )
                        oai_model = gr.Textbox(
                            label="Model mặc định",
                            placeholder="gpt-4o-mini",
                        )
                        oai_url = gr.Textbox(
                            label="Base URL",
                            placeholder="https://api.openai.com/v1  (để trống = OpenAI chính thức)",
                            info="Dùng cho LM Studio, Ollama, vLLM, ...",
                        )

                    with gr.Column(scale=1, min_width=280):

                        # — App defaults ————————
                        gr.HTML('<p class="section-label">Tuỳ chọn mặc định</p>')
                        default_provider = gr.Dropdown(
                            choices=["anthropic", "google", "openai"],
                            label="Provider mặc định",
                        )
                        default_style = gr.Dropdown(
                            choices=["scanlation", "literal", "casual", "formal"],
                            label="Phong cách mặc định",
                        )

                        # — IOPaint ————————————
                        gr.HTML('<p class="section-label">IOPaint</p>')
                        iopaint_port = gr.Textbox(
                            label="Port",
                            placeholder="8081",
                            info="Restart app sau khi đổi port",
                        )

                        gr.HTML("<br>")
                        save_btn = gr.Button("Lưu cài đặt", variant="primary")
                        save_status = gr.Markdown(value="", elem_classes=["save-status"])

                # ── Settings events ──────────────
                _settings_inputs = [
                    ant_key, ant_model,
                    ggl_key, ggl_model,
                    oai_key, oai_model, oai_url,
                    iopaint_port,
                    default_provider,
                    default_style,
                ]

                save_btn.click(
                    fn=_save_settings,
                    inputs=_settings_inputs,
                    outputs=[save_status],
                )

        # ── Load saved settings on startup ──────
        app.load(
            fn=_load_settings_to_ui,
            outputs=[
                ant_key, ant_model,
                ggl_key, ggl_model,
                oai_key, oai_model, oai_url,
                iopaint_port,
                default_provider,
                default_style,
            ],
        )

    return app


# ──────────────────────────────────────────────
# Startup & entry point
# ──────────────────────────────────────────────

def main():
    logger.info("=" * 50)
    logger.info("  Manga Translator — starting up")
    logger.info("=" * 50)

    try:
        from pipeline.config import load
        cfg = load()
        port = cfg.get("iopaint_port", 8081)
        from pipeline.state import start_iopaint
        start_iopaint(preferred_port=port)
    except Exception as exc:
        logger.warning("IOPaint startup failed (will use fallback): %s", exc)

    try:
        from pipeline.state import get_ocr_model
        logger.info("Pre-loading manga-ocr model …")
        get_ocr_model()
    except Exception as exc:
        logger.warning("manga-ocr pre-load failed: %s", exc)

    app = build_ui()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
    )


if __name__ == "__main__":
    main()
