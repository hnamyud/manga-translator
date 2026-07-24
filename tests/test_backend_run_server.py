from types import SimpleNamespace

import pytest

from backend import run_server
from pipeline import state


def test_paddleocr_smoke_requires_explicit_model_root(monkeypatch):
    monkeypatch.delenv("MANGA_TRANSLATOR_MODEL_DIR", raising=False)

    with pytest.raises(RuntimeError, match="MANGA_TRANSLATOR_MODEL_DIR"):
        run_server._paddleocr_smoke_payload()


def test_paddleocr_smoke_runs_detector_and_recognizer_offline(
    monkeypatch,
    tmp_path,
):
    calls = []

    class Runtime:
        def detect_lines(self, image, *, array_color_order):
            calls.append(("detect", image.shape, array_color_order))
            return (SimpleNamespace(text=""),)

        def recognize(self, image, *, lines, array_color_order):
            calls.append(("recognize", image.shape, len(lines), array_color_order))
            return SimpleNamespace(
                text="HELLO MANGA",
                confidence=0.97,
                lines=(SimpleNamespace(text="HELLO MANGA"),),
            )

        def close(self):
            calls.append(("close",))

    monkeypatch.setenv("MANGA_TRANSLATOR_MODEL_DIR", str(tmp_path))
    monkeypatch.delenv("PADDLE_PDX_CACHE_HOME", raising=False)
    monkeypatch.setattr(state, "get_paddle_ocr_runtime", Runtime)

    payload = run_server._paddleocr_smoke_payload()

    assert payload == {
        "status": "ok",
        "engine": "onnxruntime",
        "detector_model": "PP-OCRv5_mobile_det",
        "recognizer_model": "en_PP-OCRv5_mobile_rec",
        "detected_lines": 1,
        "recognized_lines": 1,
        "text": "HELLO MANGA",
        "confidence": 0.97,
    }
    assert calls == [
        ("detect", (220, 900, 3), "bgr"),
        ("recognize", (220, 900, 3), 1, "bgr"),
        ("close",),
    ]
    assert run_server.os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] == "True"


def test_paddleocr_smoke_cli_prints_json(monkeypatch, capsys):
    monkeypatch.setattr(
        run_server,
        "_paddleocr_smoke_payload",
        lambda: {"status": "ok", "text": "HELLO"},
    )

    assert run_server.main(["--paddleocr-smoke"]) == 0
    assert capsys.readouterr().out.strip() == '{"status": "ok", "text": "HELLO"}'
