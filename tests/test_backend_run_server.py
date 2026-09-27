from backend import run_server
from pipeline import state


def test_easyocr_smoke_uses_local_model_root_by_default(monkeypatch):
    monkeypatch.delenv("MANGA_TRANSLATOR_EASYOCR_MODEL_DIR", raising=False)

    class Reader:
        def readtext(self, image, *, detail, paragraph):
            return [(None, "HELLO MANGA", 0.99)]

    monkeypatch.setattr(state, "get_easyocr_reader", lambda *args, **kwargs: Reader())
    assert run_server._easyocr_smoke_payload()["status"] == "ok"


def test_easyocr_smoke_runs_all_non_japanese_readers_offline(
    monkeypatch,
    tmp_path,
):
    calls = []

    class Reader:
        def __init__(self, language):
            self.language = language

        def readtext(self, image, *, detail, paragraph):
            calls.append(
                (self.language, image.shape, detail, paragraph)
            )
            return [
                (
                    [(1, 2), (50, 2), (50, 20), (1, 20)],
                    f"HELLO {self.language}",
                    0.97,
                )
            ]

    def get_reader(language, detector=True):
        assert detector is True
        return Reader(language)

    monkeypatch.setenv("MANGA_TRANSLATOR_EASYOCR_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(state, "get_easyocr_reader", get_reader)

    payload = run_server._easyocr_smoke_payload()

    assert payload == {
        "status": "ok",
        "engine": "easyocr",
        "detector_model": "craft_mlt_25k",
        "readers": {
            "en": {"detected_lines": 1, "text": "HELLO en"},
            "ko": {"detected_lines": 1, "text": "HELLO ko"},
            "zh": {"detected_lines": 1, "text": "HELLO zh"},
        },
    }
    assert calls == [
        ("en", (220, 900, 3), 1, False),
        ("ko", (220, 900, 3), 1, False),
        ("zh", (220, 900, 3), 1, False),
    ]


def test_easyocr_smoke_cli_prints_json(monkeypatch, capsys):
    monkeypatch.setattr(
        run_server,
        "_easyocr_smoke_payload",
        lambda: {"status": "ok", "engine": "easyocr"},
    )

    assert run_server.main(["--easyocr-smoke"]) == 0
    assert capsys.readouterr().out.strip() == (
        '{"engine": "easyocr", "status": "ok"}'
    )
