import sys
from types import SimpleNamespace

from pipeline import state


def test_get_easyocr_reader_caches_by_mapped_language_and_detector_flag(monkeypatch):
    state._easyocr_readers.clear()
    calls = []

    class FakeReader:
        def __init__(self, langs, **options):
            calls.append({"langs": langs, **options})

    monkeypatch.delenv("MANGA_TRANSLATOR_EASYOCR_MODEL_DIR", raising=False)
    monkeypatch.setitem(sys.modules, "easyocr", SimpleNamespace(Reader=FakeReader))

    reader_zh_true = state.get_easyocr_reader("zh", detector=True)
    reader_zh_true_again = state.get_easyocr_reader("ch_sim", detector=True)
    reader_zh_false = state.get_easyocr_reader("zh", detector=False)

    assert reader_zh_true is reader_zh_true_again
    assert reader_zh_true is not reader_zh_false
    assert calls == [
        {
            "langs": ["ch_sim"],
            "gpu": False,
            "detector": True,
            "recognizer": True,
        },
        {
            "langs": ["ch_sim"],
            "gpu": False,
            "detector": False,
            "recognizer": True,
        },
    ]
    state._easyocr_readers.clear()


def test_get_easyocr_reader_uses_bundled_models_with_downloads_disabled(
    monkeypatch,
    tmp_path,
):
    state._easyocr_readers.clear()
    calls = []

    class FakeReader:
        def __init__(self, langs, **options):
            calls.append({"langs": langs, **options})

    monkeypatch.setenv("MANGA_TRANSLATOR_EASYOCR_MODEL_DIR", str(tmp_path))
    monkeypatch.setitem(sys.modules, "easyocr", SimpleNamespace(Reader=FakeReader))

    state.get_easyocr_reader("en", detector=True)

    assert calls == [
        {
            "langs": ["en"],
            "gpu": False,
            "detector": True,
            "recognizer": True,
            "model_storage_directory": str(tmp_path.resolve()),
            "download_enabled": False,
        }
    ]
    state._easyocr_readers.clear()
