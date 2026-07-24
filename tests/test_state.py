import sys
from types import SimpleNamespace

from pipeline import state


def test_get_easyocr_reader_caches_by_mapped_language_and_detector_flag(monkeypatch):
    state._easyocr_readers.clear()
    calls = []

    class FakeReader:
        def __init__(self, langs, gpu, detector, recognizer):
            calls.append(
                {
                    "langs": langs,
                    "gpu": gpu,
                    "detector": detector,
                    "recognizer": recognizer,
                }
            )
            self.langs = langs
            self.detector = detector

    monkeypatch.setitem(sys.modules, "easyocr", SimpleNamespace(Reader=FakeReader))

    reader_zh_true = state.get_easyocr_reader("zh", detector=True)
    reader_zh_true_again = state.get_easyocr_reader("ch_sim", detector=True)
    reader_zh_false = state.get_easyocr_reader("zh", detector=False)

    assert reader_zh_true is reader_zh_true_again
    assert reader_zh_true is not reader_zh_false
    assert calls == [
        {"langs": ["ch_sim"], "gpu": False, "detector": True, "recognizer": True},
        {"langs": ["ch_sim"], "gpu": False, "detector": False, "recognizer": True},
    ]

    state._easyocr_readers.clear()


def test_get_paddle_ocr_runtime_is_lazy_and_caches_full_configuration(
    monkeypatch,
    tmp_path,
):
    from pipeline import paddle_ocr

    state._paddle_ocr_runtimes.clear()
    detector_dir = tmp_path / "PP-OCRv5_mobile_det"
    recognizer_dir = tmp_path / "en_PP-OCRv5_mobile_rec"
    detector_dir.mkdir()
    recognizer_dir.mkdir()
    calls = []

    class FakeRuntime:
        def __init__(self, detector_path, recognizer_path, **kwargs):
            calls.append((detector_path, recognizer_path, kwargs))

    monkeypatch.setattr(paddle_ocr, "PaddleOcrRuntime", FakeRuntime)

    first = state.get_paddle_ocr_runtime(
        detector_dir,
        recognizer_dir,
        detector_options={"box_thresh": 0.4, "input_shape": [3, 736, 736]},
    )
    same = state.get_paddle_ocr_runtime(
        detector_dir,
        recognizer_dir,
        detector_options={"input_shape": [3, 736, 736], "box_thresh": 0.4},
    )
    different = state.get_paddle_ocr_runtime(
        detector_dir,
        recognizer_dir,
        detector_options={"box_thresh": 0.5, "input_shape": [3, 736, 736]},
    )

    assert first is same
    assert first is not different
    assert len(calls) == 2
    assert calls[0][0] == detector_dir.resolve()
    assert calls[0][1] == recognizer_dir.resolve()
    assert calls[0][2]["engine"] == "onnxruntime"
    assert calls[0][2]["device"] == "cpu"
    state._paddle_ocr_runtimes.clear()


def test_get_paddle_ocr_runtime_resolves_bundled_model_root(monkeypatch, tmp_path):
    from pipeline import paddle_ocr

    state._paddle_ocr_runtimes.clear()
    detector_dir = tmp_path / "PP-OCRv5_mobile_det"
    recognizer_dir = tmp_path / "en_PP-OCRv5_mobile_rec"
    detector_dir.mkdir()
    recognizer_dir.mkdir()
    calls = []

    class FakeRuntime:
        def __init__(self, detector_path, recognizer_path, **_kwargs):
            calls.append((detector_path, recognizer_path))

    monkeypatch.setattr(paddle_ocr, "PaddleOcrRuntime", FakeRuntime)
    monkeypatch.setenv("MANGA_TRANSLATOR_MODEL_DIR", str(tmp_path))

    state.get_paddle_ocr_runtime()

    assert calls == [(detector_dir.resolve(), recognizer_dir.resolve())]
    state._paddle_ocr_runtimes.clear()
