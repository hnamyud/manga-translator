import sys
from types import SimpleNamespace

import pytest

from pipeline import state
from pipeline.device import DevicePlan

_CPU_PLAN = DevicePlan(
    torch_device="cpu",
    easyocr_gpu=False,
    manga_ocr_force_cpu=True,
    onnx_providers=("CPUExecutionProvider",),
    iopaint_device="cpu",
    gpu_available=False,
    detail="cpu: test",
)

_GPU_PLAN = DevicePlan(
    torch_device="cuda",
    easyocr_gpu=True,
    manga_ocr_force_cpu=False,
    onnx_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
    iopaint_device="cuda",
    gpu_available=True,
    detail="cuda: test GPU",
)


@pytest.fixture(autouse=True)
def _cpu_device(monkeypatch):
    monkeypatch.setattr(state, "resolve_device", lambda: _CPU_PLAN)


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


def test_get_easyocr_reader_passes_gpu_flag_from_plan(monkeypatch):
    state._easyocr_readers.clear()
    monkeypatch.setattr(state, "resolve_device", lambda: _GPU_PLAN)
    calls = []

    class FakeReader:
        def __init__(self, langs, **options):
            calls.append({"langs": langs, **options})

    monkeypatch.delenv("MANGA_TRANSLATOR_EASYOCR_MODEL_DIR", raising=False)
    monkeypatch.setitem(sys.modules, "easyocr", SimpleNamespace(Reader=FakeReader))

    state.get_easyocr_reader("ja", detector=True)

    assert calls == [{"langs": ["ja"], "gpu": True, "detector": True, "recognizer": True}]
    state._easyocr_readers.clear()


def test_get_easyocr_reader_falls_back_to_cpu_when_gpu_init_fails(monkeypatch):
    state._easyocr_readers.clear()
    monkeypatch.setattr(state, "resolve_device", lambda: _GPU_PLAN)
    calls = []

    class FlakyReader:
        def __init__(self, langs, gpu=False, **options):
            if gpu:
                raise RuntimeError("CUDA error")
            calls.append({"langs": langs, "gpu": gpu, **options})

    monkeypatch.delenv("MANGA_TRANSLATOR_EASYOCR_MODEL_DIR", raising=False)
    monkeypatch.setitem(sys.modules, "easyocr", SimpleNamespace(Reader=FlakyReader))

    reader = state.get_easyocr_reader("ja", detector=True)

    assert reader is not None
    assert calls == [{"langs": ["ja"], "gpu": False, "detector": True, "recognizer": True}]
    # CPU reader is cached under the CPU key — no repeated GPU attempts.
    state.get_easyocr_reader("ja", detector=True)
    assert len(calls) == 1
    state._easyocr_readers.clear()


def test_get_ocr_model_uses_force_cpu_from_cpu_plan(monkeypatch):
    state._manga_ocr_model = None
    calls = []

    class FakeMangaOcr:
        def __init__(self, force_cpu=False):
            calls.append(force_cpu)

    monkeypatch.setitem(sys.modules, "manga_ocr", SimpleNamespace(MangaOcr=FakeMangaOcr))

    state.get_ocr_model()

    assert calls == [True]
    state._manga_ocr_model = None


def test_get_ocr_model_uses_gpu_when_plan_says_cuda(monkeypatch):
    state._manga_ocr_model = None
    monkeypatch.setattr(state, "resolve_device", lambda: _GPU_PLAN)
    calls = []

    class FakeMangaOcr:
        def __init__(self, force_cpu=False):
            calls.append(force_cpu)

    monkeypatch.setitem(sys.modules, "manga_ocr", SimpleNamespace(MangaOcr=FakeMangaOcr))

    state.get_ocr_model()

    assert calls == [False]
    state._manga_ocr_model = None


def test_get_ocr_model_falls_back_to_cpu_when_cuda_load_fails(monkeypatch):
    state._manga_ocr_model = None
    monkeypatch.setattr(state, "resolve_device", lambda: _GPU_PLAN)
    calls = []

    class FlakyMangaOcr:
        def __init__(self, force_cpu=False):
            calls.append(force_cpu)
            if not force_cpu:
                raise RuntimeError("CUDA out of memory")

    monkeypatch.setitem(
        sys.modules, "manga_ocr", SimpleNamespace(MangaOcr=FlakyMangaOcr)
    )

    state.get_ocr_model()

    assert calls == [False, True]
    state._manga_ocr_model = None


def _fake_popen_state(monkeypatch):
    monkeypatch.setattr(state, "_iopaint_process", None)
    monkeypatch.setattr(state, "_iopaint_port", None)
    monkeypatch.setattr(sys, "frozen", False, raising=False)


def test_start_iopaint_uses_cuda_device_from_plan(monkeypatch, tmp_path):
    _fake_popen_state(monkeypatch)
    monkeypatch.setattr(state, "resolve_device", lambda: _GPU_PLAN)
    monkeypatch.setattr(state, "_find_free_port", lambda start=8081, tries=10: 8099)
    monkeypatch.setattr(
        state, "_wait_for_iopaint", lambda port, timeout=60: True
    )
    captured = {}

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            captured["cmd"] = cmd
            self.poll = lambda: None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(state.subprocess, "Popen", FakePopen)

    state.start_iopaint(preferred_port=8099)

    assert "--device" in captured["cmd"]
    assert "cuda" in captured["cmd"]
    state._iopaint_process = None
    state._iopaint_port = None


def test_start_iopaint_omits_device_flag_on_cpu_plan(monkeypatch):
    _fake_popen_state(monkeypatch)
    monkeypatch.setattr(state, "resolve_device", lambda: _CPU_PLAN)
    monkeypatch.setattr(state, "_find_free_port", lambda start=8081, tries=10: 8099)
    monkeypatch.setattr(
        state, "_wait_for_iopaint", lambda port, timeout=60: True
    )
    captured = {}

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            captured["cmd"] = cmd
            self.poll = lambda: None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(state.subprocess, "Popen", FakePopen)

    state.start_iopaint(preferred_port=8099)

    assert "--device" not in captured["cmd"]
    state._iopaint_process = None
    state._iopaint_port = None
