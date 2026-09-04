import sys

import pytest

from pipeline import device
from pipeline.device import DevicePlan, filter_onnx_providers, resolve_device


@pytest.fixture(autouse=True)
def _reset_plan_cache(monkeypatch):
    monkeypatch.setattr(device, "_plan", None)
    monkeypatch.setattr(device, "_dll_dirs_registered", False)


def _fake_modules(monkeypatch, *, cuda_available=True, sanity_ok=True,
                  providers=("CPUExecutionProvider",)):
    class FakeCuda:
        @staticmethod
        def is_available():
            return cuda_available

        @staticmethod
        def get_device_name(index):
            return "NVIDIA GeForce RTX 4050 Laptop GPU"

    class FakeTorch:
        cuda = FakeCuda()

        @staticmethod
        def zeros(n, device="cpu"):
            if not sanity_ok:
                raise RuntimeError("CUDA driver failure")
            return None

    monkeypatch.setitem(sys.modules, "torch", FakeTorch)

    class FakeOrt:
        @staticmethod
        def get_available_providers():
            return list(providers)

    monkeypatch.setitem(sys.modules, "onnxruntime", FakeOrt)


def test_filter_onnx_providers_prefers_cuda_then_cpu():
    assert filter_onnx_providers(
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
    ) == ("CUDAExecutionProvider", "CPUExecutionProvider")


def test_filter_onnx_providers_cpu_only_when_no_cuda():
    assert filter_onnx_providers(["CPUExecutionProvider"]) == ("CPUExecutionProvider",)


def test_filter_onnx_providers_falls_back_when_empty():
    assert filter_onnx_providers([]) == ("CPUExecutionProvider",)


def test_resolver_returns_cuda_plan_when_available(monkeypatch):
    _fake_modules(monkeypatch, cuda_available=True, sanity_ok=True,
                  providers=("CUDAExecutionProvider", "CPUExecutionProvider"))
    plan = resolve_device()
    assert plan.gpu_available is True
    assert plan.torch_device == "cuda"
    assert plan.easyocr_gpu is True
    assert plan.manga_ocr_force_cpu is False
    assert plan.iopaint_device == "cuda"
    assert plan.onnx_providers == ("CUDAExecutionProvider", "CPUExecutionProvider")
    assert "RTX 4050" in plan.detail


def test_resolver_falls_back_when_sanity_check_fails(monkeypatch):
    _fake_modules(monkeypatch, cuda_available=True, sanity_ok=False)
    plan = resolve_device()
    assert plan.gpu_available is False
    assert plan.torch_device == "cpu"
    assert plan.manga_ocr_force_cpu is True
    assert plan.easyocr_gpu is False
    assert plan.iopaint_device == "cpu"
    assert "probe failed" in plan.detail


def test_resolver_falls_back_when_torch_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    plan = resolve_device()
    assert plan.gpu_available is False
    assert plan.torch_device == "cpu"


def test_resolver_never_raises(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    plan = resolve_device()
    assert plan.torch_device == "cpu"
    assert plan.onnx_providers == ("CPUExecutionProvider",)


def test_env_override_cpu_skips_probe(monkeypatch):
    _fake_modules(monkeypatch, cuda_available=True, sanity_ok=True,
                  providers=("CUDAExecutionProvider", "CPUExecutionProvider"))
    monkeypatch.setenv("MANGA_TRANSLATOR_DEVICE", "cpu")
    plan = resolve_device()
    assert plan.gpu_available is False
    assert plan.torch_device == "cpu"
    # Forcing CPU must exclude CUDA from ONNX providers too.
    assert plan.onnx_providers == ("CPUExecutionProvider",)
    assert "forced" in plan.detail


def test_env_override_unknown_value_ignored(monkeypatch):
    _fake_modules(monkeypatch, cuda_available=False)
    monkeypatch.setenv("MANGA_TRANSLATOR_DEVICE", "gpu")
    plan = resolve_device()
    assert plan.gpu_available is False
    assert "is_available() is False" in plan.detail


def test_env_override_cuda_matches_default_behaviour(monkeypatch):
    _fake_modules(monkeypatch, cuda_available=False)
    monkeypatch.setenv("MANGA_TRANSLATOR_DEVICE", "cuda")
    plan = resolve_device()
    assert plan.gpu_available is False


def test_plan_cached_after_first_resolve(monkeypatch):
    calls = {"count": 0}

    original = device._probe

    def counting_probe():
        calls["count"] += 1
        return original()

    _fake_modules(monkeypatch, cuda_available=True)
    monkeypatch.setattr(device, "_probe", counting_probe)
    first = resolve_device()
    second = resolve_device()
    assert first is second
    assert calls["count"] == 1


def test_cuda_plan_uses_cpu_onnx_providers_when_cuda_missing(monkeypatch):
    _fake_modules(monkeypatch, cuda_available=True,
                  providers=("CPUExecutionProvider",))
    plan = resolve_device()
    assert plan.gpu_available is True
    assert plan.onnx_providers == ("CPUExecutionProvider",)


def _fake_nvidia_root(monkeypatch, tmp_path, layout):
    nvidia_root = tmp_path / "nvidia"
    for dll_rel in layout:
        dll = nvidia_root / dll_rel
        dll.parent.mkdir(parents=True, exist_ok=True)
        dll.write_bytes(b"dll")
    monkeypatch.setattr(
        device.sysconfig, "get_paths",
        lambda: {"purelib": str(tmp_path)},
    )
    return nvidia_root


def test_dll_helper_finds_both_layouts(monkeypatch, tmp_path):
    registered: list[str] = []

    def fake_add(path):
        registered.append(str(path))
        return None

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(device.os, "add_dll_directory", fake_add)
    # cu12 layout: nvidia/<lib>/bin — CUDA 13 layout: nvidia/cu13/bin/x86_64.
    _fake_nvidia_root(monkeypatch, tmp_path, [
        "cudnn/bin/cudnn64_9.dll",
        "cu13/bin/x86_64/cublasLt64_13.dll",
    ])

    device.ensure_nvidia_dll_dirs()
    assert len(registered) == 2


def test_dll_helper_empty_when_no_nvidia(monkeypatch, tmp_path):
    registered: list[str] = []

    def fake_add(path):
        registered.append(path)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(device.os, "add_dll_directory", fake_add)
    _fake_nvidia_root(monkeypatch, tmp_path, [])

    device.ensure_nvidia_dll_dirs()
    assert registered == []


def test_dll_helper_swallows_os_errors(monkeypatch, tmp_path):
    def raising_add(path):
        raise OSError("denied")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(device.os, "add_dll_directory", raising_add)
    _fake_nvidia_root(monkeypatch, tmp_path, ["cudnn/bin/cudnn64_9.dll"])

    device.ensure_nvidia_dll_dirs()  # must not raise


def test_dll_helper_prepends_path(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(device.os, "add_dll_directory", lambda path: None)
    monkeypatch.setenv("PATH", "C:/original")
    _fake_nvidia_root(monkeypatch, tmp_path, ["cudnn/bin/cudnn64_9.dll"])

    device.ensure_nvidia_dll_dirs()
    assert device.os.environ["PATH"].startswith(str(tmp_path / "nvidia/cudnn/bin"))
    assert "C:/original" in device.os.environ["PATH"]


def test_dll_helper_skipped_off_windows(monkeypatch, tmp_path):
    registered: list[str] = []

    def fake_add(path):
        registered.append(path)

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(device.os, "add_dll_directory", fake_add)
    _fake_nvidia_root(monkeypatch, tmp_path, ["cudnn/bin/cudnn64_9.dll"])

    device.ensure_nvidia_dll_dirs()
    assert registered == []
