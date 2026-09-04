"""
device.py — Single source of truth for ML runtime device selection.

Auto-detects CUDA availability once per process and produces a DevicePlan
consumed by every model-loading site (EasyOCR, MangaOcr, ONNX detection,
IOPaint).  Probe failures always degrade to CPU — this module never raises.

Optional env override for debugging/headless runs:
    MANGA_TRANSLATOR_DEVICE=cpu   force the CPU plan without probing
    MANGA_TRANSLATOR_DEVICE=cuda  same as unset (probe, fall back safely)
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

DEVICE_ENV_VAR = "MANGA_TRANSLATOR_DEVICE"

# NVIDIA pip wheels place their DLLs in varying layouts across CUDA
# generations (nvidia/<lib>/bin for cu12, nvidia/cu13/bin/x86_64 for CUDA 13
# Windows wheels).  We scan every directory under <site-packages>/nvidia
# that actually contains shared libraries.

_PREFERRED_PROVIDERS = ("CUDAExecutionProvider", "CPUExecutionProvider")


@dataclass(frozen=True)
class DevicePlan:
    torch_device: str
    easyocr_gpu: bool
    manga_ocr_force_cpu: bool
    onnx_providers: tuple[str, ...]
    iopaint_device: str
    gpu_available: bool
    detail: str


def filter_onnx_providers(available: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Pick preferred providers from *available*, CPU always last-resort."""
    providers = tuple(p for p in _PREFERRED_PROVIDERS if p in available)
    return providers or ("CPUExecutionProvider",)


_dll_dirs_registered = False


def ensure_nvidia_dll_dirs() -> None:
    """Register NVIDIA pip-wheel DLL directories (Windows, idempotent).

    add_dll_directory covers LoadLibraryEx-style loads; onnxruntime loads
    its CUDA provider with a plain LoadLibrary which only searches PATH, so
    the directories are prepended there as well.
    """
    global _dll_dirs_registered
    if _dll_dirs_registered or sys.platform != "win32":
        return
    dirs = _nvidia_dll_dirs()
    for directory in dirs:
        try:
            os.add_dll_directory(directory)
            logger.debug("Registered DLL directory: %s", directory)
        except OSError as exc:
            logger.debug("Could not register DLL directory %s: %s", directory, exc)
    if dirs:
        os.environ["PATH"] = os.pathsep.join([*map(str, dirs), os.environ.get("PATH", "")])
    _dll_dirs_registered = True


def _nvidia_dll_dirs() -> list[str]:
    """Return every directory under <site-packages>/nvidia holding DLLs."""
    root = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
    if not root.is_dir():
        return []
    return sorted({dll.parent for dll in root.glob("**/*.dll")})


def _cpu_plan(reason: str, available_providers: tuple[str, ...]) -> DevicePlan:
    return DevicePlan(
        torch_device="cpu",
        easyocr_gpu=False,
        manga_ocr_force_cpu=True,
        onnx_providers=filter_onnx_providers(available_providers),
        iopaint_device="cpu",
        gpu_available=False,
        detail=f"cpu: {reason}",
    )


def _probe() -> DevicePlan:
    ensure_nvidia_dll_dirs()

    override = os.getenv(DEVICE_ENV_VAR, "").strip().lower()
    available_providers: tuple[str, ...] = ()
    try:
        import onnxruntime as _ort

        available_providers = tuple(_ort.get_available_providers())
    except Exception:
        available_providers = ()

    if override == "cpu":
        return _cpu_plan(
            "forced by MANGA_TRANSLATOR_DEVICE=cpu", ("CPUExecutionProvider",)
        )

    reason = "no CUDA"
    gpu_name = ""
    torch_cuda = False
    try:
        import torch

        if torch.cuda.is_available():
            # Cheap sanity check: catches broken drivers/DLL states that
            # is_available() alone misses.
            torch.zeros(1, device="cuda")
            torch_cuda = True
            try:
                gpu_name = torch.cuda.get_device_name(0)
            except Exception:
                gpu_name = ""
        else:
            reason = "torch.cuda.is_available() is False"
    except Exception as exc:
        reason = f"CUDA probe failed: {exc}"

    if torch_cuda:
        return DevicePlan(
            torch_device="cuda",
            easyocr_gpu=True,
            manga_ocr_force_cpu=False,
            onnx_providers=filter_onnx_providers(available_providers),
            iopaint_device="cuda",
            gpu_available=True,
            detail=f"cuda: {gpu_name or 'NVIDIA GPU'}",
        )
    return _cpu_plan(reason, available_providers)


_plan: DevicePlan | None = None


def resolve_device() -> DevicePlan:
    """Return the cached DevicePlan, probing on first call. Never raises."""
    global _plan
    if _plan is None:
        try:
            _plan = _probe()
        except Exception as exc:  # belt-and-braces: probe must not crash callers
            _plan = _cpu_plan(f"resolver error: {exc}", ())
        logger.info("Device plan: %s (ONNX providers: %s)",
                    _plan.detail, ", ".join(_plan.onnx_providers) or "none")
    return _plan
