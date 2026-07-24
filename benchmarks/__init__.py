"""Deterministic benchmark tooling for MangaTranslator.

The package intentionally depends only on the Python standard library and
Pillow so the P0 acceptance suite can run without model downloads, provider
credentials, or GPU support.
"""

from .manifest import (
    BenchmarkCase,
    BenchmarkManifest,
    ManifestError,
    Thresholds,
    load_manifest,
)

__all__ = [
    "BenchmarkCase",
    "BenchmarkManifest",
    "ManifestError",
    "Thresholds",
    "load_manifest",
]
