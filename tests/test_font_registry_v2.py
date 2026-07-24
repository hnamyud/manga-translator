from __future__ import annotations

import json
from pathlib import Path

from backend.run_server import _font_smoke_payload
from pipeline import font_registry


def test_bundled_manifest_is_hash_locked_licensed_and_vietnamese_complete(monkeypatch, tmp_path):
    monkeypatch.setenv("MANGA_TRANSLATOR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(font_registry.sys, "frozen", True, raising=False)
    font_registry.clear_font_cache()
    try:
        fonts = font_registry.discover_fonts()
        assert len(fonts) == 1
        profile = fonts[0]
        assert profile.origin == "bundled"
        assert profile.path.name == "NotoSansCondensed-SemiBold.ttf"
        assert profile.distributable is True
        assert profile.license_id == "OFL-1.1"
        assert profile.vietnamese_supported is True
        assert profile.punctuation_supported is True
        assert profile.supported_target_languages == (
            "vi",
            "en",
            "es",
            "fr",
            "de",
            "pt",
            "id",
            "it",
        )
        assert profile.public_dict()["supported_target_languages"] == (
            "vi",
            "en",
            "es",
            "fr",
            "de",
            "pt",
            "id",
            "it",
        )
        assert profile.id == f"bundled:{profile.sha256[:16]}"
    finally:
        font_registry.clear_font_cache()


def test_manifest_contains_only_explicit_bundle_entries_with_license_files():
    root = Path(__file__).resolve().parents[1] / "assets" / "fonts"
    payload = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    bundled = [entry for entry in payload["fonts"] if entry.get("bundle") is True]
    assert bundled
    for entry in bundled:
        assert entry["distributable"] is True
        assert (root / entry["file"]).is_file()
        assert (root / entry["license_file"]).stat().st_size > 100
        assert not entry["file"].casefold().startswith("yuki-")


def test_explicit_missing_font_id_does_not_silently_fallback(monkeypatch, tmp_path):
    monkeypatch.setenv("MANGA_TRANSLATOR_DATA_DIR", str(tmp_path / "data"))
    font_registry.clear_font_cache()
    try:
        assert font_registry.resolve_font_profile("user:missing", role="dialogue") is None
    finally:
        font_registry.clear_font_cache()


def test_renderable_font_is_not_rejected_only_for_missing_vietnamese(monkeypatch):
    path = (
        Path(__file__).resolve().parents[1]
        / "assets"
        / "fonts"
        / "NotoSansCondensed-SemiBold.ttf"
    )
    monkeypatch.setattr(
        font_registry,
        "font_supported_target_languages",
        lambda _path: ("en",),
    )
    profile = font_registry._profile_from_path(path, "development")

    assert profile is not None
    assert profile.vietnamese_supported is False
    assert profile.supported_target_languages == ("en",)


def test_frozen_build_font_smoke_loads_bundled_font(monkeypatch, tmp_path):
    monkeypatch.setenv("MANGA_TRANSLATOR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(font_registry.sys, "frozen", True, raising=False)
    font_registry.clear_font_cache()
    try:
        payload = _font_smoke_payload()
        assert payload["status"] == "ok"
        assert payload["font"] == "NotoSansCondensed-SemiBold.ttf"
        assert payload["font_id"].startswith("bundled:")
    finally:
        font_registry.clear_font_cache()
