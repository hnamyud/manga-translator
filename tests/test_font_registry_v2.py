from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from backend.run_server import _font_smoke_payload
from pipeline import font_registry


def test_bundled_manifest_is_hash_locked_licensed_and_has_text_and_symbol_fonts(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("MANGA_TRANSLATOR_DATA_DIR", str(tmp_path / "data"))
    font_registry.clear_font_cache()
    try:
        fonts = [
            profile for profile in font_registry.discover_fonts()
            if profile.origin == "bundled"
        ]
        assert len(fonts) == 2
        profiles = {profile.path.name: profile for profile in fonts}

        text_profile = profiles["NotoSansCondensed-SemiBold.ttf"]
        assert text_profile.origin == "bundled"
        assert text_profile.distributable is True
        assert text_profile.license_id == "OFL-1.1"
        assert text_profile.vietnamese_supported is True
        assert text_profile.punctuation_supported is True
        assert text_profile.supported_target_languages == (
            "vi",
            "en",
            "es",
            "fr",
            "de",
            "pt",
            "id",
            "it",
        )
        assert text_profile.public_dict()["supported_target_languages"] == (
            "vi",
            "en",
            "es",
            "fr",
            "de",
            "pt",
            "id",
            "it",
        )
        assert text_profile.id == f"bundled:{text_profile.sha256[:16]}"

        symbol_profile = profiles["NotoSansSymbols2-Regular.ttf"]
        assert symbol_profile.origin == "bundled"
        assert symbol_profile.family == "Noto Sans Symbols 2"
        assert symbol_profile.style == "Regular"
        assert symbol_profile.sha256 == (
            "f67f40c65f929f029827ab37cfdc4897dfd9ae3c28d9e98ba46e0d52e39eb97e"
        )
        assert symbol_profile.distributable is True
        assert symbol_profile.license_id == "OFL-1.1"
        assert font_registry.font_supports_characters(symbol_profile.path, "☆♡")
    finally:
        font_registry.clear_font_cache()


def test_manifest_contains_only_explicit_bundle_entries_with_license_files():
    root = Path(__file__).resolve().parents[1] / "assets" / "fonts"
    payload = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    bundled = [entry for entry in payload["fonts"] if entry.get("bundle") is True]
    assert {entry["file"] for entry in bundled} == {
        "NotoSansCondensed-SemiBold.ttf",
        "NotoSansSymbols2-Regular.ttf",
    }
    for entry in bundled:
        assert entry["distributable"] is True
        font_path = root / entry["file"]
        license_path = root / entry["license_file"]
        assert font_path.is_file()
        assert font_registry._sha256(font_path) == entry["sha256"]
        assert license_path.stat().st_size > 100
        assert not entry["file"].casefold().startswith("yuki-")

    symbols = next(
        entry
        for entry in bundled
        if entry["file"] == "NotoSansSymbols2-Regular.ttf"
    )
    symbol_license = (root / symbols["license_file"]).read_text(encoding="utf-8")
    assert symbols["license_id"] == "OFL-1.1"
    assert symbols["source"] == "https://github.com/notofonts/symbols"
    assert (
        "Copyright 2022 The Noto Project Authors "
        "(https://github.com/notofonts/symbols)"
    ) in symbol_license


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


def test_font_smoke_loads_bundled_font(monkeypatch, tmp_path):
    monkeypatch.setenv("MANGA_TRANSLATOR_DATA_DIR", str(tmp_path / "data"))
    font_registry.clear_font_cache()
    try:
        payload = _font_smoke_payload()
        assert payload["status"] == "ok"
        assert payload["font"] == "NotoSansCondensed-SemiBold.ttf"
        assert payload["font_id"].startswith("bundled:")
    finally:
        font_registry.clear_font_cache()


def _fallback_test_profile(
    path: Path,
    *,
    font_id: str,
    family: str,
    sha256: str,
    roles: tuple[str, ...] = ("dialogue", "narration"),
) -> font_registry.FontProfile:
    return font_registry.FontProfile(
        id=font_id,
        path=path,
        origin="development",
        sha256=sha256,
        family=family,
        style="Regular",
        roles=roles,
    )


def test_symbol_fallback_keeps_supported_vietnamese_in_primary(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "assets" / "fonts"
    primary = _fallback_test_profile(
        root / "Yuki-Burobu.ttf",
        font_id="development:yuki-burobu",
        family="Yuki-Burobu",
        sha256="yuki-burobu",
    )
    symbols = _fallback_test_profile(
        root / "NotoSansSymbols2-Regular.ttf",
        font_id="development:noto-symbols-2",
        family="Noto Sans Symbols 2",
        sha256="noto-symbols-2",
    )
    another_symbol_font = _fallback_test_profile(
        root / "Yuki-CDX Starstreak.ttf",
        font_id="development:yuki-starstreak",
        family="Yuki-CDX Starstreak",
        sha256="yuki-starstreak",
    )
    monkeypatch.setattr(
        font_registry,
        "refresh_discovered_fonts",
        lambda: (another_symbol_font, primary, symbols),
    )

    fallback_by_glyph, unresolved = font_registry.resolve_fallback_fonts(
        "Tiếng Việt ☆ và ♡",
        primary,
        role="dialogue",
    )

    assert tuple(fallback_by_glyph) == ("☆", "♡")
    assert {profile.path.name for profile in fallback_by_glyph.values()} == {
        "NotoSansSymbols2-Regular.ttf"
    }
    assert not set("TiếngViệt") & fallback_by_glyph.keys()
    assert unresolved == ()


def test_fallback_prefers_one_font_covering_more_missing_glyphs(monkeypatch, tmp_path):
    primary = _fallback_test_profile(
        tmp_path / "primary.ttf",
        font_id="primary",
        family="Primary",
        sha256="primary",
    )
    alphabetical_first = _fallback_test_profile(
        tmp_path / "alpha.ttf",
        font_id="alpha",
        family="Alpha",
        sha256="alpha",
    )
    broad = _fallback_test_profile(
        tmp_path / "zulu.ttf",
        font_id="zulu",
        family="Zulu",
        sha256="zulu",
    )
    wrong_role = _fallback_test_profile(
        tmp_path / "effects.ttf",
        font_id="effects",
        family="Effects",
        sha256="effects",
        roles=("sfx",),
    )
    supported = {
        "primary.ttf": set(),
        "alpha.ttf": {"☆"},
        "zulu.ttf": {"☆", "♡"},
        "effects.ttf": {"☆", "♡", "⚠"},
    }

    def fake_missing(path: Path, characters: str) -> tuple[str, ...]:
        return tuple(
            char
            for char in dict.fromkeys(characters)
            if char not in supported[path.name]
        )

    monkeypatch.setattr(font_registry, "font_missing_characters", fake_missing)
    monkeypatch.setattr(
        font_registry,
        "refresh_discovered_fonts",
        lambda: (wrong_role, broad, primary, alphabetical_first),
    )

    fallback_by_glyph, unresolved = font_registry.resolve_fallback_fonts(
        "☆♡⚠☆",
        primary,
        role="dialogue",
    )

    assert fallback_by_glyph == {"☆": broad, "♡": broad}
    assert unresolved == ("⚠",)


def test_fallback_refresh_failure_returns_all_missing_glyphs(monkeypatch, tmp_path):
    primary = _fallback_test_profile(
        tmp_path / "primary.ttf",
        font_id="primary",
        family="Primary",
        sha256="primary",
    )
    monkeypatch.setattr(
        font_registry,
        "font_missing_characters",
        lambda _path, characters: tuple(dict.fromkeys(characters)),
    )

    def fail_refresh() -> tuple[font_registry.FontProfile, ...]:
        raise OSError("font directory unavailable")

    monkeypatch.setattr(font_registry, "refresh_discovered_fonts", fail_refresh)

    fallback_by_glyph, unresolved = font_registry.resolve_fallback_fonts(
        "☆ ♡ ☆",
        primary,
    )

    assert fallback_by_glyph == {}
    assert unresolved == ("☆", "♡")


def test_font_catalog_reloads_from_disk_without_rescanning(monkeypatch, tmp_path):
    monkeypatch.setenv("MANGA_TRANSLATOR_DATA_DIR", str(tmp_path / "data"))
    font_registry.clear_font_cache()
    try:
        first = font_registry.discover_fonts()
        assert (tmp_path / "data" / "font_registry_cache.json").is_file()
        font_registry.clear_font_cache()

        def fail_scan(*_args, **_kwargs):
            raise AssertionError("warm cache rescanned fonts")

        monkeypatch.setattr(font_registry, "_profile_from_path", fail_scan)
        second = font_registry.discover_fonts()
        assert second == first
    finally:
        font_registry.clear_font_cache()


def test_font_catalog_invalidates_after_user_font_changes(monkeypatch, tmp_path):
    monkeypatch.setenv("MANGA_TRANSLATOR_DATA_DIR", str(tmp_path / "data"))
    user_font = tmp_path / "data" / "fonts" / "copy.ttf"
    user_font.parent.mkdir(parents=True)
    shutil.copy2(
        Path(__file__).resolve().parents[1] / "assets" / "fonts" / "NotoSansCondensed-SemiBold.ttf",
        user_font,
    )
    font_registry.clear_font_cache()
    try:
        font_registry.discover_fonts()
        original = font_registry._profile_from_path
        scanned = []

        def counted(*args, **kwargs):
            scanned.append(args[0])
            return original(*args, **kwargs)

        monkeypatch.setattr(font_registry, "_profile_from_path", counted)
        stat = user_font.stat()
        os.utime(user_font, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        font_registry.refresh_discovered_fonts()
        assert user_font.resolve() in scanned
    finally:
        font_registry.clear_font_cache()
