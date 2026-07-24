"""Deterministic discovery and validation for bundled and user fonts.

Bundled fonts are allow-listed by ``assets/fonts/manifest.json``.  User fonts
live in the application data directory.  During source development the local
``assets/fonts`` directory is also scanned so designers can iterate without
installing fonts into the OS.  System fonts are deliberately never consulted:
rendering must not silently drift between machines.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Literal

from PIL import Image, ImageDraw, ImageFont

from pipeline.config import get_data_dir
from pipeline.languages import SUPPORTED_TARGET_LANGUAGES, VIETNAMESE_REQUIRED

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_BUNDLED_FONT_DIR = _PROJECT_ROOT / "assets" / "fonts"
_MANIFEST_PATH = _BUNDLED_FONT_DIR / "manifest.json"
_FONT_EXTENSIONS = {".ttf", ".otf"}

DIALOGUE_PUNCTUATION = "…\"“”'‘’–—-?!.,:;()[]{}"


@dataclass(frozen=True, slots=True)
class FontProfile:
    id: str
    path: Path
    origin: Literal["bundled", "user", "development"]
    sha256: str
    family: str
    style: str
    roles: tuple[str, ...] = ("dialogue", "narration")
    supported_target_languages: tuple[str, ...] = ()
    vietnamese_supported: bool = False
    punctuation_supported: bool = True
    uppercase_only: bool = False
    distributable: bool = False
    license_id: str = "local-only"
    line_gap_em: float = 0.08
    size_scale: float = 1.0
    stroke_em: float = 0.0

    def public_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["path"] = self.path.name
        return value

    def supports_target_language(self, target_language: str) -> bool:
        return target_language in self.supported_target_languages


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _missing_signature(font: ImageFont.FreeTypeFont) -> tuple[Any, float, bytes]:
    missing = chr(0x10FFFF)
    return (
        font.getbbox(missing),
        round(float(font.getlength(missing)), 4),
        bytes(font.getmask(missing)),
    )


def _glyph_signature(
    font: ImageFont.FreeTypeFont, char: str
) -> tuple[Any, float, bytes]:
    return (
        font.getbbox(char),
        round(float(font.getlength(char)), 4),
        bytes(font.getmask(char)),
    )


def font_supports_characters(path: Path, characters: str) -> bool:
    """Return whether Pillow can render every requested character distinctly."""
    try:
        font = ImageFont.truetype(str(path), 32)
        missing = _missing_signature(font)
        return all(_glyph_signature(font, char) != missing for char in characters)
    except (OSError, ValueError):
        return False


def font_supports_vietnamese(path: Path) -> bool:
    return font_supports_characters(path, VIETNAMESE_REQUIRED)


def font_supported_target_languages(path: Path) -> tuple[str, ...]:
    """Return registry targets whose complete required repertoire is present."""

    return tuple(
        language.code
        for language in SUPPORTED_TARGET_LANGUAGES
        if font_supports_characters(path, language.required_characters)
    )


def _is_uppercase_only(font: ImageFont.FreeTypeFont) -> bool:
    pairs = (("a", "A"), ("e", "E"), ("i", "I"), ("o", "O"), ("u", "U"), ("y", "Y"))
    return all(bytes(font.getmask(lower)) == bytes(font.getmask(upper)) for lower, upper in pairs)


def _smoke_render(path: Path) -> bool:
    try:
        font = ImageFont.truetype(str(path), 32)
        canvas = Image.new("L", (640, 96), 0)
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 8), "Manga Translator 123?!", font=font, fill=255)
        return bool(canvas.getbbox())
    except (OSError, ValueError):
        return False


def _profile_from_path(
    path: Path,
    origin: Literal["bundled", "user", "development"],
    *,
    manifest_entry: dict[str, Any] | None = None,
) -> FontProfile | None:
    if path.suffix.lower() not in _FONT_EXTENSIONS or not path.is_file():
        return None
    if not _smoke_render(path):
        logger.warning("Ignoring font that Pillow cannot render: %s", path)
        return None

    digest = _sha256(path)
    entry = manifest_entry or {}
    expected_hash = str(entry.get("sha256") or "").lower()
    if expected_hash and expected_hash != digest:
        logger.error("Bundled font hash mismatch for %s", path.name)
        return None

    font = ImageFont.truetype(str(path), 32)
    family, style = font.getname()
    # IDs deliberately do not depend on unreliable family/style metadata.
    font_id = f"{origin}:{digest[:16]}"
    punctuation_supported = font_supports_characters(path, DIALOGUE_PUNCTUATION)
    supported_target_languages = font_supported_target_languages(path)
    return FontProfile(
        id=font_id,
        path=path,
        origin=origin,
        sha256=digest,
        family=str(entry.get("family") or family),
        style=str(entry.get("style") or style),
        roles=tuple(entry.get("roles") or ("dialogue", "narration")),
        supported_target_languages=supported_target_languages,
        vietnamese_supported="vi" in supported_target_languages,
        punctuation_supported=punctuation_supported,
        uppercase_only=bool(entry.get("uppercase_only", _is_uppercase_only(font))),
        distributable=bool(entry.get("distributable", False)),
        license_id=str(entry.get("license_id") or "local-only"),
        line_gap_em=float(entry.get("line_gap_em", 0.08)),
        size_scale=float(entry.get("size_scale", 1.0)),
        stroke_em=float(entry.get("stroke_em", 0.0)),
    )


def _manifest_entries() -> list[dict[str, Any]]:
    if not _MANIFEST_PATH.exists():
        return []
    try:
        payload = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.error("Could not read font manifest: %s", exc)
        return []
    entries = payload.get("fonts", []) if isinstance(payload, dict) else []
    return [entry for entry in entries if isinstance(entry, dict)]


def _iter_font_files(directory: Path) -> Iterable[Path]:
    if not directory.exists():
        return ()
    return tuple(
        sorted(
            (
                path
                for path in directory.iterdir()
                if path.is_file() and path.suffix.lower() in _FONT_EXTENSIONS
            ),
            key=lambda path: path.name.casefold(),
        )
    )


@lru_cache(maxsize=1)
def discover_fonts() -> tuple[FontProfile, ...]:
    profiles: list[FontProfile] = []
    seen_paths: set[Path] = set()

    for entry in _manifest_entries():
        if entry.get("bundle") is not True:
            continue
        relative = entry.get("file")
        if not isinstance(relative, str) or not relative:
            continue
        path = (_BUNDLED_FONT_DIR / relative).resolve()
        try:
            path.relative_to(_BUNDLED_FONT_DIR.resolve())
        except ValueError:
            logger.error("Ignoring bundled font outside asset root: %s", relative)
            continue
        license_relative = entry.get("license_file")
        if not isinstance(license_relative, str) or not license_relative:
            logger.error("Bundled font has no license file: %s", relative)
            continue
        license_path = (_BUNDLED_FONT_DIR / license_relative).resolve()
        try:
            license_path.relative_to(_BUNDLED_FONT_DIR.resolve())
        except ValueError:
            logger.error("Ignoring license outside asset root: %s", license_relative)
            continue
        if not license_path.is_file() or license_path.stat().st_size < 100:
            logger.error("Bundled font license is missing or empty: %s", license_relative)
            continue
        profile = _profile_from_path(path, "bundled", manifest_entry=entry)
        if profile is None:
            continue
        if not profile.distributable or profile.license_id in {"", "local-only", "unknown"}:
            logger.error("Bundled font lacks redistributable license metadata: %s", relative)
            continue
        profiles.append(profile)
        seen_paths.add(path)

    user_dir = get_data_dir() / "fonts"
    user_dir.mkdir(parents=True, exist_ok=True)
    for path in _iter_font_files(user_dir):
        profile = _profile_from_path(path.resolve(), "user")
        if profile is not None:
            profiles.append(profile)
            seen_paths.add(path.resolve())

    # Source checkouts treat unmanifested assets as local design fonts.  A
    # frozen release only sees allow-listed bundled files plus app-data fonts.
    if not getattr(sys, "frozen", False):
        for path in _iter_font_files(_BUNDLED_FONT_DIR):
            resolved = path.resolve()
            if resolved in seen_paths:
                continue
            profile = _profile_from_path(resolved, "development")
            if profile is not None:
                profiles.append(profile)

    profiles.sort(key=lambda profile: (profile.origin != "bundled", profile.family.casefold(), profile.id))
    return tuple(profiles)


def clear_font_cache() -> None:
    discover_fonts.cache_clear()


def resolve_font_profile(preferred_id: str = "", *, role: str = "dialogue") -> FontProfile | None:
    profiles = [profile for profile in discover_fonts() if role in profile.roles]
    if preferred_id:
        selected = next((profile for profile in profiles if profile.id == preferred_id), None)
        if selected is not None:
            return selected
        # An explicit metadata/Settings choice is authoritative.  Falling
        # through here would silently change typography after a local font is
        # removed or moved to another machine.
        return None

    # This is a local first-run convenience, not a bundled licensing decision.
    burobu = next(
        (
            profile
            for profile in profiles
            if profile.path.name.casefold() == "yuki-burobu.ttf"
            and profile.origin in {"user", "development"}
        ),
        None,
    )
    if burobu is not None:
        return burobu

    bundled = next((profile for profile in profiles if profile.origin == "bundled"), None)
    if bundled is not None:
        return bundled
    return next(iter(profiles), None)
