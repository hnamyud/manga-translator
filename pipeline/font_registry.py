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
import uuid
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
_font_cache_signature: tuple[tuple[str, int, int], ...] | None = None
_DISK_CACHE_VERSION = 1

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


@lru_cache(maxsize=64)
def _load_font_and_missing_sig(
    path_str: str,
    mtime_ns: int,
    file_size: int,
) -> tuple[ImageFont.FreeTypeFont, tuple[Any, float, bytes]]:
    del mtime_ns, file_size
    font = ImageFont.truetype(path_str, 32)
    return font, _missing_signature(font)


@lru_cache(maxsize=8192)
def _char_is_missing(
    path_str: str,
    mtime_ns: int,
    file_size: int,
    char: str,
) -> bool:
    font, missing = _load_font_and_missing_sig(path_str, mtime_ns, file_size)
    return _glyph_signature(font, char) == missing


def font_missing_characters(path: Path, characters: str) -> tuple[str, ...]:
    """Return distinct characters that Pillow cannot render with ``path``."""

    distinct = tuple(dict.fromkeys(characters))
    if not distinct:
        return ()
    try:
        stat = path.stat()
        path_str = str(path)
        return tuple(
            char
            for char in distinct
            if _char_is_missing(path_str, stat.st_mtime_ns, stat.st_size, char)
        )
    except (OSError, ValueError):
        return distinct


def font_supports_characters(path: Path, characters: str) -> bool:
    """Return whether Pillow can render every requested character distinctly."""
    return not font_missing_characters(path, characters)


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


def _font_inventory_signature() -> tuple[tuple[str, int, int], ...]:
    """Return a cheap fingerprint for files that affect font discovery."""

    user_dir = get_data_dir() / "fonts"
    user_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        *_iter_font_files(_BUNDLED_FONT_DIR),
        *_iter_font_files(user_dir),
    }
    if _MANIFEST_PATH.is_file():
        paths.add(_MANIFEST_PATH)
    paths.update(path for path in _BUNDLED_FONT_DIR.glob("*.txt") if path.is_file())

    signature: list[tuple[str, int, int]] = []
    for path in sorted(paths, key=lambda item: str(item).casefold()):
        try:
            stat = path.stat()
        except OSError:
            continue
        signature.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns))
    return tuple(signature)


def _load_disk_cache(signature: tuple[tuple[str, int, int], ...]) -> tuple[FontProfile, ...] | None:
    path = get_data_dir() / "font_registry_cache.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != _DISK_CACHE_VERSION:
            return None
        if payload.get("signature") != [list(item) for item in signature]:
            return None
        inventory_paths = {path for path, _size, _mtime in signature}
        profiles = []
        for entry in payload["profiles"]:
            entry = dict(entry)
            entry["path"] = Path(entry["path"])
            if str(entry["path"].resolve()) not in inventory_paths or entry["path"].suffix.lower() not in _FONT_EXTENSIONS:
                return None
            for key in ("roles", "supported_target_languages"):
                entry[key] = tuple(entry[key])
            profiles.append(FontProfile(**entry))
        return tuple(profiles)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _save_disk_cache(signature: tuple[tuple[str, int, int], ...], profiles: tuple[FontProfile, ...]) -> None:
    path = get_data_dir() / "font_registry_cache.json"
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps({
            "schema_version": _DISK_CACHE_VERSION,
            "signature": [list(item) for item in signature],
            "profiles": [{**asdict(profile), "path": str(profile.path)} for profile in profiles],
        }, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)
    except OSError as exc:
        logger.warning("Could not save font registry cache: %s", exc)
    finally:
        temporary.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def discover_fonts() -> tuple[FontProfile, ...]:
    global _font_cache_signature

    signature = _font_inventory_signature()
    cached = _load_disk_cache(signature)
    if cached is not None:
        _font_cache_signature = signature
        return cached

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

    # Unmanifested assets remain available for local design work.
    for path in _iter_font_files(_BUNDLED_FONT_DIR):
        resolved = path.resolve()
        if resolved in seen_paths:
            continue
        profile = _profile_from_path(resolved, "development")
        if profile is not None:
            profiles.append(profile)

    profiles.sort(key=lambda profile: (profile.origin != "bundled", profile.family.casefold(), profile.id))
    _font_cache_signature = signature
    result = tuple(profiles)
    _save_disk_cache(signature, result)
    return result


def clear_font_cache() -> None:
    global _font_cache_signature

    discover_fonts.cache_clear()
    _font_cache_signature = None


def refresh_discovered_fonts() -> tuple[FontProfile, ...]:
    """Rescan only when bundled or user font files changed on disk."""

    if _font_cache_signature != _font_inventory_signature():
        discover_fonts.cache_clear()
    return discover_fonts()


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


def compatible_font_profiles(
    characters: str,
    *,
    role: str = "dialogue",
) -> tuple[FontProfile, ...]:
    """Return deterministic registry fonts that cover every requested glyph."""

    required = "".join(
        dict.fromkeys(char for char in characters if not char.isspace())
    )
    return tuple(
        profile
        for profile in discover_fonts()
        if role in profile.roles
        and (not required or font_supports_characters(profile.path, required))
    )


def _fallback_profile_sort_key(profile: FontProfile) -> tuple[Any, ...]:
    """Keep fallback selection stable across discovery and filesystem order."""

    return (
        profile.origin != "bundled",
        profile.family.casefold(),
        profile.style.casefold(),
        profile.path.name.casefold(),
        profile.id,
    )


def _is_primary_font(candidate: FontProfile, primary: FontProfile) -> bool:
    if candidate.id == primary.id:
        return True
    if primary.sha256 and candidate.sha256 == primary.sha256:
        return True
    try:
        return candidate.path.resolve() == primary.path.resolve()
    except OSError:
        return candidate.path == primary.path


def resolve_fallback_fonts(
    text: str,
    primary: FontProfile,
    *,
    role: str = "dialogue",
) -> tuple[dict[str, FontProfile], tuple[str, ...]]:
    """Resolve registry fallbacks only for glyphs missing from ``primary``.

    The mapping contains one entry per distinct, non-whitespace missing glyph,
    in source-text order.  Selection is a deterministic greedy set cover: a
    single profile that covers more of the remaining glyphs wins before the
    registry's stable font order is considered.  Glyphs that no eligible font
    can render are returned separately so callers can fail closed rather than
    silently drawing a replacement box.
    """

    required = "".join(
        dict.fromkeys(char for char in text if not char.isspace())
    )
    missing = font_missing_characters(primary.path, required)
    if not missing:
        return {}, ()

    try:
        candidates = tuple(
            sorted(
                (
                    profile
                    for profile in refresh_discovered_fonts()
                    if role in profile.roles
                    and not _is_primary_font(profile, primary)
                ),
                key=_fallback_profile_sort_key,
            )
        )
    except (OSError, ValueError) as exc:
        logger.warning("Could not refresh fonts for glyph fallback: %s", exc)
        return {}, missing

    remaining = list(missing)
    selected_by_glyph: dict[str, FontProfile] = {}
    while remaining:
        best_profile: FontProfile | None = None
        best_coverage: tuple[str, ...] = ()
        requested = "".join(remaining)

        for profile in candidates:
            unsupported = set(font_missing_characters(profile.path, requested))
            coverage = tuple(char for char in remaining if char not in unsupported)
            if len(coverage) > len(best_coverage):
                best_profile = profile
                best_coverage = coverage

        if best_profile is None or not best_coverage:
            break

        for char in best_coverage:
            selected_by_glyph[char] = best_profile
        covered = set(best_coverage)
        remaining = [char for char in remaining if char not in covered]
        candidates = tuple(
            profile for profile in candidates if profile != best_profile
        )

    fallback_by_glyph = {
        char: selected_by_glyph[char]
        for char in missing
        if char in selected_by_glyph
    }
    unresolved = tuple(char for char in missing if char not in selected_by_glyph)
    return fallback_by_glyph, unresolved
