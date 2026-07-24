"""Canonical language registry shared by the pipeline, API, and UI.

Only target languages whose rendering repertoire is explicitly described here
are exposed by the application.  Keeping prompt names and glyph requirements in
one place prevents API validation, translation prompts, and font capability
checks from drifting apart.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


SOURCE_LANGUAGE_CODES = ("ja", "en", "ko", "zh")
_BASE_LATIN = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
_DIALOGUE_PUNCTUATION = "…\"“”'‘’–—-?!.,:;()[]{}"

_VI_LOWER = (
    "aàáảãạăằắẳẵặâầấẩẫậ"
    "bcdđ"
    "eèéẻẽẹêềếểễệ"
    "gh"
    "iìíỉĩị"
    "klmnpqrstv"
    "oòóỏõọôồốổỗộơờớởỡợ"
    "uùúủũụưừứửữự"
    "x"
    "yỳýỷỹỵ"
)
VIETNAMESE_REQUIRED = "".join(dict.fromkeys(_VI_LOWER + _VI_LOWER.upper()))


def _required(extra: str = "") -> str:
    return "".join(dict.fromkeys(_BASE_LATIN + _DIALOGUE_PUNCTUATION + extra))


@dataclass(frozen=True, slots=True)
class TargetLanguage:
    code: str
    label: str
    prompt_name: str
    required_characters: str

    def public_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "label": self.label,
            "prompt_name": self.prompt_name,
        }


SUPPORTED_TARGET_LANGUAGES: tuple[TargetLanguage, ...] = (
    TargetLanguage("vi", "Tiếng Việt", "Vietnamese", _required(VIETNAMESE_REQUIRED)),
    TargetLanguage("en", "English", "English", _required()),
    TargetLanguage("es", "Español", "Spanish", _required("áéíóúüñÁÉÍÓÚÜÑ¿¡")),
    TargetLanguage("fr", "Français", "French", _required("àâæçéèêëîïôœùûüÿÀÂÆÇÉÈÊËÎÏÔŒÙÛÜŸ")),
    TargetLanguage("de", "Deutsch", "German", _required("äöüßÄÖÜẞ")),
    TargetLanguage("pt", "Português", "Portuguese", _required("áâãàçéêíóôõúüÁÂÃÀÇÉÊÍÓÔÕÚÜ")),
    TargetLanguage("id", "Bahasa Indonesia", "Indonesian", _required()),
    TargetLanguage("it", "Italiano", "Italian", _required("àèéìíîòóùúÀÈÉÌÍÎÒÓÙÚ")),
)
SUPPORTED_TARGET_LANGUAGE_CODES = tuple(
    language.code for language in SUPPORTED_TARGET_LANGUAGES
)
_TARGETS_BY_CODE = {
    language.code: language for language in SUPPORTED_TARGET_LANGUAGES
}


def _normalized_code(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("language code must be a string")
    return value.strip().lower().replace("_", "-")


def canonical_source_language(value: object) -> str:
    code = _normalized_code(value)
    if code not in SOURCE_LANGUAGE_CODES:
        supported = ", ".join(SOURCE_LANGUAGE_CODES)
        raise ValueError(f"unsupported source language {code!r}; expected one of: {supported}")
    return code


def canonical_target_language(value: object) -> str:
    code = _normalized_code(value)
    if code not in _TARGETS_BY_CODE:
        supported = ", ".join(SUPPORTED_TARGET_LANGUAGE_CODES)
        raise ValueError(f"unsupported target language {code!r}; expected one of: {supported}")
    return code


def get_target_language(value: object) -> TargetLanguage:
    return _TARGETS_BY_CODE[canonical_target_language(value)]


def validate_language_pair(source_language: object, target_language: object) -> tuple[str, str]:
    source = canonical_source_language(source_language)
    target = canonical_target_language(target_language)
    if source == target:
        raise ValueError("source and target languages must be different")
    return source, target


def language_pair_slug(source_language: object, target_language: object) -> str:
    source, target = validate_language_pair(source_language, target_language)
    return f"{source}--{target}"


def chapter_context_relative_path(
    source_language: object, target_language: object
) -> Path:
    return Path("contexts") / f"{language_pair_slug(source_language, target_language)}.json"


def target_language_payloads() -> list[dict[str, Any]]:
    return [language.public_dict() for language in SUPPORTED_TARGET_LANGUAGES]
