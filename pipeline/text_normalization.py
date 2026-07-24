"""Stable text normalization shared by OCR and translation stages.

Only presentation-equivalent decorative glyphs are canonicalized here.  The
policy is deliberately narrower than general Unicode normalization: ASCII
punctuation and unrelated symbols remain untouched.
"""

from __future__ import annotations


_STAR_VARIANTS = frozenset(
    {
        "\u2605",  # ★ BLACK STAR
        "\u2606",  # ☆ WHITE STAR
        "\u2729",  # ✩ STRESS OUTLINED WHITE STAR
        "\u272a",  # ✪ CIRCLED WHITE STAR
        "\u272b",  # ✫ OPEN CENTRE BLACK STAR
        "\u272c",  # ✬ BLACK CENTRE WHITE STAR
        "\u272d",  # ✭ OUTLINED BLACK STAR
        "\u272e",  # ✮ HEAVY OUTLINED BLACK STAR
        "\u272f",  # ✯ PINWHEEL STAR
        "\u2730",  # ✰ SHADOWED WHITE STAR
        "\u2b50",  # ⭐ WHITE MEDIUM STAR (emoji-capable)
        "\U0001f31f",  # 🌟 GLOWING STAR
    }
)
_HEART_VARIANTS = frozenset(
    {
        "\u2661",  # ♡ WHITE HEART SUIT
        "\u2665",  # ♥ BLACK HEART SUIT
        "\u2764",  # ❤ HEAVY BLACK HEART (emoji-capable)
    }
)
_PRESENTATION_SELECTORS = frozenset({"\ufe0e", "\ufe0f"})


def canonicalize_decorative_symbols(value: str) -> str:
    """Return *value* with supported stars/hearts in a stable canonical form.

    Every supported star presentation maps to ``☆`` and every supported heart
    presentation maps to ``♡``.  A text/emoji variation selector is removed
    only when it immediately follows one of those mapped symbols; selectors
    belonging to unrelated characters are preserved.
    """

    text = str(value or "")
    normalized: list[str] = []
    previous_was_supported_symbol = False
    for char in text:
        if char in _STAR_VARIANTS:
            normalized.append("\u2606")
            previous_was_supported_symbol = True
            continue
        if char in _HEART_VARIANTS:
            normalized.append("\u2661")
            previous_was_supported_symbol = True
            continue
        if char in _PRESENTATION_SELECTORS and previous_was_supported_symbol:
            previous_was_supported_symbol = False
            continue
        normalized.append(char)
        previous_was_supported_symbol = False
    return "".join(normalized)


__all__ = ["canonicalize_decorative_symbols"]
