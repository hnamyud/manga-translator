from __future__ import annotations

import pytest

from pipeline.languages import (
    SUPPORTED_TARGET_LANGUAGE_CODES,
    canonical_target_language,
    chapter_context_relative_path,
    get_target_language,
    validate_language_pair,
)


def test_target_registry_has_the_initial_supported_languages_in_ui_order():
    assert SUPPORTED_TARGET_LANGUAGE_CODES == (
        "vi",
        "en",
        "es",
        "fr",
        "de",
        "pt",
        "id",
        "it",
    )
    assert get_target_language("fr").prompt_name == "French"


def test_target_codes_are_normalized_but_unsupported_codes_are_rejected():
    assert canonical_target_language(" VI ") == "vi"
    with pytest.raises(ValueError, match="unsupported target language"):
        canonical_target_language("zh")


def test_language_pair_is_distinct_and_has_a_stable_context_path():
    assert validate_language_pair("en", "fr") == ("en", "fr")
    assert chapter_context_relative_path("en", "fr").as_posix() == "contexts/en--fr.json"
    with pytest.raises(ValueError, match="must be different"):
        validate_language_pair("en", "en")
