from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import pytest

from pipeline.mask_codec import encode_mask
from pipeline.models import Region, TextSpan
from pipeline.ocr import classify_recognized_regions, recognize_regions
from pipeline.paddle_ocr import PaddleOcrInferenceError, PaddleOcrUnavailableError
from pipeline.text_normalization import canonicalize_decorative_symbols


def test_recognize_regions_crops_text_box_and_sets_source_text(tmp_path: Path):
    image_path = tmp_path / "001.png"
    Image.new("RGB", (100, 100), "white").save(image_path)
    region = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(10, 20, 60, 70),
        polygon=((10, 20), (60, 20), (60, 70), (10, 70)),
        text_boxes=((10, 20, 60, 70),),
        confidence=0.82,
    )

    seen_sizes = []

    def fake_recognizer(crop):
        seen_sizes.append(crop.size)
        return "待って"

    recognized = recognize_regions(image_path, [region], source_lang="ja", recognizer=fake_recognizer)

    assert seen_sizes == [(50, 50)]
    assert recognized[0].source_text == "待って"
    assert recognized[0].confidence == 0.82


def test_decorative_symbol_normalization_is_conservative():
    assert canonicalize_decorative_symbols(
        "星★☆✩\ufe0f⭐🌟 心♥\ufe0f❤♡"
    ) == "星☆☆☆☆☆ 心♡♡♡"
    assert canonicalize_decorative_symbols("A*B ※ ○ ☀\ufe0f") == "A*B ※ ○ ☀\ufe0f"


def test_recognize_regions_canonicalizes_symbols_before_spans_and_audits(
    tmp_path: Path,
):
    image_path = tmp_path / "symbols.png"
    Image.new("RGB", (100, 100), "white").save(image_path)
    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(10, 10, 90, 90),
        polygon=((10, 10), (90, 10), (90, 90), (10, 90)),
        text_boxes=((20, 20, 80, 80),),
    )

    result = recognize_regions(
        image_path,
        [region],
        source_lang="ja",
        recognizer=lambda _crop: "きらり✩\ufe0f★⭐ ときめき♥\ufe0f❤♡",
    )[0]

    assert result.source_text == "きらり☆☆☆ ときめき♡♡♡"
    assert result.spans[0].text == result.source_text
    assert result.render["ocr"]["symbol_normalization"] == {
        "policy": "canonical_star_heart_v1",
        "changes": [
            {
                "span_id": "p001_b001:span:001",
                "raw": "きらり✩\ufe0f★⭐ ときめき♥\ufe0f❤♡",
                "canonical": "きらり☆☆☆ ときめき♡♡♡",
            }
        ],
    }


def test_recognize_regions_keeps_empty_text_with_zero_confidence(tmp_path: Path):
    image_path = tmp_path / "001.png"
    Image.new("RGB", (100, 100), "white").save(image_path)
    region = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(10, 20, 60, 70),
        polygon=((10, 20), (60, 20), (60, 70), (10, 70)),
        text_boxes=((10, 20, 60, 70),),
        confidence=0.73,
    )

    recognized = recognize_regions(image_path, [region], source_lang="ja", recognizer=lambda crop: "  ")

    assert recognized[0].source_text == ""
    assert recognized[0].confidence == 0.73
    assert recognized[0].processing_state == "review"
    assert recognized[0].review_reasons == ["ocr_empty"]


def test_recognize_regions_ocrs_each_text_box_in_order_and_joins_text(tmp_path: Path):
    image_path = tmp_path / "001.png"
    Image.new("RGB", (100, 100), "white").save(image_path)
    region = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(10, 20, 80, 70),
        polygon=((10, 20), (80, 20), (80, 70), (10, 70)),
        text_boxes=((10, 20, 30, 70), (40, 20, 80, 70)),
        confidence=0.88,
    )

    seen_sizes = []
    texts = iter((" 前半 ", "後半 "))

    def fake_recognizer(crop):
        seen_sizes.append(crop.size)
        return next(texts)

    recognized = recognize_regions(image_path, [region], source_lang="ja", recognizer=fake_recognizer)

    assert seen_sizes == [(40, 50), (20, 50)]
    assert recognized[0].source_text == "前半後半"
    assert recognized[0].confidence == 0.88


def test_recognize_regions_skips_bbox_when_text_boxes_missing(tmp_path: Path):
    image_path = tmp_path / "001.png"
    Image.new("RGB", (100, 100), "white").save(image_path)
    region = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(10, 20, 60, 70),
        polygon=((10, 20), (60, 20), (60, 70), (10, 70)),
    )

    seen_sizes = []

    def fake_recognizer(crop):
        seen_sizes.append(crop.size)
        return "bbox"

    recognized = recognize_regions(image_path, [region], source_lang="ja", recognizer=fake_recognizer)

    assert seen_sizes == []
    assert recognized[0].source_text == ""


def test_recognize_regions_allows_explicit_bbox_ocr(tmp_path: Path):
    image_path = tmp_path / "bbox.png"
    Image.new("RGB", (100, 100), "white").save(image_path)
    region = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(10, 20, 60, 70),
        render={"allow_bbox_ocr": True},
    )
    seen_sizes = []

    def fake_recognizer(crop):
        seen_sizes.append(crop.size)
        return "bbox"

    recognized = recognize_regions(image_path, [region], recognizer=fake_recognizer)

    assert seen_sizes == [(50, 50)]
    assert recognized[0].source_text == "bbox"


def test_recognize_regions_uses_non_ja_recognizer_and_strips_joined_output(monkeypatch, tmp_path: Path):
    image_path = tmp_path / "001.png"
    Image.new("RGB", (100, 100), "white").save(image_path)
    region = Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(10, 20, 80, 70),
        polygon=((10, 20), (80, 20), (80, 70), (10, 70)),
        # Deliberately reversed: English OCR must normalize a row to LTR.
        text_boxes=((40, 20, 80, 70), (10, 20, 30, 70)),
        confidence=0.79,
    )

    calls = []
    reader_options = []

    class FakeReader:
        def readtext(self, image, detail=0, paragraph=True):
            calls.append((image.shape[:2], detail, paragraph))
            if len(calls) == 1:
                return [
                    ([(10, 0), (20, 0), (20, 10), (10, 10)], "world", 0.7),
                    # EasyOCR ordering is not authoritative.  Return the left
                    # token second and require the recognizer to restore LTR.
                    ([(0, 0), (10, 0), (10, 10), (0, 10)], " hello ", 0.9),
                ]
            return []

    def fake_reader(lang, detector=False):
        reader_options.append((lang, detector))
        return FakeReader()

    monkeypatch.setattr("pipeline.state.get_easyocr_reader", fake_reader)
    monkeypatch.setattr(
        "pipeline.ocr.load",
        lambda: {"ocr": {"english": {"provider": "easyocr"}}},
    )

    recognized = recognize_regions(image_path, [region], source_lang="en")

    assert calls == [((50, 20), 1, False), ((50, 40), 1, False)]
    assert reader_options == [("en", True)]
    assert recognized[0].source_text == "hello world"
    assert recognized[0].confidence == 0.79
    assert recognized[0].spans[0].ocr_confidence == 0.8
    assert recognized[0].spans[1].ocr_confidence is None


def _english_test_region() -> Region:
    return Region(
        id="p001_t001",
        numeric_id=1,
        type="ambient",
        bbox=(10, 20, 80, 70),
        polygon=((10, 20), (80, 20), (80, 70), (10, 70)),
        text_boxes=((10, 20, 80, 70),),
        confidence=0.79,
    )


def test_english_default_uses_paddle_and_records_runtime_metadata(monkeypatch, tmp_path: Path):
    image_path = tmp_path / "paddle.png"
    Image.new("RGB", (100, 100), "white").save(image_path)

    class FakeRuntime:
        def recognize(self, crop):
            assert crop.size == (70, 50)
            return SimpleNamespace(text="Don't stop!", confidence=0.91)

    monkeypatch.setattr(
        "pipeline.ocr.load",
        lambda: {
            "ocr": {
                "english": {
                    "provider": "paddleocr",
                    "runtime": "onnxruntime",
                    "recognizer_model": "en_PP-OCRv5_mobile_rec",
                    "fallback_provider": "easyocr",
                }
            }
        },
    )
    runtime_options = {}

    def get_runtime(**kwargs):
        runtime_options.update(kwargs)
        return FakeRuntime()

    monkeypatch.setattr("pipeline.state.get_paddle_ocr_runtime", get_runtime)

    result = recognize_regions(image_path, [_english_test_region()], source_lang="en")[0]

    assert result.source_text == "Don't stop!"
    assert result.spans[0].ocr_confidence == 0.91
    assert result.processing_state == "ready"
    assert result.render["ocr"] == {
        "engine": "paddleocr",
        "model": "en_PP-OCRv5_mobile_rec",
        "runtime": "onnxruntime",
        "language": "en",
    }
    assert runtime_options == {
        "detector_model_name": "PP-OCRv5_mobile_det",
        "recognizer_model_name": "en_PP-OCRv5_mobile_rec",
        "engine": "onnxruntime",
        "device": "cpu",
    }


def test_empty_paddle_result_does_not_fallback_to_easyocr(monkeypatch, tmp_path: Path):
    image_path = tmp_path / "empty-paddle.png"
    Image.new("RGB", (100, 100), "white").save(image_path)

    class FakeRuntime:
        def recognize(self, crop):
            return SimpleNamespace(text="", confidence=0.12)

    monkeypatch.setattr(
        "pipeline.ocr.load",
        lambda: {"ocr": {"english": {"provider": "paddleocr"}}},
    )
    monkeypatch.setattr(
        "pipeline.state.get_paddle_ocr_runtime", lambda **_kwargs: FakeRuntime()
    )
    monkeypatch.setattr(
        "pipeline.state.get_easyocr_reader",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("empty Paddle output must not invoke EasyOCR")
        ),
    )

    result = recognize_regions(image_path, [_english_test_region()], source_lang="en")[0]

    assert result.source_text == ""
    assert result.review_reasons == ["ocr_empty"]
    assert result.render["ocr"]["engine"] == "paddleocr"
    assert "fallback_reason" not in result.render["ocr"]


def test_paddle_runtime_error_uses_explicit_easyocr_fallback_and_marks_review(
    monkeypatch, tmp_path: Path
):
    image_path = tmp_path / "fallback.png"
    Image.new("RGB", (100, 100), "white").save(image_path)

    class BrokenRuntime:
        def recognize(self, crop):
            raise PaddleOcrInferenceError("ORT session failed")

    class FakeReader:
        def readtext(self, image, detail=1, paragraph=False):
            return [([(0, 0), (60, 0), (60, 20), (0, 20)], "fallback", 0.81)]

    monkeypatch.setattr(
        "pipeline.ocr.load",
        lambda: {
            "ocr": {
                "english": {
                    "provider": "paddleocr",
                    "fallback_provider": "easyocr",
                }
            }
        },
    )
    monkeypatch.setattr(
        "pipeline.state.get_paddle_ocr_runtime", lambda **_kwargs: BrokenRuntime()
    )
    monkeypatch.setattr(
        "pipeline.state.get_easyocr_reader", lambda lang, detector=True: FakeReader()
    )

    result = recognize_regions(image_path, [_english_test_region()], source_lang="en")[0]

    assert result.source_text == "fallback"
    assert result.processing_state == "review"
    assert result.review_reasons == ["ocr_fallback"]
    assert result.render["ocr"]["engine"] == "easyocr"
    assert "ORT session failed" in result.render["ocr"]["fallback_reason"]


def test_paddle_initialization_error_falls_back_and_preserves_reason(
    monkeypatch, tmp_path: Path
):
    image_path = tmp_path / "initialization-fallback.png"
    Image.new("RGB", (100, 100), "white").save(image_path)

    class FakeReader:
        def readtext(self, _image, detail=1, paragraph=False):
            return [([(0, 0), (60, 0), (60, 20), (0, 20)], "fallback", 0.81)]

    monkeypatch.setattr(
        "pipeline.ocr.load",
        lambda: {"ocr": {"english": {"provider": "paddleocr"}}},
    )
    monkeypatch.setattr(
        "pipeline.state.get_paddle_ocr_runtime",
        lambda **_kwargs: (_ for _ in ()).throw(
            PaddleOcrUnavailableError("bundled model missing")
        ),
    )
    monkeypatch.setattr(
        "pipeline.state.get_easyocr_reader",
        lambda _lang, detector=True: FakeReader(),
    )

    result = recognize_regions(
        image_path,
        [_english_test_region()],
        source_lang="en",
    )[0]

    assert result.source_text == "fallback"
    assert result.review_reasons == ["ocr_fallback"]
    assert "PaddleOCR initialization failed" in result.render["ocr"]["fallback_reason"]
    assert "bundled model missing" in result.render["ocr"]["fallback_reason"]


def test_non_paddle_recognition_error_is_not_hidden_by_easyocr_fallback(
    monkeypatch, tmp_path: Path
):
    image_path = tmp_path / "programming-error.png"
    Image.new("RGB", (100, 100), "white").save(image_path)

    class BrokenRuntime:
        def recognize(self, _crop):
            raise RuntimeError("adapter contract bug")

    monkeypatch.setattr(
        "pipeline.ocr.load",
        lambda: {"ocr": {"english": {"provider": "paddleocr"}}},
    )
    monkeypatch.setattr(
        "pipeline.state.get_paddle_ocr_runtime",
        lambda **_kwargs: BrokenRuntime(),
    )
    monkeypatch.setattr(
        "pipeline.state.get_easyocr_reader",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("non-Paddle errors must not invoke EasyOCR")
        ),
    )

    with pytest.raises(RuntimeError, match="adapter contract bug"):
        recognize_regions(image_path, [_english_test_region()], source_lang="en")


def test_recognize_regions_runs_ocr_for_review_region(tmp_path: Path):
    image_path = tmp_path / "review.png"
    Image.new("RGB", (100, 100), "white").save(image_path)
    region = Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(10, 10, 90, 90),
        polygon=((10, 10), (90, 10), (90, 90), (10, 90)),
        text_boxes=((30, 20, 60, 70),),
        confidence=0.61,
        processing_state="review",
        review_reasons=["low_confidence"],
    )

    recognized = recognize_regions(
        image_path,
        [region],
        recognizer=lambda crop: "確認",
    )

    assert recognized[0].source_text == "確認"
    assert recognized[0].confidence == 0.61
    assert recognized[0].processing_state == "review"
    assert recognized[0].review_reasons == ["low_confidence"]


def _japanese_region_with_spans(spans: tuple[TextSpan, ...]) -> Region:
    return Region(
        id="p001_b001",
        numeric_id=1,
        type="dialogue",
        bbox=(5, 5, 110, 145),
        polygon=((5, 5), (110, 5), (110, 145), (5, 145)),
        spans=spans,
        source_text="".join(span.text for span in spans),
        confidence=0.9,
    )


@pytest.mark.parametrize("symbol", ["☆", "♡"])
def test_post_ocr_keeps_small_aligned_terminal_symbol_span(symbol: str):
    image = np.full((160, 120, 3), 255, dtype=np.uint8)
    main = TextSpan(
        id="p001_b001:span:001",
        bbox=(60, 20, 90, 110),
        text="ねじるわよ",
        confidence=0.9,
        reading_order=1,
    )
    terminal = TextSpan(
        id="p001_b001:span:002",
        bbox=(63, 113, 85, 135),
        text=symbol,
        confidence=0.9,
        reading_order=2,
    )
    region = _japanese_region_with_spans((main, terminal))

    result = classify_recognized_regions(image, [region], "ja")[0]

    assert result.source_text == f"ねじるわよ{symbol}"
    assert result.spans == (main, terminal)
    assert "preserved_decorations" not in result.render


def test_post_ocr_excludes_small_off_lane_symbol_span_and_preserves_pixels():
    image = np.full((160, 120, 3), 255, dtype=np.uint8)
    main = TextSpan(
        id="p001_b001:span:001",
        bbox=(60, 20, 90, 110),
        text="台詞",
        confidence=0.9,
        reading_order=1,
    )
    decoration = TextSpan(
        id="p001_b001:span:002",
        bbox=(10, 120, 20, 130),
        text="✩",
        confidence=0.9,
        reading_order=2,
    )
    region = _japanese_region_with_spans((main, decoration))

    result = classify_recognized_regions(image, [region], "ja")[0]

    assert result.source_text == "台詞"
    assert result.spans == (main,)
    assert result.text_boxes == (main.bbox,)
    assert result.render["decoration_exclusion_boxes"] == [[10, 120, 20, 130]]
    assert result.render["obstacle_boxes"] == [[10, 120, 20, 130]]
    assert result.render["preserved_decorations"] == [
        {
            "id": "p001_b001:decoration:001",
            "source_span_id": "p001_b001:span:002",
            "bbox": [10, 120, 20, 130],
            "source_text": "✩",
            "classification": "ambient_decoration",
            "reason": "isolated_small_off_lane_span",
            "origin": "detector_span",
            "preserve_source_pixels": True,
            "excluded_from_ocr": True,
            "excluded_from_inpaint": True,
        }
    ]


def test_post_ocr_coarse_box_records_corner_component_without_fabricating_span():
    image = np.full((170, 140, 3), 255, dtype=np.uint8)
    for top in (30, 70, 110):
        cv2.rectangle(image, (40, top), (55, top + 20), (0, 0, 0), -1)
    # Small off-lane structural/art fragment touches the OCR box's lower-right
    # corner.  There is no character-level OCR geometry for it.
    cv2.rectangle(image, (116, 140), (119, 149), (0, 0, 0), -1)
    span = TextSpan(
        id="p001_b001:span:001",
        bbox=(20, 20, 120, 150),
        text="縦書き本文",
        confidence=0.9,
        reading_order=1,
    )
    region = _japanese_region_with_spans((span,))

    result = classify_recognized_regions(image, [region], "ja")[0]

    assert result.source_text == "縦書き本文"
    assert result.spans == (span,)
    assert result.render["decoration_exclusion_boxes"] == [[116, 140, 120, 150]]
    assert result.render["obstacle_boxes"] == [[116, 140, 120, 150]]
    item = result.render["preserved_decorations"][0]
    assert item["origin"] == "connected_component"
    assert item["excluded_from_ocr"] is False
    assert item["ocr_exclusion"] == "not_feasible_for_coarse_span"


def _recognized_english_region(
    *,
    text: str,
    region_type: str = "sfx",
    bbox=(10, 10, 90, 70),
    onnx: float = 0.75,
    easyocr: float = 0.0,
    paddleocr: float = 0.0,
    ocr: float = 0.85,
    reasons=(),
) -> Region:
    evidence = {"onnx": onnx}
    if easyocr:
        evidence["easyocr"] = easyocr
    if paddleocr:
        evidence["paddleocr"] = paddleocr
    return Region(
        id="p001_t001",
        numeric_id=1,
        type=region_type,
        bbox=bbox,
        polygon=((bbox[0], bbox[1]), (bbox[2], bbox[1]),
                 (bbox[2], bbox[3]), (bbox[0], bbox[3])),
        text_boxes=(bbox,),
        spans=(
            TextSpan(
                id="p001_t001:span:001",
                bbox=bbox,
                text=text,
                confidence=onnx,
                ocr_confidence=ocr,
                reading_order=1,
            ),
        ),
        source_text=text,
        confidence=onnx,
        processing_state="review" if reasons else "ready",
        review_reasons=list(reasons),
        render={"detection_evidence": evidence},
    )


def test_post_ocr_three_word_english_caption_is_ambient_even_when_visually_large():
    image = np.full((100, 120, 3), 255, dtype=np.uint8)
    region = _recognized_english_region(text="I AM READY", bbox=(5, 5, 115, 90))

    result = classify_recognized_regions(image, [region], "en")[0]

    assert result.type == "ambient"
    assert result.processing_state == "ready"
    assert result.review_reasons == []
    assert result.render_polygon
    assert result.render["post_ocr_classification"]["evidence_ready"] is True
    assert result.render["post_ocr_classification"]["destructive_processing_ready"] is True


def test_post_ocr_two_word_end_caption_is_ambient_even_when_visually_large():
    image = np.full((100, 120, 3), 255, dtype=np.uint8)
    region = _recognized_english_region(text="THE END", bbox=(5, 5, 115, 90))

    result = classify_recognized_regions(image, [region], "en")[0]

    assert result.type == "ambient"
    assert result.processing_state == "ready"
    assert result.review_reasons == []


def test_post_ocr_known_sfx_word_without_visual_evidence_is_ambient_review():
    image = np.full((200, 200, 3), 255, dtype=np.uint8)
    region = _recognized_english_region(text="BOOM", bbox=(80, 80, 120, 105))

    result = classify_recognized_regions(image, [region], "en")[0]

    assert result.type == "ambient"
    assert result.processing_state == "review"
    assert result.review_reasons == ["ambient_sfx_ambiguous"]
    assert result.render["post_ocr_classification"]["role"] == "ambiguous"
    assert result.render["post_ocr_classification"]["review_translation_candidate"] is False


def test_post_ocr_short_dense_display_glyph_is_sfx():
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    image[10:70, 10:90] = 0
    region = _recognized_english_region(text="BOOM", bbox=(10, 10, 90, 70))

    result = classify_recognized_regions(image, [region], "en")[0]

    assert result.type == "sfx"
    assert result.processing_state == "ready"
    assert result.render_polygon == ()
    assert result.render["post_ocr_classification"]["role"] == "sfx"
    assert result.render["post_ocr_classification"]["review_translation_candidate"] is False


def test_post_ocr_prose_below_evidence_gate_is_ambient_review():
    image = np.full((100, 120, 3), 255, dtype=np.uint8)
    region = _recognized_english_region(text="THERE IS NOTHING", onnx=0.65)

    result = classify_recognized_regions(image, [region], "en")[0]

    assert result.type == "ambient"
    assert result.processing_state == "review"
    assert "low_confidence" in result.review_reasons
    assert "ambient_sfx_ambiguous" not in result.review_reasons
    assert result.render["post_ocr_classification"] == {
        "role": "prose",
        "clear_prose": True,
        "review_translation_candidate": True,
        "evidence_ready": False,
        "destructive_processing_ready": False,
    }


def test_post_ocr_easyocr_corroboration_promotes_onnx_prose():
    image = np.full((100, 120, 3), 255, dtype=np.uint8)
    region = _recognized_english_region(
        text="THERE IS NOTHING",
        onnx=0.58,
        easyocr=0.82,
        ocr=0.40,
    )

    result = classify_recognized_regions(image, [region], "en")[0]

    assert result.type == "ambient"
    assert result.processing_state == "ready"


def test_post_ocr_paddle_corroboration_promotes_onnx_prose():
    image = np.full((100, 120, 3), 255, dtype=np.uint8)
    region = _recognized_english_region(
        text="THERE IS NOTHING",
        onnx=0.58,
        paddleocr=0.82,
        ocr=0.40,
    )

    result = classify_recognized_regions(image, [region], "en")[0]

    assert result.type == "ambient"
    assert result.processing_state == "ready"


def test_post_ocr_fallback_only_prose_stays_review_only():
    image = np.full((100, 120, 3), 255, dtype=np.uint8)
    region = _recognized_english_region(
        text="THERE IS NOTHING",
        easyocr=0.90,
        reasons=("fallback_detection",),
    )

    result = classify_recognized_regions(image, [region], "en")[0]

    assert result.type == "ambient"
    assert result.processing_state == "review"
    assert "fallback_detection" in result.review_reasons


def test_post_ocr_exact_corroboration_boundary_clears_provisional_low_confidence():
    image = np.full((100, 120, 3), 255, dtype=np.uint8)
    region = _recognized_english_region(
        text="THERE IS NOTHING",
        onnx=0.55,
        easyocr=0.75,
        reasons=("low_confidence",),
    )

    result = classify_recognized_regions(image, [region], "en")[0]

    assert result.type == "ambient"
    assert result.processing_state == "ready"
    assert result.review_reasons == []


def test_post_ocr_owned_multiword_prose_remains_dialogue():
    image = np.full((120, 140, 3), 255, dtype=np.uint8)
    region = _recognized_english_region(
        text="WE ARE STILL HERE",
        region_type="dialogue",
        bbox=(20, 20, 120, 100),
    )
    region.bubble_bbox = region.bbox
    region.render_polygon = region.polygon
    region.geometry_verified = True

    result = classify_recognized_regions(image, [region], "en")[0]

    assert result.type == "dialogue"
    assert result.bubble_bbox == region.bbox
    assert result.geometry_verified is True
    assert result.render_polygon == region.polygon


def test_post_ocr_owned_dense_boom_becomes_sfx_and_drops_bubble_geometry():
    image = np.full((120, 140, 3), 255, dtype=np.uint8)
    image[25:95, 25:115] = 0
    region = _recognized_english_region(
        text="BOOM",
        region_type="dialogue",
        bbox=(25, 25, 115, 95),
    )
    region.bubble_bbox = (10, 10, 130, 110)
    region.render_polygon = ((10, 10), (130, 10), (130, 110), (10, 110))
    region.geometry_verified = True
    region.geometry_mask = encode_mask(np.full((120, 140), 255, dtype=np.uint8))
    region.render_mask = encode_mask(np.full((120, 140), 255, dtype=np.uint8))

    result = classify_recognized_regions(image, [region], "en")[0]

    assert result.type == "sfx"
    assert result.bbox == (25, 25, 115, 95)
    assert result.bubble_bbox is None
    assert result.geometry_verified is False
    assert result.geometry_mask is None
    assert result.render_mask is None
    assert result.render_polygon == ()


def test_post_ocr_owned_dense_short_utterance_remains_dialogue():
    image = np.full((120, 140, 3), 255, dtype=np.uint8)
    image[25:95, 25:115] = 0
    region = _recognized_english_region(
        text="THANK YOU",
        region_type="dialogue",
        bbox=(25, 25, 115, 95),
    )
    region.bubble_bbox = (10, 10, 130, 110)
    region.render_polygon = ((10, 10), (130, 10), (130, 110), (10, 110))
    region.geometry_verified = True
    geometry_mask = encode_mask(np.full((120, 140), 255, dtype=np.uint8))
    render_mask = encode_mask(np.full((120, 140), 255, dtype=np.uint8))
    region.geometry_mask = geometry_mask
    region.render_mask = render_mask

    result = classify_recognized_regions(image, [region], "en")[0]

    assert result.type == "dialogue"
    assert result.bubble_bbox == (10, 10, 130, 110)
    assert result.geometry_mask == geometry_mask
    assert result.render_mask == render_mask


def test_post_ocr_unknown_dense_owned_sfx_is_fail_closed_review():
    image = np.full((120, 140, 3), 255, dtype=np.uint8)
    image[25:95, 25:115] = 0

    for text in ("CRUNCH", "WHIZZ"):
        region = _recognized_english_region(
            text=text,
            region_type="dialogue",
            bbox=(25, 25, 115, 95),
        )
        region.bubble_bbox = (10, 10, 130, 110)
        region.render_polygon = ((10, 10), (130, 10), (130, 110), (10, 110))
        region.geometry_verified = True

        result = classify_recognized_regions(image, [region], "en")[0]

        assert result.type == "dialogue"
        assert result.processing_state == "review"
        assert "class_conflict" in result.review_reasons
        assert "ambient_sfx_ambiguous" not in result.review_reasons
        assert result.bubble_bbox == (10, 10, 130, 110)


def test_post_ocr_repeated_dense_non_dialogue_token_becomes_sfx_at_boundary():
    image = np.full((120, 140, 3), 255, dtype=np.uint8)
    image[25:95, 25:115] = 0
    region = _recognized_english_region(
        text="BZZZZ",
        region_type="dialogue",
        bbox=(25, 25, 115, 95),
    )
    region.bubble_bbox = (10, 10, 130, 110)
    region.render_polygon = ((10, 10), (130, 10), (130, 110), (10, 110))
    region.geometry_verified = True

    result = classify_recognized_regions(image, [region], "en")[0]

    assert result.type == "sfx"
    assert result.bubble_bbox is None
    assert result.render_polygon == ()


def test_post_ocr_owned_elongated_utterance_remains_dialogue():
    image = np.full((120, 140, 3), 255, dtype=np.uint8)
    image[25:95, 25:115] = 0

    for text in ("NOOO!", "PLEAAASE!"):
        region = _recognized_english_region(
            text=text,
            region_type="dialogue",
            bbox=(25, 25, 115, 95),
        )
        region.bubble_bbox = (10, 10, 130, 110)
        region.render_polygon = ((10, 10), (130, 10), (130, 110), (10, 110))
        region.geometry_verified = True

        result = classify_recognized_regions(image, [region], "en")[0]

        assert result.type == "dialogue"
        assert result.processing_state == "ready"
        assert "class_conflict" not in result.review_reasons
        assert result.bubble_bbox == (10, 10, 130, 110)
        assert result.render_polygon == region.render_polygon


def test_post_ocr_english_legacy_profile_skips_quality_reclassification(monkeypatch):
    image = np.full((100, 120, 3), 255, dtype=np.uint8)
    region = _recognized_english_region(
        text="THERE IS NOTHING",
        region_type="sfx",
        bbox=(5, 5, 115, 90),
    )
    monkeypatch.setattr(
        "pipeline.ocr.load",
        lambda: {"text_detection": {"english_profile": "legacy"}},
    )

    result = classify_recognized_regions(image, [region], "en")[0]

    assert result is region
    assert result.type == "sfx"
    assert "post_ocr_role_scores" not in result.render
