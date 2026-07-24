import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import config as pipeline_config
from pipeline.paddle_ocr import PaddleOcrInferenceError
from pipeline.text_detection import (
    ComicOnnxDetector,
    DetectionBox,
    DetectorUnavailableError,
    EasyOcrTextDetector,
    HybridComicDetector,
    PaddleOcrTextDetector,
    PageDetections,
    class_aware_nms,
    create_text_detector,
    ensure_comic_onnx_model,
    fuse_text_detections,
)


class FakeResponse:
    def __init__(self, payload: bytes):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size):
        assert chunk_size > 0
        yield self.payload[:3]
        yield self.payload[3:]


def test_model_download_verifies_checksum_and_commits_atomically(monkeypatch, tmp_path: Path):
    payload = b"verified detector"
    expected = hashlib.sha256(payload).hexdigest()
    target = tmp_path / "models" / "detector.onnx"
    monkeypatch.setattr(
        "pipeline.text_detection.requests.get",
        lambda *args, **kwargs: FakeResponse(payload),
    )

    result = ensure_comic_onnx_model(
        target,
        url="https://example.invalid/model.onnx",
        expected_sha256=expected,
    )

    assert result == target.resolve()
    assert target.read_bytes() == payload
    assert not target.with_name("detector.onnx.part").exists()


def test_model_download_rejects_bad_checksum_without_committing(monkeypatch, tmp_path: Path):
    target = tmp_path / "detector.onnx"
    monkeypatch.setattr(
        "pipeline.text_detection.requests.get",
        lambda *args, **kwargs: FakeResponse(b"wrong"),
    )

    with pytest.raises(DetectorUnavailableError, match="checksum mismatch"):
        ensure_comic_onnx_model(
            target,
            url="https://example.invalid/model.onnx",
            expected_sha256=hashlib.sha256(b"right").hexdigest(),
        )

    assert not target.exists()
    assert not target.with_name("detector.onnx.part").exists()


class RecordingSession:
    def __init__(self):
        self.feeds = []

    def run(self, _outputs, feeds):
        self.feeds.append(feeds)
        return (
            np.array([[0, 1, 2]], dtype=np.int64),
            np.array([[[5, 4, 115, 55], [20, 10, 60, 40], [80, 20, 150, 70]]], dtype=np.float32),
            np.array([[0.91, 0.82, 0.72]], dtype=np.float32),
        )


def test_onnx_non_square_input_uses_width_height_and_clamps_boxes():
    session = RecordingSession()
    detector = ComicOnnxDetector(
        session=session,
        fuse_cross_class=True,
        max_tile_views=1,
    )
    image = np.zeros((60, 120, 3), dtype=np.uint8)

    result = detector.detect(image)

    feed = session.feeds[0]
    assert feed["images"].shape == (1, 3, 640, 640)
    assert feed["orig_target_sizes"].tolist() == [[120, 60]]
    assert result.bubbles[0].bbox == (5, 4, 115, 55)
    assert {box.bbox for box in result.text_bubbles} == {
        (20, 10, 60, 40),
        (80, 20, 120, 60),
    }
    assert result.text_free == ()


def test_tall_page_is_sliced_with_twenty_percent_overlap():
    session = RecordingSession()
    detector = ComicOnnxDetector(session=session)
    image = np.zeros((1000, 200, 3), dtype=np.uint8)

    assert detector._slice_windows(1000, 200) == [(0, 600), (480, 1000)]
    detector.detect(image)

    # Quality mode keeps global context and samples tall, 1.0, and .65 detail
    # buckets without exceeding the total inference cap.
    sizes = [feed["orig_target_sizes"].tolist()[0] for feed in session.feeds]
    assert len(sizes) == 8
    assert sizes[0] == [200, 1000]
    assert [200, 600] in sizes
    assert [200, 200] in sizes
    assert [130, 130] in sizes


def test_nms_is_class_aware():
    detections = [
        DetectionBox("bubble", (0, 0, 100, 100), 0.9),
        DetectionBox("bubble", (2, 2, 98, 98), 0.8),
        DetectionBox("text_bubble", (2, 2, 98, 98), 0.7),
    ]

    kept = class_aware_nms(detections, 0.5)

    assert [(item.kind, item.score) for item in kept] == [
        ("bubble", 0.9),
        ("text_bubble", 0.7),
    ]


def test_fixed_onnx_model_rejects_non_640_input_size():
    with pytest.raises(ValueError, match="fixed 640x640"):
        ComicOnnxDetector(session=RecordingSession(), input_size=1024)


def test_direct_onnx_detector_defaults_to_legacy_class_aware_output():
    detector = ComicOnnxDetector(session=RecordingSession())

    assert detector.fuse_cross_class is False


def test_multiscale_view_cap_includes_full_page():
    detector = ComicOnnxDetector(
        session=RecordingSession(),
        max_tile_views=4,
        tile_scales=(1.0, 0.65),
    )

    windows = detector._view_windows(1800, 1200)

    assert windows[0] == (0, 0, 1200, 1800, "onnx_full")
    assert len(windows) == 4
    assert any(window[1] == 0 for window in windows[1:])
    assert any(window[3] == 1800 for window in windows[1:])


def test_standard_english_page_gets_global_and_detail_views():
    detector = ComicOnnxDetector(session=RecordingSession(), max_tile_views=8)

    windows = detector._view_windows(1080, 720)

    assert windows[0] == (0, 0, 720, 1080, "onnx_full")
    assert 1 < len(windows) <= 8
    assert any(window[4] == "onnx_tile" for window in windows[1:])


def test_sub_640_short_side_still_gets_exact_full_and_point65_tiles():
    detector = ComicOnnxDetector(
        session=RecordingSession(),
        max_tile_views=8,
        tile_scales=(1.0, 0.65),
    )

    windows = detector._view_windows(1200, 600)
    square_sides = {
        x2 - x1
        for x1, y1, x2, y2, _source in windows[1:]
        if x2 - x1 == y2 - y1
    }

    assert windows[0] == (0, 0, 600, 1200, "onnx_full")
    assert len(windows) <= 8
    assert 600 in square_sides
    assert 390 in square_sides


def test_800_short_side_uses_exact_520_point65_tiles_not_640_clamp():
    detector = ComicOnnxDetector(
        session=RecordingSession(),
        max_tile_views=8,
        tile_scales=(1.0, 0.65),
    )

    windows = detector._view_windows(1200, 800)
    square_sides = [
        x2 - x1
        for x1, y1, x2, y2, _source in windows[1:]
        if x2 - x1 == y2 - y1
    ]

    assert len(windows) <= 8
    assert 800 in square_sides
    assert 520 in square_sides
    assert 640 not in square_sides


def test_cross_class_duplicate_uses_free_text_when_bubble_is_weak():
    bubble = DetectionBox("bubble", (580, 180, 1190, 620), 0.59)
    text_bubble = DetectionBox("text_bubble", (611, 197, 1174, 600), 0.58)
    text_free = DetectionBox("text_free", (611, 197, 1174, 600), 0.68)

    fused = fuse_text_detections([text_bubble, text_free], [bubble])

    assert len(fused) == 1
    assert fused[0].kind == "text_free"
    assert fused[0].bbox == text_free.bbox
    assert "class_conflict" not in fused[0].review_reasons


def test_free_text_relabelled_by_strong_bubble_is_class_conflict_review():
    bubble = DetectionBox("bubble", (10, 10, 150, 100), 0.90)
    free_text = DetectionBox("text_free", (30, 30, 130, 70), 0.82)

    fused = fuse_text_detections([free_text], [bubble])

    assert len(fused) == 1
    assert fused[0].kind == "text_bubble"
    assert "class_conflict" in fused[0].review_reasons


def test_easyocr_only_candidate_is_retained_for_review():
    fallback = DetectionBox(
        "text_free",
        (20, 30, 90, 60),
        0.91,
        provenance=("easyocr_secondary:easyocr",),
        evidence_scores=(("easyocr", 0.91),),
    )

    fused = fuse_text_detections([fallback])

    assert len(fused) == 1
    assert fused[0].kind == "text_free"
    assert fused[0].review_reasons == ("fallback_detection",)


def test_paddleocr_only_candidate_is_retained_for_review():
    fallback = DetectionBox(
        "text_free",
        (20, 30, 90, 60),
        0.91,
        provenance=("paddleocr_secondary:onnxruntime",),
        evidence_scores=(("paddleocr", 0.91),),
        text_boxes=((20, 30, 90, 60),),
        text="GIVABLE!",
        text_lines=("GIVABLE!",),
        text_box_scores=(0.91,),
    )

    fused = fuse_text_detections([fallback])

    assert len(fused) == 1
    assert fused[0].text == "GIVABLE!"
    assert fused[0].review_reasons == ("fallback_detection",)
    assert dict(fused[0].evidence_scores) == {"paddleocr": 0.91}


def test_non_english_factory_keeps_legacy_threshold_and_slicing(monkeypatch):
    captured = {}

    class FakeOnnx:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("pipeline.text_detection.ComicOnnxDetector", FakeOnnx)
    monkeypatch.setattr(
        "pipeline.text_detection.load",
        lambda: {
            "text_detection": {
                "engine": "comic_onnx",
                "confidence_threshold": 0.50,
                "candidate_confidence_threshold": 0.30,
                "tile_enabled": True,
                "easyocr_secondary": True,
            }
        },
    )

    result = create_text_detector("ja")

    assert isinstance(result, FakeOnnx)
    assert captured["confidence_threshold"] == 0.50
    assert captured["tile_enabled"] is False
    assert captured["fuse_cross_class"] is False


def test_old_config_deep_merge_enables_default_english_quality_profile():
    merged = pipeline_config._deep_merge(
        pipeline_config.DEFAULT_CONFIG,
        {"text_detection": {"confidence_threshold": 0.51}},
    )

    assert merged["text_detection"]["english_profile"] == "quality"
    assert merged["text_detection"]["confidence_threshold"] == 0.51


def test_old_english_config_without_profile_still_builds_quality_hybrid(monkeypatch):
    captured = {}

    class FakeOnnx:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    class FakeEasyOcr:
        def __init__(self, *_args, **_kwargs):
            pass

    monkeypatch.setattr("pipeline.text_detection.ComicOnnxDetector", FakeOnnx)
    monkeypatch.setattr("pipeline.text_detection.EasyOcrTextDetector", FakeEasyOcr)
    monkeypatch.setattr(
        "pipeline.text_detection.load",
        lambda: {
            "text_detection": {
                "engine": "comic_onnx",
                "candidate_confidence_threshold": 0.30,
                "confidence_threshold": 0.50,
                "tile_enabled": True,
                "easyocr_secondary": True,
                "easyocr_secondary_languages": ["en"],
            }
        },
    )

    result = create_text_detector("en")

    assert isinstance(result, HybridComicDetector)
    assert captured["confidence_threshold"] == 0.30
    assert captured["tile_enabled"] is True
    assert captured["fuse_cross_class"] is True


def test_english_language_alias_uses_canonical_easyocr_secondary(monkeypatch):
    captured_secondary_languages = []

    class FakeOnnx:
        def __init__(self, **_kwargs):
            pass

    class FakeEasyOcr:
        def __init__(self, source_lang, *_args, **_kwargs):
            captured_secondary_languages.append(source_lang)

    monkeypatch.setattr("pipeline.text_detection.ComicOnnxDetector", FakeOnnx)
    monkeypatch.setattr("pipeline.text_detection.EasyOcrTextDetector", FakeEasyOcr)
    monkeypatch.setattr(
        "pipeline.text_detection.load",
        lambda: {
            "text_detection": {
                "engine": "comic_onnx",
                "english_profile": "quality",
                "easyocr_secondary": True,
                "easyocr_secondary_languages": ["en"],
            }
        },
    )

    result = create_text_detector("english")

    assert isinstance(result, HybridComicDetector)
    assert captured_secondary_languages == ["en"]


def test_english_quality_factory_selects_paddleocr_secondary(monkeypatch):
    captured = {}

    class FakeOnnx:
        def __init__(self, **_kwargs):
            pass

    class FakePaddle:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.confidence_threshold = kwargs["confidence_threshold"]

    monkeypatch.setattr("pipeline.text_detection.ComicOnnxDetector", FakeOnnx)
    monkeypatch.setattr("pipeline.text_detection.PaddleOcrTextDetector", FakePaddle)
    monkeypatch.setattr(
        "pipeline.text_detection.load",
        lambda: {
            "text_detection": {
                "engine": "comic_onnx",
                "english_profile": "quality",
                "paddleocr_candidate_threshold": 0.42,
            },
            "ocr": {
                "english": {
                    "provider": "paddleocr",
                    "runtime": "onnxruntime",
                    "secondary_detection": True,
                    "fallback_provider": "easyocr",
                }
            },
        },
    )

    result = create_text_detector("eng")

    assert isinstance(result, HybridComicDetector)
    assert isinstance(result.secondary, FakePaddle)
    assert captured["confidence_threshold"] == pytest.approx(0.42)
    assert captured["inference_engine"] == "onnxruntime"
    assert isinstance(captured["fallback"], EasyOcrTextDetector)


def test_english_quality_factory_keeps_easyocr_as_explicit_provider(monkeypatch):
    class FakeOnnx:
        def __init__(self, **_kwargs):
            pass

    class UnexpectedPaddle:
        def __init__(self, **_kwargs):
            raise AssertionError("EasyOCR rollback must not initialize PaddleOCR")

    monkeypatch.setattr("pipeline.text_detection.ComicOnnxDetector", FakeOnnx)
    monkeypatch.setattr(
        "pipeline.text_detection.PaddleOcrTextDetector",
        UnexpectedPaddle,
    )
    monkeypatch.setattr(
        "pipeline.text_detection.load",
        lambda: {
            "text_detection": {
                "engine": "comic_onnx",
                "english_profile": "quality",
            },
            "ocr": {
                "english": {
                    "provider": "easyocr",
                    "secondary_detection": True,
                }
            },
        },
    )

    result = create_text_detector("en")

    assert isinstance(result, HybridComicDetector)
    assert isinstance(result.secondary, EasyOcrTextDetector)


def test_explicit_english_legacy_profile_rolls_back_quality_features(monkeypatch):
    captured = {}

    class FakeOnnx:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    class UnexpectedEasyOcr:
        def __init__(self, *_args, **_kwargs):
            raise AssertionError("legacy profile must not initialize EasyOCR secondary")

    monkeypatch.setattr("pipeline.text_detection.ComicOnnxDetector", FakeOnnx)
    monkeypatch.setattr("pipeline.text_detection.EasyOcrTextDetector", UnexpectedEasyOcr)
    monkeypatch.setattr(
        "pipeline.text_detection.load",
        lambda: {
            "text_detection": {
                "engine": "comic_onnx",
                "english_profile": "legacy",
                "candidate_confidence_threshold": 0.30,
                "confidence_threshold": 0.50,
                "tile_enabled": True,
                "easyocr_secondary": True,
                "easyocr_secondary_languages": ["en"],
            }
        },
    )

    result = create_text_detector("en")

    assert isinstance(result, FakeOnnx)
    assert captured["confidence_threshold"] == 0.50
    assert captured["tile_enabled"] is False
    assert captured["fuse_cross_class"] is False


def test_easyocr_secondary_preserves_detailed_confidence():
    class Reader:
        def readtext(self, _image, detail=0, paragraph=True):
            assert (detail, paragraph) == (1, False)
            return [
                (
                    [(10, 20), (70, 20), (70, 50), (10, 50)],
                    "caption",
                    0.82,
                )
            ]

    detector = EasyOcrTextDetector(
        "en",
        reader=Reader(),
        confidence_threshold=0.35,
    )

    result = detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))

    assert len(result.text_free) == 1
    assert result.text_free[0].bbox == (10, 20, 70, 50)
    assert result.text_free[0].score == pytest.approx(0.82)
    assert result.text_free[0].evidence_scores == (("easyocr", 0.82),)


def test_paddleocr_secondary_normalizes_clamps_and_preserves_bgr_lines():
    class Runtime:
        received = None

        def detect_lines(self, image):
            self.received = image
            return [
                {
                    "bbox": (-3.2, 1.1, 8.8, 4.2),
                    "text": "DON'T",
                    "confidence": 0.81,
                },
                {
                    "bbox": ((1, 5), (7, 5), (7, 8), (1, 8)),
                    "text": "STOP!",
                    "detection_confidence": 1.4,
                },
                {"bbox": (4, 4, 4, 8), "text": "INVALID", "confidence": 0.9},
            ]

    runtime = Runtime()
    source = np.zeros((10, 12, 3), dtype=np.uint8)
    source[1, 0] = (7, 8, 9)
    non_contiguous_bgr = source[:, ::-1, :]
    detector = PaddleOcrTextDetector(runtime=runtime, confidence_threshold=0.35)

    result = detector.detect(non_contiguous_bgr, cluster_lines=False)

    assert runtime.received.flags.c_contiguous
    assert tuple(runtime.received[1, -1]) == (7, 8, 9)
    assert [item.bbox for item in result.text_free] == [
        (1, 5, 7, 8),
        (0, 1, 9, 5),
    ]
    by_text = {item.text: item for item in result.text_free}
    assert by_text["DON'T"].score == pytest.approx(0.81)
    assert by_text["STOP!"].score == pytest.approx(1.0)
    assert all(
        item.evidence_scores == (("paddleocr", item.score),)
        for item in result.text_free
    )


def test_paddleocr_empty_result_does_not_invoke_easyocr_fallback():
    class Runtime:
        def detect_lines(self, _image):
            return []

    class UnexpectedFallback:
        def detect(self, *_args, **_kwargs):
            raise AssertionError("empty Paddle output must not trigger fallback")

    detector = PaddleOcrTextDetector(
        runtime=Runtime(),
        fallback=UnexpectedFallback(),
    )

    result = detector.detect(np.zeros((20, 20, 3), dtype=np.uint8))

    assert result.text_free == ()


def test_paddleocr_detector_lazily_requests_configured_shared_runtime(monkeypatch):
    captured = {}

    class Runtime:
        def detect_lines(self, _image):
            return []

    def get_runtime(**kwargs):
        captured.update(kwargs)
        return Runtime()

    monkeypatch.setattr("pipeline.state.get_paddle_ocr_runtime", get_runtime)
    detector = PaddleOcrTextDetector(
        inference_engine="onnxruntime",
        device="cpu",
        detector_model_name="custom-det",
        recognizer_model_name="custom-rec",
    )

    detector.detect(np.zeros((20, 20, 3), dtype=np.uint8))

    assert captured == {
        "detector_model_name": "custom-det",
        "recognizer_model_name": "custom-rec",
        "engine": "onnxruntime",
        "device": "cpu",
    }


def test_paddleocr_runtime_error_uses_explicit_easyocr_rollback():
    class Runtime:
        def detect_lines(self, _image):
            raise PaddleOcrInferenceError("missing model")

    class Reader:
        def readtext(self, _image, detail=0, paragraph=True):
            return [
                ([(2, 3), (12, 3), (12, 8), (2, 8)], "ROLLBACK", 0.77),
            ]

    detector = PaddleOcrTextDetector(
        runtime=Runtime(),
        fallback=EasyOcrTextDetector("en", reader=Reader()),
    )

    result = detector.detect(
        np.zeros((20, 20, 3), dtype=np.uint8),
        cluster_lines=False,
    )

    assert result.text_free[0].text == "ROLLBACK"
    assert result.text_free[0].evidence_scores == (("easyocr", 0.77),)


def test_paddleocr_detector_does_not_fallback_for_non_paddle_errors():
    class Runtime:
        def detect_lines(self, _image):
            raise RuntimeError("adapter contract bug")

    class UnexpectedFallback:
        def detect(self, *_args, **_kwargs):
            raise AssertionError("non-Paddle errors must not invoke EasyOCR")

    detector = PaddleOcrTextDetector(
        runtime=Runtime(),
        fallback=UnexpectedFallback(),
    )

    with pytest.raises(RuntimeError, match="adapter contract bug"):
        detector.detect(np.zeros((20, 20, 3), dtype=np.uint8))


@pytest.mark.parametrize("source_lang", ["ja", "ko", "zh"])
def test_non_english_easyocr_detector_skips_page_wide_detailed_readtext(source_lang):
    class Reader:
        def __init__(self):
            self.read_calls = 0
            self.detect_calls = 0

        def readtext(self, *_args, **_kwargs):
            self.read_calls += 1
            raise AssertionError("non-English detection must not run detailed readtext")

        def detect(self, _image):
            self.detect_calls += 1
            return ([[10, 50, 20, 40]], [])

    reader = Reader()
    result = EasyOcrTextDetector(source_lang, reader=reader).detect(
        np.zeros((80, 80, 3), dtype=np.uint8)
    )

    assert reader.read_calls == 0
    assert reader.detect_calls == 1
    assert [item.bbox for item in result.text_free] == [(10, 20, 50, 40)]


def test_english_easyocr_clusters_nearby_narration_lines_with_child_boxes():
    first_box = (10, 20, 100, 40)
    second_box = (12, 48, 110, 68)

    class Reader:
        def readtext(self, _image, detail=0, paragraph=True):
            assert (detail, paragraph) == (1, False)
            return [
                ([(10, 20), (100, 20), (100, 40), (10, 40)], "WE ARE", 0.80),
                (
                    [(12, 48), (110, 48), (110, 68), (12, 68)],
                    "STILL HERE",
                    0.90,
                ),
            ]

    result = EasyOcrTextDetector("en", reader=Reader()).detect(
        np.zeros((100, 140, 3), dtype=np.uint8)
    )

    assert len(result.text_free) == 1
    block = result.text_free[0]
    assert block.bbox == (10, 20, 110, 68)
    assert block.text_boxes == (first_box, second_box)
    assert block.text == "WE ARE STILL HERE"
    assert block.score == pytest.approx((0.80 * 6 + 0.90 * 10) / 16)


def test_english_easyocr_bridge_line_does_not_union_two_columns():
    class Reader:
        def readtext(self, _image, detail=0, paragraph=True):
            return [
                ([(10, 10), (80, 10), (80, 30), (10, 30)], "LEFT", 0.90),
                ([(140, 10), (210, 10), (210, 30), (140, 30)], "RIGHT", 0.90),
                ([(50, 35), (170, 35), (170, 55), (50, 55)], "BRIDGE", 0.85),
            ]

    result = EasyOcrTextDetector("en", reader=Reader()).detect(
        np.zeros((100, 240, 3), dtype=np.uint8)
    )

    assert len(result.text_free) == 2
    assert {item.text for item in result.text_free} == {"LEFT BRIDGE", "RIGHT"}


def test_hybrid_keeps_edge_page_number_out_of_large_onnx_prose_block():
    class Static:
        def detect(self, _image):
            return PageDetections(
                text_free=(
                    DetectionBox(
                        "text_free",
                        (250, 850, 560, 950),
                        0.78,
                        provenance=("onnx_full",),
                    ),
                ),
            )

    class Reader:
        def readtext(self, _image, detail=0, paragraph=True):
            return [
                (
                    [(300, 880), (520, 880), (520, 905), (300, 905)],
                    "I WILL TEACH",
                    0.91,
                ),
                ([(385, 912), (425, 912), (425, 932), (385, 932)], "036", 0.88),
            ]

    result = HybridComicDetector(
        Static(),
        EasyOcrTextDetector("en", reader=Reader()),
    ).detect(np.zeros((1000, 800, 3), dtype=np.uint8))

    by_text = {item.text: item for item in result.text_free}
    assert set(by_text) == {"I WILL TEACH", "036"}
    assert by_text["I WILL TEACH"].bbox == (250, 850, 560, 950)
    assert by_text["036"].bbox == (385, 912, 425, 932)
    assert by_text["036"].review_reasons == ("fallback_detection",)
    assert any("page_marker" in source for source in by_text["036"].provenance)


def test_large_onnx_free_text_box_cannot_pull_in_disconnected_panel_text():
    class Static:
        def detect(self, _image):
            return PageDetections(
                text_free=(
                    DetectionBox(
                        "text_free",
                        (20, 80, 760, 155),
                        0.76,
                        provenance=("onnx_full",),
                    ),
                ),
            )

    class Reader:
        def readtext(self, _image, detail=0, paragraph=True):
            return [
                ([(40, 90), (220, 90), (220, 112), (40, 112)], "LEFT PANEL", 0.94),
                ([(42, 118), (230, 118), (230, 140), (42, 140)], "CONTINUES", 0.93),
                ([(520, 90), (730, 90), (730, 112), (520, 112)], "RIGHT PANEL", 0.90),
                ([(518, 118), (735, 118), (735, 140), (518, 140)], "CONTINUES", 0.89),
            ]

    result = HybridComicDetector(
        Static(),
        EasyOcrTextDetector("en", reader=Reader()),
    ).detect(np.zeros((240, 800, 3), dtype=np.uint8))

    by_text = {item.text: item for item in result.text_free}
    assert set(by_text) == {
        "LEFT PANEL CONTINUES",
        "RIGHT PANEL CONTINUES",
    }
    assert by_text["LEFT PANEL CONTINUES"].bbox == (20, 80, 760, 155)
    assert by_text["RIGHT PANEL CONTINUES"].bbox == (518, 90, 735, 140)
    assert by_text["RIGHT PANEL CONTINUES"].review_reasons == (
        "fallback_detection",
    )


def test_english_easyocr_splits_adjacent_dialogue_from_larger_cough_lines():
    dialogue_boxes = (
        (492, 606, 566, 630),
        (484, 628, 576, 652),
        (494, 650, 564, 674),
    )
    cough_boxes = ((525, 696, 647, 757), (511, 749, 629, 793))

    class Reader:
        def readtext(self, _image, detail=0, paragraph=True):
            assert (detail, paragraph) == (1, False)
            return [
                ([(492, 606), (566, 606), (566, 630), (492, 630)], "WHERE'D", 0.91),
                ([(484, 628), (576, 628), (576, 652), (484, 652)], "THAT COME", 0.89),
                ([(494, 650), (564, 650), (564, 674), (494, 674)], "FROM?", 0.90),
                ([(525, 696), (647, 696), (647, 757), (525, 757)], "COUGH", 0.82),
                ([(511, 749), (629, 749), (629, 793), (511, 793)], "COUGH", 0.84),
            ]

    result = EasyOcrTextDetector("en", reader=Reader()).detect(
        np.zeros((900, 800, 3), dtype=np.uint8)
    )
    by_text = {block.text: block for block in result.text_free}

    assert set(by_text) == {"WHERE'D THAT COME FROM?", "COUGH COUGH"}
    assert by_text["WHERE'D THAT COME FROM?"].text_boxes == dialogue_boxes
    assert by_text["COUGH COUGH"].text_boxes == cough_boxes


def test_hybrid_keeps_adjacent_dialogue_and_cough_as_separate_candidates():
    class Static:
        def __init__(self, result):
            self.result = result

        def detect(self, _image):
            return self.result

    class Reader:
        def readtext(self, _image, detail=0, paragraph=True):
            return [
                ([(492, 606), (566, 606), (566, 630), (492, 630)], "WHERE'D", 0.91),
                ([(484, 628), (576, 628), (576, 652), (484, 652)], "THAT COME", 0.89),
                ([(494, 650), (564, 650), (564, 674), (494, 674)], "FROM?", 0.90),
                ([(525, 696), (647, 696), (647, 757), (525, 757)], "COUGH", 0.82),
                ([(511, 749), (629, 749), (629, 793), (511, 793)], "COUGH", 0.84),
            ]

    primary = Static(
        PageDetections(
            bubbles=(DetectionBox("bubble", (469, 535, 584, 725), 0.93),),
            text_bubbles=(
                DetectionBox(
                    "text_bubble",
                    (482, 602, 579, 678),
                    0.92,
                    provenance=("onnx_full",),
                ),
            ),
            text_free=(
                DetectionBox(
                    "text_free",
                    (507, 707, 645, 800),
                    0.71,
                    provenance=("onnx_full",),
                ),
            ),
        )
    )
    secondary = EasyOcrTextDetector("en", reader=Reader())

    result = HybridComicDetector(primary, secondary).detect(
        np.zeros((900, 800, 3), dtype=np.uint8)
    )

    assert len(result.text_bubbles) == 1
    assert len(result.text_free) == 1
    assert result.text_bubbles[0].text == "WHERE'D THAT COME FROM?"
    assert result.text_free[0].text == "COUGH COUGH"
    assert result.text_bubbles[0].text_boxes[-1][3] == 674
    assert result.text_free[0].text_boxes[0][1] == 696


def test_secondary_ocr_block_cannot_bridge_disjoint_primary_text_groups():
    dialogue = DetectionBox(
        "text_bubble",
        (482, 602, 579, 678),
        0.92,
        provenance=("onnx_full",),
    )
    cough = DetectionBox(
        "text_free",
        (507, 707, 645, 800),
        0.71,
        provenance=("onnx_full",),
    )
    bridging_secondary = DetectionBox(
        "text_free",
        (484, 606, 647, 793),
        0.85,
        provenance=("easyocr_secondary:easyocr",),
        text_boxes=((484, 606, 576, 674), (511, 696, 647, 793)),
        text="WHERE'D THAT COME FROM? COUGH COUGH",
        text_lines=("WHERE'D THAT COME FROM?", "COUGH COUGH"),
        text_box_scores=(0.90, 0.80),
    )

    fused = fuse_text_detections([dialogue, cough, bridging_secondary])

    assert len(fused) == 2
    assert {item.bbox for item in fused} == {dialogue.bbox, cough.bbox}
    dialogue_result = next(item for item in fused if item.bbox == dialogue.bbox)
    cough_result = next(item for item in fused if item.bbox == cough.bbox)
    assert dialogue_result.text_boxes == ((484, 606, 576, 674),)
    assert dialogue_result.text == "WHERE'D THAT COME FROM?"
    assert cough_result.text_boxes == ((511, 696, 647, 793),)
    assert cough_result.text == "COUGH COUGH"
    assert all("easyocr_secondary:easyocr" in item.provenance for item in fused)


def test_secondary_outside_line_becomes_fallback_instead_of_leaking_into_dialogue():
    bubble = DetectionBox("bubble", (10, 10, 130, 100), 0.92)
    dialogue = DetectionBox(
        "text_bubble",
        (30, 30, 110, 65),
        0.70,
        provenance=("onnx_full",),
        evidence_scores=(("onnx_full", 0.70),),
    )
    inside = (35, 35, 105, 60)
    outside = (45, 115, 125, 145)
    secondary = DetectionBox(
        "text_free",
        (35, 35, 125, 145),
        0.85,
        provenance=("easyocr_secondary:easyocr",),
        evidence_scores=(("easyocr", 0.85),),
        text_boxes=(inside, outside),
        text="HELLO COUGH",
        text_lines=("HELLO", "COUGH"),
        text_box_scores=(0.90, 0.80),
    )

    fused = fuse_text_detections(
        [dialogue, secondary],
        [bubble],
        secondary_candidate_threshold=0.35,
    )

    assert len(fused) == 2
    dialogue_result = next(item for item in fused if item.bbox == dialogue.bbox)
    fallback = next(item for item in fused if item.bbox == outside)
    assert dialogue_result.kind == "text_bubble"
    assert dialogue_result.text_boxes == (inside,)
    assert dialogue_result.text == "HELLO"
    assert dialogue_result.score == pytest.approx(0.78)
    assert dict(dialogue_result.evidence_scores)["easyocr"] == pytest.approx(0.90)
    assert fallback.kind == "text_free"
    assert fallback.text_boxes == (outside,)
    assert fallback.text == "COUGH"
    assert fallback.review_reasons == ("fallback_detection",)
    assert dict(fallback.evidence_scores)["easyocr"] == pytest.approx(0.80)


def test_coarse_owned_primary_rejects_child_outside_strong_bubble_geometry():
    bubble = DetectionBox("bubble", (10, 10, 130, 100), 0.92)
    coarse_primary = DetectionBox(
        "text_bubble",
        (30, 30, 125, 125),
        0.76,
        provenance=("onnx_full",),
        evidence_scores=(("onnx_full", 0.76),),
    )
    inside = (35, 35, 105, 60)
    outside_bubble = (45, 105, 125, 125)
    secondary = DetectionBox(
        "text_free",
        (35, 35, 125, 125),
        0.86,
        provenance=("easyocr_secondary:easyocr",),
        evidence_scores=(("easyocr", 0.86),),
        text_boxes=(inside, outside_bubble),
        text="HELLO COUGH",
        text_lines=("HELLO", "COUGH"),
        text_box_scores=(0.90, 0.82),
    )

    fused = fuse_text_detections([coarse_primary, secondary], [bubble])

    assert len(fused) == 2
    dialogue = next(item for item in fused if item.bbox == coarse_primary.bbox)
    fallback = next(item for item in fused if item.bbox == outside_bubble)
    assert dialogue.kind == "text_bubble"
    assert dialogue.bbox == coarse_primary.bbox
    assert dialogue.text_boxes == (inside,)
    assert dialogue.text == "HELLO"
    assert fallback.kind == "text_free"
    assert fallback.text_boxes == (outside_bubble,)
    assert fallback.text == "COUGH"
    assert fallback.review_reasons == ("fallback_detection",)


def test_valid_child_touching_bubble_edge_stays_with_owned_primary():
    bubble = DetectionBox("bubble", (10, 10, 130, 100), 0.92)
    coarse_primary = DetectionBox(
        "text_bubble",
        (30, 30, 125, 110),
        0.76,
        provenance=("onnx_full",),
    )
    edge_touching = (45, 85, 125, 105)
    secondary = DetectionBox(
        "text_free",
        edge_touching,
        0.88,
        provenance=("easyocr_secondary:easyocr",),
        text_boxes=(edge_touching,),
        text="WAIT",
        text_lines=("WAIT",),
        text_box_scores=(0.88,),
    )

    fused = fuse_text_detections([coarse_primary, secondary], [bubble])

    assert len(fused) == 1
    assert fused[0].bbox == coarse_primary.bbox
    assert fused[0].text_boxes == (edge_touching,)
    assert fused[0].text == "WAIT"


def test_low_score_inside_secondary_line_does_not_corroborate_primary():
    primary = DetectionBox(
        "text_free",
        (20, 20, 100, 60),
        0.60,
        provenance=("onnx_full",),
        evidence_scores=(("onnx_full", 0.60),),
    )
    secondary = DetectionBox(
        "text_free",
        (25, 25, 95, 55),
        0.34,
        provenance=("easyocr_secondary:easyocr",),
        evidence_scores=(("easyocr", 0.34),),
        text_boxes=((25, 25, 95, 55),),
        text="caption",
        text_lines=("caption",),
        text_box_scores=(0.34,),
    )

    fused = fuse_text_detections(
        [primary, secondary],
        secondary_candidate_threshold=0.35,
    )

    assert len(fused) == 2
    primary_result = next(item for item in fused if item.bbox == primary.bbox)
    fallback = next(item for item in fused if item.bbox == secondary.bbox)
    assert primary_result.score == pytest.approx(0.60)
    assert "easyocr" not in dict(primary_result.evidence_scores)
    assert fallback.review_reasons == ("fallback_detection",)


def test_unsplittable_legacy_secondary_block_is_retained_as_fallback():
    primary = DetectionBox(
        "text_free",
        (20, 20, 100, 60),
        0.70,
        provenance=("onnx_full",),
    )
    legacy_secondary = DetectionBox(
        "text_free",
        (25, 25, 120, 120),
        0.82,
        provenance=("easyocr_secondary:legacy",),
        text_boxes=((25, 25, 95, 55), (45, 90, 120, 120)),
        text="HELLO COUGH",
    )

    fused = fuse_text_detections([primary, legacy_secondary])

    assert len(fused) == 2
    fallback = next(item for item in fused if item.bbox == legacy_secondary.bbox)
    assert fallback.text == "HELLO COUGH"
    assert fallback.text_boxes == legacy_secondary.text_boxes
    assert fallback.review_reasons == ("fallback_detection",)


def test_fusion_prefers_easyocr_child_line_boxes_and_text():
    child_boxes = ((10, 20, 100, 40), (12, 48, 110, 68))
    primary = DetectionBox(
        "text_free",
        (8, 18, 112, 70),
        0.65,
        provenance=("onnx_full",),
        evidence_scores=(("onnx_full", 0.65),),
    )
    secondary = DetectionBox(
        "text_free",
        (10, 20, 110, 68),
        0.88,
        provenance=("easyocr_secondary:easyocr",),
        evidence_scores=(("easyocr", 0.88),),
        text_boxes=child_boxes,
        text="WE ARE STILL HERE",
        text_lines=("WE ARE", "STILL HERE"),
        text_box_scores=(0.88, 0.88),
    )

    fused = fuse_text_detections([primary, secondary])

    assert len(fused) == 1
    assert fused[0].bbox == primary.bbox
    assert fused[0].text_boxes == child_boxes
    assert fused[0].text == "WE ARE STILL HERE"
    evidence = dict(fused[0].evidence_scores)
    assert evidence["easyocr"] == pytest.approx(0.88)
    assert evidence["onnx_full"] == pytest.approx(0.65)


def test_secondary_paragraph_tail_is_owned_in_reading_order_not_score_order():
    """A confident tail must not be split before its connector line arrives."""

    primary = DetectionBox(
        "text_free",
        (806, 1244, 968, 1452),
        0.90,
        provenance=("onnx_full",),
    )
    lines = (
        ((840, 1248, 899, 1280), "AS", 0.74),
        ((902, 1250, 942, 1276), "WE", 0.97),
        ((852, 1274, 928, 1300), "WORK", 0.68),
        ((822, 1298, 956, 1324), "TOGETHER,", 0.88),
        ((828, 1322, 950, 1346), "WON'T WE", 0.79),
        ((840, 1346, 938, 1370), "END UP", 0.55),
        ((862, 1394, 916, 1418), "YOU", 0.66),
        ((832, 1416, 946, 1442), "KNOW...?", 0.70),
    )
    secondary = [
        DetectionBox(
            "text_free",
            bbox,
            score,
            provenance=("easyocr_secondary:easyocr",),
            evidence_scores=(("easyocr", score),),
            text_boxes=(bbox,),
            text=text,
            text_lines=(text,),
            text_box_scores=(score,),
        )
        for bbox, text, score in lines
    ]

    fused = fuse_text_detections(
        [primary, *secondary],
        secondary_candidate_threshold=0.35,
    )

    assert len(fused) == 1
    assert fused[0].bbox == primary.bbox
    assert fused[0].text_boxes == tuple(line[0] for line in lines)
    assert fused[0].text == "AS WE WORK TOGETHER, WON'T WE END UP YOU KNOW...?"
    assert "fallback_detection" not in fused[0].review_reasons


def test_hybrid_corroboration_retains_separate_engine_scores():
    class Static:
        def __init__(self, result):
            self.result = result

        def detect(self, _image):
            return self.result

    bbox = (20, 30, 100, 70)
    primary = Static(
        PageDetections(
            text_free=(
                DetectionBox(
                    "text_free",
                    bbox,
                    0.60,
                    provenance=("onnx_full",),
                    evidence_scores=(("onnx_full", 0.60),),
                ),
            )
        )
    )
    secondary = Static(
        PageDetections(
            text_free=(
                DetectionBox(
                    "text_free",
                    bbox,
                    0.88,
                    provenance=("easyocr",),
                    evidence_scores=(("easyocr", 0.88),),
                ),
            ),
            joint=False,
        )
    )
    detector = HybridComicDetector(primary, secondary)

    result = detector.detect(np.zeros((120, 120, 3), dtype=np.uint8))

    assert len(result.text_free) == 1
    detection = result.text_free[0]
    assert detection.score == pytest.approx(0.68)
    assert dict(detection.evidence_scores) == {
        "onnx_full": 0.60,
        "easyocr": 0.88,
    }
    assert "fallback_detection" not in detection.review_reasons


def test_hybrid_paddle_corroboration_uses_generic_child_geometry_and_provenance():
    class Static:
        def __init__(self, result):
            self.result = result

        def detect(self, _image):
            return self.result

    class Runtime:
        def detect_lines(self, _image):
            return [
                {"bbox": (22, 32, 98, 48), "text": "A", "confidence": 0.86},
                {
                    "bbox": (20, 50, 100, 70),
                    "text": "GIVABLE!",
                    "confidence": 0.90,
                },
            ]

    primary = Static(
        PageDetections(
            text_free=(
                DetectionBox(
                    "text_free",
                    (18, 28, 104, 74),
                    0.64,
                    provenance=("onnx_full",),
                    evidence_scores=(("onnx_full", 0.64),),
                ),
            )
        )
    )
    detector = HybridComicDetector(
        primary,
        PaddleOcrTextDetector(runtime=Runtime(), confidence_threshold=0.35),
    )

    result = detector.detect(np.zeros((100, 120, 3), dtype=np.uint8))

    assert len(result.text_free) == 1
    detection = result.text_free[0]
    assert detection.bbox == (18, 28, 104, 74)
    assert detection.text_boxes == ((22, 32, 98, 48), (20, 50, 100, 70))
    assert detection.text == "A GIVABLE!"
    assert "paddleocr_secondary:onnxruntime" in detection.provenance
    assert dict(detection.evidence_scores)["paddleocr"] == pytest.approx(0.90)
