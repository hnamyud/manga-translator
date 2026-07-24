import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from pipeline.paddle_ocr import (
    PaddleOcrInferenceError,
    PaddleOcrRuntime,
    PaddleOcrUnavailableError,
    PaddleTextLine,
)


def _runtime_with_fakes(
    tmp_path,
    monkeypatch,
    *,
    detection_results,
    recognition_results=(),
    detector_predict=None,
):
    detector_dir = tmp_path / "PP-OCRv5_mobile_det"
    recognizer_dir = tmp_path / "en_PP-OCRv5_mobile_rec"
    detector_dir.mkdir()
    recognizer_dir.mkdir()
    calls = {"detector_init": [], "recognizer_init": [], "detect": [], "recognize": []}

    class FakeTextDetection:
        def __init__(self, **kwargs):
            calls["detector_init"].append(kwargs)

        def predict(self, *, input, batch_size):
            calls["detect"].append((input.copy(), batch_size))
            if detector_predict is not None:
                return detector_predict(input, batch_size)
            return detection_results

    class FakeTextRecognition:
        def __init__(self, **kwargs):
            calls["recognizer_init"].append(kwargs)

        def predict(self, *, input, batch_size):
            calls["recognize"].append(([item.copy() for item in input], batch_size))
            if callable(recognition_results):
                return recognition_results(input, batch_size)
            return recognition_results

    monkeypatch.setitem(
        sys.modules,
        "paddleocr",
        SimpleNamespace(
            TextDetection=FakeTextDetection,
            TextRecognition=FakeTextRecognition,
        ),
    )
    runtime = PaddleOcrRuntime(detector_dir, recognizer_dir)
    return runtime, calls, detector_dir, recognizer_dir


def test_detect_lines_normalizes_bgr_boxes_scores_and_ltr_order(tmp_path, monkeypatch):
    detection_results = [
        {
            "res": {
                "dt_polys": np.asarray(
                    [
                        [[25, 5], [45, 5], [45, 15], [25, 15]],
                        [[3, 22], [30, 22], [30, 32], [3, 32]],
                        [[2, 5], [20, 5], [20, 15], [2, 15]],
                        [[1, 1], [1, 1], [1, 1], [1, 1]],
                        [[35, 20], [42, 27], [35, 34], [28, 27]],
                    ],
                    dtype=np.float32,
                ),
                "dt_scores": [1.2, 0.7, 0.8, 0.9, 0.6],
            }
        }
    ]
    runtime, calls, detector_dir, recognizer_dir = _runtime_with_fakes(
        tmp_path,
        monkeypatch,
        detection_results=detection_results,
    )

    lines = runtime.detect_lines(Image.new("RGB", (50, 40), "red"))

    assert [line.bbox for line in lines] == [
        (2, 5, 20, 15),
        (25, 5, 45, 15),
        (3, 22, 30, 32),
        (28, 20, 42, 34),
    ]
    assert [line.detection_confidence for line in lines] == [0.8, 1.0, 0.7, 0.6]
    assert len(set(lines[-1].polygon)) == 4
    assert calls["detect"][0][0][0, 0].tolist() == [0, 0, 255]
    assert calls["detect"][0][1] == 1
    assert calls["detector_init"] == [
        {
            "model_name": "PP-OCRv5_mobile_det",
            "model_dir": str(detector_dir.resolve()),
            "engine": "onnxruntime",
            "device": "cpu",
            "enable_hpi": False,
        }
    ]
    assert calls["recognizer_init"][0]["model_name"] == "en_PP-OCRv5_mobile_rec"
    assert calls["recognizer_init"][0]["model_dir"] == str(recognizer_dir.resolve())


def test_recognize_perspective_crops_batches_and_weights_confidence(tmp_path, monkeypatch):
    detection_results = [
        {
            "dt_polys": [
                [[4, 25], [31, 23], [32, 33], [5, 35]],
                [[2, 4], [22, 2], [23, 10], [3, 12]],
            ],
            "dt_scores": [0.75, 0.95],
        }
    ]
    recognition_results = [
        {"rec_text": " Let's ", "rec_score": 0.8},
        {"res": {"rec_text": "go-now!", "rec_score": 0.6}},
    ]
    runtime, calls, _detector_dir, _recognizer_dir = _runtime_with_fakes(
        tmp_path,
        monkeypatch,
        detection_results=detection_results,
        recognition_results=recognition_results,
    )

    result = runtime.recognize(Image.new("RGB", (40, 40), (20, 40, 60)))

    assert result.text == "Let's go-now!"
    assert result.confidence == pytest.approx((0.8 * 5 + 0.6 * 7) / 12)
    assert [line.text for line in result.lines] == ["Let's", "go-now!"]
    assert [line.detection_confidence for line in result.lines] == [0.95, 0.75]
    assert [line.recognition_confidence for line in result.lines] == [0.8, 0.6]
    crops, batch_size = calls["recognize"][0]
    assert batch_size == 2
    assert len(crops) == 2
    assert all(crop.flags.c_contiguous for crop in crops)
    assert all(crop.shape[1] > crop.shape[0] for crop in crops)
    assert crops[0][0, 0].tolist() == [60, 40, 20]


def test_ndarray_color_order_is_explicit_and_provided_lines_skip_detection(
    tmp_path,
    monkeypatch,
):
    runtime, calls, _detector_dir, _recognizer_dir = _runtime_with_fakes(
        tmp_path,
        monkeypatch,
        detection_results=[],
        recognition_results=[{"rec_text": "A", "rec_score": 0.9}],
    )
    rgb = np.zeros((12, 20, 3), dtype=np.uint8)
    rgb[:, :] = (255, 0, 0)
    line = PaddleTextLine(
        polygon=((1, 1), (18, 1), (18, 10), (1, 10)),
        bbox=(1, 1, 18, 10),
        detection_confidence=0.7,
    )

    result = runtime.recognize(rgb, lines=[line], array_color_order="rgb")

    assert result.text == "A"
    assert calls["detect"] == []
    crops, _batch_size = calls["recognize"][0]
    assert crops[0][0, 0].tolist() == [0, 0, 255]


def test_tall_line_crop_is_rotated_for_horizontal_recognition(tmp_path, monkeypatch):
    runtime, calls, _detector_dir, _recognizer_dir = _runtime_with_fakes(
        tmp_path,
        monkeypatch,
        detection_results=[
            {
                "dt_polys": [[[5, 2], [13, 2], [13, 30], [5, 30]]],
                "dt_scores": [0.8],
            }
        ],
        recognition_results=[{"rec_text": "VERT", "rec_score": 0.7}],
    )

    runtime.recognize(np.zeros((35, 20, 3), dtype=np.uint8))

    crop = calls["recognize"][0][0][0]
    assert crop.shape[:2] == (8, 28)


def test_bad_backend_result_is_reported_as_inference_failure(tmp_path, monkeypatch):
    runtime, _calls, _detector_dir, _recognizer_dir = _runtime_with_fakes(
        tmp_path,
        monkeypatch,
        detection_results=[object()],
    )

    with pytest.raises(PaddleOcrInferenceError, match="Unexpected PaddleOCR result"):
        runtime.detect_lines(np.zeros((20, 20, 3), dtype=np.uint8))


def test_missing_model_directory_fails_before_import(tmp_path):
    with pytest.raises(PaddleOcrUnavailableError, match="detector model directory"):
        PaddleOcrRuntime(tmp_path / "missing", tmp_path / "also-missing")


def test_runtime_serializes_predictor_access(tmp_path, monkeypatch):
    active = 0
    max_active = 0
    active_lock = threading.Lock()

    def detector_predict(_input, _batch_size):
        nonlocal active, max_active
        with active_lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.02)
        with active_lock:
            active -= 1
        return []

    runtime, _calls, _detector_dir, _recognizer_dir = _runtime_with_fakes(
        tmp_path,
        monkeypatch,
        detection_results=[],
        detector_predict=detector_predict,
    )
    threads = [
        threading.Thread(
            target=runtime.detect_lines,
            args=(np.zeros((8, 8, 3), dtype=np.uint8),),
        )
        for _ in range(3)
    ]

    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert max_active == 1
