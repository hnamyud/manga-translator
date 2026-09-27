import numpy as np
import torch

from pipeline.aot_inpaint import AOTGenerator, aot_inpaint


def test_generator_output_shape_and_range():
    model = AOTGenerator().eval()
    image = torch.rand(1, 3, 128, 128) * 2 - 1
    mask = (torch.rand(1, 1, 128, 128) > 0.5).float()
    with torch.no_grad():
        out = model(image, mask)
    assert out.shape == (1, 3, 128, 128)
    assert out.min() >= -1.0 and out.max() <= 1.0


def test_aot_inpaint_composites_only_masked_pixels(monkeypatch):
    class FakeModel(torch.nn.Module):
        def forward(self, image, mask):
            return torch.full_like(image, -1.0)

    monkeypatch.setattr(
        "pipeline.state.get_aot_model", lambda: (FakeModel().eval(), "cpu")
    )
    image = np.full((40, 40, 3), 200, dtype=np.uint8)
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[10:20, 10:20] = 255

    result = aot_inpaint(image, mask)

    assert result is not None
    assert np.array_equal(result[:10], image[:10])
    assert result[15, 15].max() < 10
    assert np.array_equal(result[30:, :], image[30:, :])


def test_aot_inpaint_returns_none_on_failure(monkeypatch):
    def boom():
        raise RuntimeError("no weights")

    monkeypatch.setattr("pipeline.state.get_aot_model", boom)
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[4:12, 4:12] = 255
    assert aot_inpaint(np.zeros((16, 16, 3), np.uint8), mask) is None


def test_aot_inpaint_handles_empty_mask(monkeypatch):
    monkeypatch.setattr(
        "pipeline.state.get_aot_model",
        lambda: (_ for _ in ()).throw(RuntimeError("should not load")),
    )
    image = np.full((8, 8, 3), 10, dtype=np.uint8)
    result = aot_inpaint(image, np.zeros((8, 8), np.uint8))
    assert result is not None
    assert np.array_equal(result, image)