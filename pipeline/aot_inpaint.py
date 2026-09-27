"""AOT inpainting for manga.

Faithful inference-only port of the ``AOTGenerator`` from
``zyddnys/manga-image-translator`` (``manga_translator/inpainting/
inpainting_aot.py``), loaded from the SafeTensors conversion at
``mayocream/aot-inpainting``.  Only the pieces needed for evaluation are
included; the training-time discriminator and res-blocks are omitted.

The generator takes four channels (mask + RGB image), expects the image in
``[-1, 1]``, and returns three RGB channels clipped to ``[-1, 1]``.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

logger = logging.getLogger(__name__)

AOT_MAX_SIDE = 1024
# Context ring added around the mask bounding box before cropping the ROI.
AOT_CONTEXT_RATIO = 0.125
# Generator convolutions are stride-2 twice, so the working size must be a
# multiple of 4 (the checkpoint's ``pad_multiple`` is 8 for headroom).
AOT_PAD_MULTIPLE = 8
# The dilation-16 block reflects by 16px, so after the two stride-2 head
# convolutions each side must exceed 16.  128 keeps the pre-head minimum at
# 32 and avoids a wasted (and failing) inference on tiny glyph ROIs.
AOT_MIN_SIDE = 128


def relu_nf(x):
    return F.relu(x) * 1.7139588594436646


class LambdaLayer(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f = f

    def forward(self, x):
        return self.f(x)


class ScaledWSConv2d(nn.Conv2d):
    """2D convolution with Scaled Weight Standardization."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
        gain=True,
        eps=1e-4,
    ):
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
        )
        if gain:
            self.gain = nn.Parameter(torch.ones(self.out_channels, 1, 1, 1))
        else:
            self.gain = None
        self.eps = eps

    def get_weight(self):
        fan_in = np.prod(self.weight.shape[1:])
        var, mean = torch.var_mean(self.weight, dim=(1, 2, 3), keepdims=True)
        scale = torch.rsqrt(
            torch.max(var * fan_in, torch.tensor(self.eps).to(var.device))
        ) * self.gain.view_as(var).to(var.device)
        shift = mean * scale
        return self.weight * scale - shift

    def forward(self, x):
        return F.conv2d(
            x,
            self.get_weight(),
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


class ScaledWSTransposeConv2d(nn.ConvTranspose2d):
    """2D transposed convolution with Scaled Weight Standardization."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        output_padding=0,
        groups=1,
        bias=True,
        dilation=1,
        gain=True,
        eps=1e-4,
    ):
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            output_padding,
            groups,
            bias,
            dilation,
            "zeros",
        )
        if gain:
            self.gain = nn.Parameter(torch.ones(self.in_channels, 1, 1, 1))
        else:
            self.gain = None
        self.eps = eps

    def get_weight(self):
        fan_in = np.prod(self.weight.shape[1:])
        var, mean = torch.var_mean(self.weight, dim=(1, 2, 3), keepdims=True)
        scale = torch.rsqrt(
            torch.max(var * fan_in, torch.tensor(self.eps).to(var.device))
        ) * self.gain.view_as(var).to(var.device)
        shift = mean * scale
        return self.weight * scale - shift

    def forward(self, x, output_size=None):
        output_padding = self._output_padding(
            x,
            output_size,
            self.stride,
            self.padding,
            self.kernel_size,
            self.dilation,
        )
        return F.conv_transpose2d(
            x,
            self.get_weight(),
            self.bias,
            self.stride,
            self.padding,
            output_padding,
            self.groups,
            self.dilation,
        )


class GatedWSConvPadded(nn.Module):
    def __init__(self, in_ch, out_ch, ks, stride=1, dilation=1):
        super().__init__()
        self.padding = nn.ReflectionPad2d(((ks - 1) * dilation) // 2)
        self.conv = ScaledWSConv2d(
            in_ch, out_ch, kernel_size=ks, stride=stride, dilation=dilation
        )
        self.conv_gate = ScaledWSConv2d(
            in_ch, out_ch, kernel_size=ks, stride=stride, dilation=dilation
        )

    def forward(self, x):
        x = self.padding(x)
        signal = self.conv(x)
        gate = torch.sigmoid(self.conv_gate(x))
        return signal * gate * 1.8


class GatedWSTransposeConvPadded(nn.Module):
    def __init__(self, in_ch, out_ch, ks, stride=1):
        super().__init__()
        self.conv = ScaledWSTransposeConv2d(
            in_ch, out_ch, kernel_size=ks, stride=stride, padding=(ks - 1) // 2
        )
        self.conv_gate = ScaledWSTransposeConv2d(
            in_ch, out_ch, kernel_size=ks, stride=stride, padding=(ks - 1) // 2
        )

    def forward(self, x):
        signal = self.conv(x)
        gate = torch.sigmoid(self.conv_gate(x))
        return signal * gate * 1.8


def my_layer_norm(feat):
    mean = feat.mean((2, 3), keepdim=True)
    std = feat.std((2, 3), keepdim=True) + 1e-9
    feat = 2 * (feat - mean) / std - 1
    return 5 * feat


class AOTBlock(nn.Module):
    def __init__(self, dim, rates=(2, 4, 8, 16)):
        super().__init__()
        self.rates = rates
        for index, rate in enumerate(rates):
            setattr(
                self,
                f"block{str(index).zfill(2)}",
                nn.Sequential(
                    nn.ReflectionPad2d(rate),
                    nn.Conv2d(dim, dim // 4, 3, padding=0, dilation=rate),
                    nn.ReLU(True),
                ),
            )
        self.fuse = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, 3, padding=0, dilation=1),
        )
        self.gate = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, 3, padding=0, dilation=1),
        )

    def forward(self, x):
        out = torch.cat(
            [
                getattr(self, f"block{str(index).zfill(2)}")(x)
                for index in range(len(self.rates))
            ],
            dim=1,
        )
        out = self.fuse(out)
        mask = torch.sigmoid(my_layer_norm(self.gate(x)))
        return x * (1 - mask) + out * mask


class AOTGenerator(nn.Module):
    def __init__(self, in_ch=4, out_ch=3, ch=32):
        super().__init__()
        self.head = nn.Sequential(
            GatedWSConvPadded(in_ch, ch, 3, stride=1),
            LambdaLayer(relu_nf),
            GatedWSConvPadded(ch, ch * 2, 4, stride=2),
            LambdaLayer(relu_nf),
            GatedWSConvPadded(ch * 2, ch * 4, 4, stride=2),
        )
        self.body_conv = nn.Sequential(*[AOTBlock(ch * 4) for _ in range(10)])
        self.tail = nn.Sequential(
            GatedWSConvPadded(ch * 4, ch * 4, 3, 1),
            LambdaLayer(relu_nf),
            GatedWSConvPadded(ch * 4, ch * 4, 3, 1),
            LambdaLayer(relu_nf),
            GatedWSTransposeConvPadded(ch * 4, ch * 2, 4, 2),
            LambdaLayer(relu_nf),
            GatedWSTransposeConvPadded(ch * 2, ch, 4, 2),
            LambdaLayer(relu_nf),
            GatedWSConvPadded(ch, out_ch, 3, stride=1),
        )

    def forward(self, img, mask):
        x = torch.cat([mask, img], dim=1)
        x = self.head(x)
        x = self.tail(self.body_conv(x))
        if self.training:
            return x
        return torch.clip(x, -1, 1)


def load_aot_state_dict(model: AOTGenerator, weights_path) -> None:
    """Load the converted checkpoint, failing closed on any key mismatch."""
    from safetensors.torch import load_file

    state = load_file(str(weights_path))
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise ValueError(
            "AOT state_dict mismatch: "
            f"missing={result.missing_keys[:8]} "
            f"unexpected={result.unexpected_keys[:8]}"
        )


def aot_inpaint(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """Inpaint ``mask`` into ``image_bgr`` with AOT.

    Returns the full-size BGR image, or ``None`` when the model is
    unavailable or inference fails so the caller can fall back safely.
    """
    try:
        return _aot_inpaint(image_bgr, mask)
    except Exception as exc:
        logger.warning("AOT inpaint failed: %s", exc)
        return None


def _aot_inpaint(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape[:2]
    ys, xs = np.nonzero(mask)
    if not len(ys):
        # Nothing to erase: never pay a model load for an empty mask.
        return image_bgr.copy()

    from pipeline.state import get_aot_model

    model, device = get_aot_model()

    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    pad_x = max(8, int((x2 - x1) * AOT_CONTEXT_RATIO))
    pad_y = max(8, int((y2 - y1) * AOT_CONTEXT_RATIO))
    rx1, ry1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    rx2, ry2 = min(width, x2 + pad_x), min(height, y2 + pad_y)
    roi = image_bgr[ry1:ry2, rx1:rx2]
    roi_mask = mask[ry1:ry2, rx1:rx2]
    roi_h, roi_w = roi.shape[:2]

    # The generator halves twice and the dilation-16 block reflects 16px, so
    # each working side must be a multiple of 8 and at least AOT_MIN_SIDE.
    scale = min(1.0, AOT_MAX_SIDE / max(roi_h, roi_w))
    work_h = max(AOT_MIN_SIDE, int(round(roi_h * scale)))
    work_w = max(AOT_MIN_SIDE, int(round(roi_w * scale)))
    work_h += (-work_h) % AOT_PAD_MULTIPLE
    work_w += (-work_w) % AOT_PAD_MULTIPLE

    roi_s = cv2.resize(roi, (work_w, work_h), interpolation=cv2.INTER_AREA)
    mask_s = cv2.resize(roi_mask, (work_w, work_h), interpolation=cv2.INTER_NEAREST)

    rgb = cv2.cvtColor(roi_s, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    rgb_tensor = torch.from_numpy(rgb.transpose(2, 0, 1)[None]).to(device)
    mask_tensor = torch.from_numpy(
        (mask_s > 0).astype(np.float32)[None, None]
    ).to(device)
    with torch.no_grad():
        output = model(rgb_tensor, mask_tensor)

    generated = output[0].float().cpu().numpy().transpose(1, 2, 0)
    generated = ((generated + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    generated_bgr = cv2.cvtColor(generated, cv2.COLOR_RGB2BGR)
    generated_bgr = cv2.resize(
        generated_bgr, (roi_w, roi_h), interpolation=cv2.INTER_CUBIC
    )

    result = image_bgr.copy()
    region = result[ry1:ry2, rx1:rx2]
    region[roi_mask > 0] = generated_bgr[roi_mask > 0]
    return result