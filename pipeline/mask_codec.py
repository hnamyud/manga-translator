"""Lossless, JSON-native encoding for cropped binary page masks.

The detector and inpaint stages need the exact binary support of a bubble.
An external polygon is useful as a preview, but it cannot represent internal
holes and therefore must not be used as the authoritative safety clip.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


MASK_ENCODING = "rle-row-major-v1"
_MAX_MASK_PIXELS = 100_000_000


def _integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{label} must be an integer")
    return int(value)


def _integer_pair(value: Any, label: str) -> tuple[int, int]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 2:
        raise ValueError(f"{label} must contain exactly two integers")
    return (_integer(value[0], f"{label}[0]"), _integer(value[1], f"{label}[1]"))


@dataclass(frozen=True, slots=True)
class MaskRLE:
    """A tight, page-positioned crop encoded as alternating zero/one runs.

    ``origin`` is ``(x, y)`` in page coordinates, ``size`` is ``(height,
    width)``, and ``counts`` describes a C-order (row-major) flattened crop.
    Counts always start with the zero-valued run; that first run may be zero
    when the crop begins with foreground.
    """

    origin: tuple[int, int]
    size: tuple[int, int]
    counts: tuple[int, ...]
    encoding: str = MASK_ENCODING

    def __post_init__(self) -> None:
        if self.encoding != MASK_ENCODING:
            raise ValueError(f"Unsupported mask encoding: {self.encoding}")
        x, y = (_integer(value, "mask origin") for value in self.origin)
        height, width = (_integer(value, "mask size") for value in self.size)
        if x < 0 or y < 0:
            raise ValueError("mask origin must be non-negative")
        if height <= 0 or width <= 0:
            raise ValueError("mask size must be positive")
        pixel_count = height * width
        if pixel_count > _MAX_MASK_PIXELS:
            raise ValueError("mask exceeds the maximum decoded size")

        counts = tuple(_integer(value, "mask run") for value in self.counts)
        if len(counts) < 2 or len(counts) > pixel_count + 1:
            raise ValueError("mask run count is invalid")
        if counts[0] < 0 or any(value <= 0 for value in counts[1:]):
            raise ValueError("only the first mask run may be zero")
        if sum(counts) != pixel_count:
            raise ValueError("mask runs do not cover the declared crop size")
        if sum(counts[1::2]) <= 0:
            raise ValueError("mask contains no foreground pixels")

        object.__setattr__(self, "origin", (x, y))
        object.__setattr__(self, "size", (height, width))
        object.__setattr__(self, "counts", counts)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any] | MaskRLE) -> MaskRLE:
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise ValueError("mask must be a JSON object")
        return cls(
            encoding=str(value.get("encoding", "")),
            origin=_integer_pair(value.get("origin"), "mask origin"),
            size=_integer_pair(value.get("size"), "mask size"),
            counts=tuple(value.get("counts") or ()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "encoding": self.encoding,
            "origin": list(self.origin),
            "size": list(self.size),
            "counts": list(self.counts),
        }


def encode_mask(mask: np.ndarray) -> MaskRLE | None:
    """Encode the tight non-zero crop of a two-dimensional mask."""

    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError("mask must be a two-dimensional array")
    binary = array > 0
    ys, xs = np.nonzero(binary)
    if len(xs) == 0:
        return None

    x1 = int(np.min(xs))
    y1 = int(np.min(ys))
    x2 = int(np.max(xs)) + 1
    y2 = int(np.max(ys)) + 1
    flat = binary[y1:y2, x1:x2].reshape(-1, order="C").astype(np.uint8)
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    lengths = np.diff(np.concatenate(([0], changes, [flat.size]))).astype(np.int64)
    counts = lengths.tolist()
    if int(flat[0]) == 1:
        counts.insert(0, 0)
    return MaskRLE(
        origin=(x1, y1),
        size=(y2 - y1, x2 - x1),
        counts=tuple(int(value) for value in counts),
    )


def decode_crop(mask_rle: MaskRLE | Mapping[str, Any]) -> np.ndarray:
    """Decode an RLE to its tight uint8 0/255 crop."""

    encoded = MaskRLE.from_dict(mask_rle)
    height, width = encoded.size
    flat = np.zeros(height * width, dtype=np.uint8)
    cursor = 0
    foreground = False
    for count in encoded.counts:
        end = cursor + count
        if foreground and count:
            flat[cursor:end] = 255
        cursor = end
        foreground = not foreground
    return flat.reshape((height, width), order="C")


def decode_page_mask(
    mask_rle: MaskRLE | Mapping[str, Any],
    image_shape: tuple[int, ...] | Sequence[int],
) -> np.ndarray:
    """Decode and place an RLE into a validated page-sized mask."""

    encoded = MaskRLE.from_dict(mask_rle)
    if len(image_shape) < 2:
        raise ValueError("image shape must contain height and width")
    page_height = _integer(image_shape[0], "image height")
    page_width = _integer(image_shape[1], "image width")
    if page_height <= 0 or page_width <= 0:
        raise ValueError("image dimensions must be positive")
    x, y = encoded.origin
    height, width = encoded.size
    if x + width > page_width or y + height > page_height:
        raise ValueError("mask crop lies outside the page")
    page = np.zeros((page_height, page_width), dtype=np.uint8)
    page[y:y + height, x:x + width] = decode_crop(encoded)
    return page


def mask_bounds(mask_rle: MaskRLE | Mapping[str, Any]) -> tuple[int, int, int, int]:
    encoded = MaskRLE.from_dict(mask_rle)
    x, y = encoded.origin
    height, width = encoded.size
    return (x, y, x + width, y + height)
