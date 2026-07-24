"""Small original fixtures generated in code; no manga artwork is embedded."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class SyntheticFixture:
    name: str
    image: np.ndarray
    geometry: np.ndarray
    text_box: tuple[int, int, int, int] | None
    protected: np.ndarray
    kind: str = "dialogue"


def _base(name: str, geometry: np.ndarray, *, kind: str = "dialogue", border_touch=False):
    height, width = geometry.shape
    image = np.full((height, width, 3), 255, np.uint8)
    contour = cv2.morphologyEx(
        (geometry > 0).astype(np.uint8) * 255,
        cv2.MORPH_GRADIENT,
        np.ones((3, 3), np.uint8),
    )
    image[contour > 0] = 0
    ys, xs = np.nonzero(geometry)
    if len(xs) == 0:
        return SyntheticFixture(name, image, geometry, None, contour, kind)
    cx, cy = int(np.median(xs)), int(np.median(ys))
    if border_touch:
        x1, y1, x2, y2 = int(xs.min()), cy - 8, int(xs.min()) + 18, cy + 9
    else:
        x1, y1, x2, y2 = cx - 14, cy - 9, cx + 15, cy + 10
    cv2.putText(
        image,
        "Aa",
        (x1, y2 - 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    return SyntheticFixture(name, image, geometry, (x1, y1, x2, y2), contour, kind)


def fixtures() -> tuple[SyntheticFixture, ...]:
    height, width = 160, 220
    values: list[SyntheticFixture] = []

    oval = np.zeros((height, width), np.uint8)
    cv2.ellipse(oval, (110, 80), (75, 48), 0, 0, 360, 255, -1)
    values.append(_base("oval", oval))

    touching = np.zeros_like(oval)
    cv2.circle(touching, (78, 80), 48, 255, -1)
    cv2.circle(touching, (142, 80), 48, 255, -1)
    values.append(_base("touching-lobes", touching))

    neck = np.zeros_like(oval)
    cv2.circle(neck, (72, 80), 42, 255, -1)
    cv2.circle(neck, (148, 80), 42, 255, -1)
    cv2.rectangle(neck, (106, 75), (114, 85), 255, -1)
    values.append(_base("narrow-neck", neck))

    jagged = np.zeros_like(oval)
    points = np.array(
        [[28, 74], [46, 54], [43, 30], [76, 36], [98, 18], [120, 35],
         [151, 27], [158, 53], [193, 65], [175, 88], [187, 116],
         [150, 119], [129, 142], [104, 124], [72, 139], [61, 112], [30, 101]],
        np.int32,
    )
    cv2.fillPoly(jagged, [points], 255)
    values.append(_base("jagged-bubble", jagged))

    values.append(_base("glyph-touching-border", oval.copy(), border_touch=True))

    sfx = np.zeros_like(oval)
    cv2.rectangle(sfx, (65, 35), (155, 125), 255, -1)
    values.append(_base("sfx", sfx, kind="sfx"))

    tall = np.zeros_like(oval)
    cv2.ellipse(tall, (110, 80), (38, 68), 0, 0, 360, 255, -1)
    values.append(_base("layout-tall", tall))

    wide = np.zeros_like(oval)
    cv2.ellipse(wide, (110, 80), (92, 34), 0, 0, 360, 255, -1)
    values.append(_base("layout-wide", wide))

    empty = np.zeros_like(oval)
    values.append(_base("empty-page", empty, kind="empty"))
    return tuple(values)
