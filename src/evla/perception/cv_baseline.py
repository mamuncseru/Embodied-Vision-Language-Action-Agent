"""A classical colour-segmentation detector — the floor the VLM must beat.

This baseline exists to keep the project honest. "We used a vision-language
model and the agent worked" is not a result if fifty lines of OpenCV would have
parsed these scenes just as well. Rendered synthetic scenes with saturated
flat-shaded colours are exactly the regime where classical CV is strong, so
this is a genuine contender rather than a straw man, and on the `clean` tier it
may well win.

Where it should struggle is where the interesting cases live: confusable colour
pairs that differ by a few units of hue, partially occluded objects whose
contours merge with their occluder, and the cube/cylinder distinction, which is
a question about 3D shape that colour segmentation has no access to.

It gets the same advantages the VLM prompt gets — the colour vocabulary and the
shape vocabulary — so the comparison is fair.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from evla.perception.base import DetectedObject, Percept
from evla.sim.render import Camera, RenderConfig, bbox_to_table_xy

# Palette duplicated here rather than imported from `evla.sim.scene`: this
# module sits on the perceive-plan-act path and may not reach ground truth
# (see tests/test_contracts.py). A real detector would be given a colour
# vocabulary too, so having it is fair — reading it from the simulator is not.
PALETTE_RGB: dict[str, tuple[int, int, int]] = {
    "red": (198, 48, 44),
    "crimson": (168, 32, 62),
    "blue": (48, 84, 196),
    "navy": (32, 58, 138),
    "green": (52, 158, 74),
    "olive": (120, 138, 52),
    "yellow": (226, 196, 54),
    "orange": (230, 132, 42),
    "purple": (138, 72, 182),
    "gray": (142, 142, 148),
}

MIN_AREA = 220          # pixels; below this it is speckle or a shadow edge
TRAY_ASPECT = 1.65      # width/height above which a blob reads as a tray
TRAY_MIN_AREA = 2600


def _lab(rgb: tuple[int, int, int]) -> np.ndarray:
    patch = np.array([[list(rgb)]], dtype=np.uint8)
    return cv2.cvtColor(patch, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)


_PALETTE_LAB = {name: _lab(rgb) for name, rgb in PALETTE_RGB.items()}


def _classify_color(mean_rgb: np.ndarray) -> tuple[str, float]:
    """Nearest palette colour in Lab, with lightness down-weighted.

    Lambertian shading moves a face's lightness a long way while leaving its
    hue nearly intact, so full-weight L would classify a shadowed red face as
    a different colour entirely. Down-weighting L to 0.35 keeps the decision
    mostly chromatic.
    """
    lab = _lab(tuple(int(v) for v in mean_rgb))
    best, best_d = "gray", 1e9
    for name, ref in _PALETTE_LAB.items():
        d = np.sqrt(0.35 * (lab[0] - ref[0]) ** 2 + (lab[1] - ref[1]) ** 2
                    + (lab[2] - ref[2]) ** 2)
        if d < best_d:
            best, best_d = name, float(d)
    confidence = float(np.clip(1.0 - best_d / 60.0, 0.05, 1.0))
    return best, confidence


def _classify_shape(contour, bbox: tuple[int, int, int, int], mask: np.ndarray) -> str:
    """Distinguish tray / cylinder / cube from silhouette geometry alone.

    A tray is wide and flat. A cylinder's silhouette is a rectangle capped by an
    ellipse, so its convex hull is smooth and polygon approximation needs many
    vertices; a cube renders as a hexagon whose hull is well captured by few.
    That vertex count is the discriminator, and it is genuinely weak — which is
    the point of a floor.
    """
    x0, y0, x1, y1 = bbox
    w, h = max(1, x1 - x0), max(1, y1 - y0)
    area = cv2.contourArea(contour)

    if w / h >= TRAY_ASPECT and area >= TRAY_MIN_AREA:
        return "tray"

    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.022 * peri, True)
    return "cylinder" if len(approx) >= 8 else "cube"


class CVPerception:
    """Colour-threshold + contour detector."""

    name = "cv"

    def __init__(self, cfg: RenderConfig | None = None):
        self.cfg = cfg or RenderConfig()
        self.cam = Camera(self.cfg, scale=1)

    def perceive(self, frame: Image.Image, instruction: str = "") -> Percept:
        rgb = np.asarray(frame.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        blur = cv2.medianBlur(bgr, 5)
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

        # The table is a desaturated tan and the backdrop is dark; objects are
        # saturated. Saturation plus value separates them without needing a
        # per-colour threshold.
        sat, val = hsv[:, :, 1], hsv[:, :, 2]
        fg = ((sat > 70) & (val > 55)).astype(np.uint8) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        objects: list[DetectedObject] = []
        for k, cnt in enumerate(contours):
            if cv2.contourArea(cnt) < MIN_AREA:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            bbox = (int(x), int(y), int(x + w), int(y + h))

            blob = np.zeros(fg.shape, np.uint8)
            cv2.drawContours(blob, [cnt], -1, 255, -1)
            mean_rgb = cv2.mean(rgb, mask=blob)[:3]

            color, conf = _classify_color(np.array(mean_rgb))
            shape = _classify_shape(cnt, bbox, blob)

            xy = bbox_to_table_xy(bbox, self.cam)
            if not np.all(np.isfinite(xy)):
                continue
            top_z = max(0.0, float(self.cam.height_at(xy, bbox[1])))

            objects.append(
                DetectedObject(
                    id=f"obj_{k}", color=color, shape=shape, xy=xy,
                    top_z=top_z, base_z=0.0, bbox=bbox, confidence=conf,
                )
            )

        return Percept(objects=objects, source=self.name,
                       frame_size=(self.cfg.width, self.cfg.height))
