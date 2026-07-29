"""Vision-language scene parsing: a frame in, a structured `Percept` out.

The model is asked for a JSON list of objects with 2D bounding boxes, not for
metric table coordinates. That split is deliberate. Bounding boxes are what
vision-language models are actually trained to produce, and they are checkable
against the image. Metric positions in the table's frame are not something the
model could know — it has never been told where the origin is or which way +y
points — so asking for them would be inviting confident nonsense.

Geometry closes the gap: the camera is calibrated and objects rest on a known
plane, so one ray plus one plane recovers a unique 3D point. That is the same
decomposition a real perception stack uses, and it keeps the model responsible
for the part it can do (what is where in the image) and the geometry
responsible for the part it cannot.

Parsing is defensive. A model that returns prose around its JSON, or trailing
commas, or boxes in the wrong order, should not crash an episode — those are
recorded as repairs so the report can say how often they happened.
"""

from __future__ import annotations

import json
import re

import numpy as np
from PIL import Image

from evla.perception.base import SHAPES, DetectedObject, Percept
from evla.sim.render import Camera, RenderConfig, bbox_to_table_xy

COLOR_VOCAB = (
    "red", "crimson", "blue", "navy", "green", "olive",
    "yellow", "orange", "purple", "gray",
)

SYSTEM_PROMPT = (
    "You are a precise visual scene parser for a robot arm working at a table. "
    "You report only what is visible in the image. You never guess about "
    "objects you cannot see."
)

USER_PROMPT = """Look at this image of a robot tabletop and list EVERY object on the table.

For each object report:
  - "box": [x0, y0, x1, y1] pixel coordinates of its tight bounding box
  - "color": exactly one of {colors}
  - "shape": exactly one of {shapes}

Notes:
  - "tray" means a shallow open container with raised walls that other objects can be placed inside.
  - "cube" is a box-shaped solid; "cylinder" is round with a circular top.
  - Ignore the dark grey robot gripper and its vertical post. It is not an object.
  - Ignore shadows on the table.
  - If an object is mostly hidden behind another object, do not report it.
  - Distinguish similar colors carefully: red vs crimson, blue vs navy, yellow vs orange, green vs olive.

The image is {width} pixels wide and {height} pixels tall.

Respond with ONLY a JSON array, no other text. Example format:
[{{"box": [120, 200, 165, 245], "color": "red", "shape": "cube"}}]"""


def build_prompt(width: int, height: int) -> str:
    return USER_PROMPT.format(
        colors=", ".join(COLOR_VOCAB), shapes=", ".join(SHAPES),
        width=width, height=height,
    )


def _extract_json_array(text: str) -> tuple[list, bool]:
    """Pull a JSON array out of a model response. Returns (items, repaired)."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text.strip())

    try:
        parsed = json.loads(text)
        return (parsed if isinstance(parsed, list) else parsed.get("objects", [])), False
    except json.JSONDecodeError:
        pass

    # Repair path: find the outermost bracketed span and retry, dropping
    # trailing commas, which are far and away the most common defect.
    start, end = text.find("["), text.rfind("]")
    if start != -1 and end > start:
        candidate = re.sub(r",\s*([\]}])", r"\1", text[start:end + 1])
        try:
            return json.loads(candidate), True
        except json.JSONDecodeError:
            pass

    # Last resort: salvage whatever individual objects are well formed.
    items = []
    for m in re.finditer(r"\{[^{}]*\}", text):
        try:
            items.append(json.loads(re.sub(r",\s*}", "}", m.group(0))))
        except json.JSONDecodeError:
            continue
    return items, True


def _nearest(value: str, vocab) -> str | None:
    """Snap a model's word onto the vocabulary, tolerating close variants."""
    v = str(value).strip().lower()
    if v in vocab:
        return v
    for w in vocab:
        if w in v or v in w:
            return w
    return None


def percept_from_items(items: list, cam: Camera, cfg: RenderConfig, source: str,
                       raw: str = "", repaired: bool = False) -> Percept:
    """Turn parsed JSON records into a `Percept`, dropping malformed entries."""
    objects: list[DetectedObject] = []
    for k, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        box = item.get("box") or item.get("bbox") or item.get("bounding_box")
        if not (isinstance(box, (list, tuple)) and len(box) == 4):
            continue
        try:
            x0, y0, x1, y1 = (float(v) for v in box)
        except (TypeError, ValueError):
            continue
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        x0 = max(0.0, min(x0, cfg.width - 1))
        x1 = max(0.0, min(x1, cfg.width - 1))
        y0 = max(0.0, min(y0, cfg.height - 1))
        y1 = max(0.0, min(y1, cfg.height - 1))
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue

        color = _nearest(item.get("color", ""), COLOR_VOCAB)
        shape = _nearest(item.get("shape", ""), SHAPES)
        if color is None or shape is None:
            continue

        bbox = (int(x0), int(y0), int(x1), int(y1))
        xy = bbox_to_table_xy(bbox, cam)
        if not np.all(np.isfinite(xy)):
            continue
        top_z = max(0.0, float(cam.height_at(xy, bbox[1])))

        objects.append(
            DetectedObject(
                id=f"obj_{k}", color=color, shape=shape, xy=xy,
                top_z=top_z, base_z=0.0, bbox=bbox,
                confidence=float(item.get("confidence", 1.0)),
            )
        )

    return Percept(objects=objects, source=source, frame_size=(cfg.width, cfg.height),
                   raw=raw, parse_repaired=repaired, parse_failed=not objects)


class VLMPerception:
    """Scene parsing through a vision-language backend."""

    def __init__(self, backend, cfg: RenderConfig | None = None, name: str = "vlm"):
        self.backend = backend
        self.cfg = cfg or RenderConfig()
        self.cam = Camera(self.cfg, scale=1)
        self.name = name

    def perceive(self, frame: Image.Image, instruction: str = "") -> Percept:
        raw = self.backend.complete_vision(
            system=SYSTEM_PROMPT,
            prompt=build_prompt(self.cfg.width, self.cfg.height),
            images=[frame],
            purpose="perceive",
        )
        items, repaired = _extract_json_array(raw)
        return percept_from_items(items, self.cam, self.cfg, self.name, raw, repaired)
