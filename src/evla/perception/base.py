"""The `Percept`: everything the planner is allowed to believe about the world.

This is the narrow waist of the whole system. The vision side produces one;
the planning side consumes one; neither knows anything else about the other.
That is what makes the counterfactual attribution experiment possible — swapping
`VLMPerception` for `OraclePerception` changes exactly one thing, so a change in
outcome is attributable to exactly one cause.

A `Percept` is a *belief*, not a fact. Its object ids are perception's own
labels (`obj_0`, `obj_1`), unrelated to the simulator's body ids and not stable
between frames. That is deliberate: an agent that could rely on stable ids
across re-perception would be getting object permanence for free, when tracking
identity through occlusion is part of the problem.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
from PIL import Image

SHAPES = ("cube", "cylinder", "tray")


@dataclass
class DetectedObject:
    """One object the vision system believes it can see."""

    id: str
    color: str
    shape: str
    xy: np.ndarray            # estimated centre on the table, metres
    top_z: float = 0.0        # estimated height of its top surface, metres
    base_z: float = 0.0       # estimated height of its underside
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    confidence: float = 1.0

    def __post_init__(self) -> None:
        self.xy = np.asarray(self.xy, dtype=float).reshape(2)

    @property
    def height(self) -> float:
        return max(0.0, float(self.top_z - self.base_z))

    def describe(self) -> str:
        return f"{self.color} {self.shape}"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "color": self.color,
            "shape": self.shape,
            "xy": [round(float(v), 4) for v in self.xy],
            "top_z": round(float(self.top_z), 4),
            "base_z": round(float(self.base_z), 4),
            "bbox": [int(v) for v in self.bbox],
            "confidence": round(float(self.confidence), 3),
        }


@dataclass
class Percept:
    """A parsed scene, as believed at one timestep."""

    objects: list[DetectedObject] = field(default_factory=list)
    source: str = "unknown"
    frame_size: tuple[int, int] = (0, 0)
    raw: str = ""             # the model's unparsed output, kept for debugging
    parse_repaired: bool = False
    parse_failed: bool = False

    def __len__(self) -> int:
        return len(self.objects)

    def __iter__(self):
        return iter(self.objects)

    def get(self, obj_id: str) -> DetectedObject | None:
        for o in self.objects:
            if o.id == obj_id:
                return o
        return None

    def of_shape(self, shape: str) -> list[DetectedObject]:
        return [o for o in self.objects if o.shape == shape]

    @property
    def trays(self) -> list[DetectedObject]:
        return self.of_shape("tray")

    def to_prompt(self) -> str:
        """The scene as the planner sees it.

        Coordinates are given in centimetres. Metres would put every meaningful
        distance three decimal places deep, where language models lose track of
        magnitude; centimetres keep the numbers in a range they handle reliably.
        """
        if not self.objects:
            return "(no objects detected)"
        rows = []
        for o in self.objects:
            rows.append(
                f"- {o.id}: {o.color} {o.shape} at x={o.xy[0] * 100:+.1f}cm, "
                f"y={o.xy[1] * 100:+.1f}cm, height={o.height * 100:.1f}cm"
            )
        return "\n".join(rows)

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "n": len(self.objects),
            "parse_repaired": self.parse_repaired,
            "parse_failed": self.parse_failed,
            "objects": [o.to_dict() for o in self.objects],
        }


@runtime_checkable
class Perception(Protocol):
    """Anything that turns a frame into a belief about the scene."""

    name: str

    def perceive(self, frame: Image.Image, instruction: str = "") -> Percept:
        ...
