"""Perception degraded by a parameterised error model.

Two uses, and it is worth being clear that neither is "a cheap stand-in for the
VLM in the headline results". It never appears in a headline number.

**1. Testing.** The runner, the replanning loop, and the attribution engine all
need imperfect perception to exercise their interesting paths — a grasp has to
miss for the replanner to have anything to do. Driving that from a seeded error
model makes those tests fast, deterministic, and runnable with no GPU.

**2. The perception-quality sweep.** This is the more valuable use. Because the
error model has knobs, we can sweep them and plot task success against
perception quality directly, which answers a question the four fixed arms
cannot: *how good would the eyes have to be?* If success is flat between 10mm
and 25mm of localisation error and then collapses, that locates a threshold and
tells you what a better vision model would actually buy — rather than leaving
"improve perception" as an unquantified gesture.

The knobs are deliberately the same quantities `scoring.py` measures — miss
rate, false-positive rate, colour confusion rate, position error — so a sweep
point can be stated in the same units as the real models' measured scores, and
the VLM can be located on the sweep curve.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from evla.perception.base import DetectedObject, Percept
from evla.perception.oracle import MIN_VISIBLE
from evla.sim.render import RenderConfig, ground_truth_boxes
from evla.sim.scene import CONFUSABLE_PAIRS, PALETTE

# Which colours get confused with which. Errors are drawn from the confusable
# partner where one exists, because that is how real colour errors distribute —
# a model calls crimson "red", not "green". Uniform-random relabelling would be
# a much easier error for a planner to notice and recover from, and would make
# the sweep optimistic.
_CONFUSION: dict[str, str] = {}
for _a, _b in CONFUSABLE_PAIRS:
    _CONFUSION[_a] = _b
    _CONFUSION[_b] = _a


@dataclass
class NoiseProfile:
    """How bad the eyes are. All rates are per-object, per-frame."""

    miss_rate: float = 0.0            # visible object omitted
    false_positive_rate: float = 0.0  # objects invented, as a fraction of the true count
    color_error_rate: float = 0.0     # reported as its confusable partner
    shape_error_rate: float = 0.0     # cube <-> cylinder
    position_sigma: float = 0.0       # metres, isotropic gaussian
    occlusion_miss_boost: float = 2.0  # partly hidden objects are missed more often

    @classmethod
    def perfect(cls) -> "NoiseProfile":
        return cls()

    def to_dict(self) -> dict:
        return {
            "miss_rate": self.miss_rate,
            "false_positive_rate": self.false_positive_rate,
            "color_error_rate": self.color_error_rate,
            "shape_error_rate": self.shape_error_rate,
            "position_sigma_mm": round(self.position_sigma * 1000, 1),
        }


class NoisyPerception:
    """Ground truth, corrupted by a seeded error model."""

    def __init__(self, env, profile: NoiseProfile | None = None, seed: int = 0,
                 min_visible: float = MIN_VISIBLE):
        self.env = env
        self.profile = profile or NoiseProfile()
        self.min_visible = min_visible
        self.name = "noisy"
        self._rng = np.random.default_rng(seed)

    def attach(self, env) -> None:
        """Bind to the environment the runner just created for this episode."""
        self.env = env

    def perceive(self, frame: Image.Image, instruction: str = "") -> Percept:
        scene, cfg = self.env.scene, self.env.cfg
        p, rng = self.profile, self._rng
        boxes = ground_truth_boxes(scene, cfg, min_visible=self.min_visible)

        objects: list[DetectedObject] = []
        for i, body in enumerate(scene.bodies):
            box = boxes.get(body.id)
            if box is None or scene.gripper.holding == body.id:
                continue

            # Partly occluded objects are harder to see, so the miss rate rises
            # with how much of them is hidden.
            hidden = 1.0 - box.visible_fraction
            miss = min(1.0, p.miss_rate * (1.0 + p.occlusion_miss_boost * hidden))
            if rng.random() < miss:
                continue

            color = body.color
            if rng.random() < p.color_error_rate:
                color = _CONFUSION.get(color) or _pick_other_color(rng, color)

            shape = body.kind
            if shape != "tray" and rng.random() < p.shape_error_rate:
                shape = "cylinder" if shape == "cube" else "cube"

            xy = body.pos[:2] + rng.normal(0.0, p.position_sigma, 2)

            objects.append(
                DetectedObject(
                    id=f"obj_{i}", color=color, shape=shape, xy=xy,
                    top_z=float(body.top_z), base_z=float(body.pos[2]),
                    bbox=box.bbox, confidence=1.0,
                )
            )

        n_fp = int(rng.poisson(p.false_positive_rate * max(1, len(boxes))))
        for k in range(n_fp):
            objects.append(_hallucination(rng, k, cfg))

        return Percept(objects=objects, source=self.name,
                       frame_size=(cfg.width, cfg.height))


def _pick_other_color(rng: np.random.Generator, current: str) -> str:
    options = [c for c in PALETTE if c != current]
    return str(rng.choice(options))


def _hallucination(rng: np.random.Generator, k: int, cfg: RenderConfig) -> DetectedObject:
    """An object that is not there, placed somewhere plausible on the table."""
    return DetectedObject(
        id=f"ghost_{k}",
        color=str(rng.choice(list(PALETTE))),
        shape=str(rng.choice(["cube", "cylinder"])),
        xy=np.array([rng.uniform(-0.26, 0.26), rng.uniform(-0.19, 0.19)]),
        top_z=float(rng.uniform(0.04, 0.09)),
        base_z=0.0,
        bbox=(0, 0, 0, 0),
        confidence=float(rng.uniform(0.3, 0.8)),
    )
