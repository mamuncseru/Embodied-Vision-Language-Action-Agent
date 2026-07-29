"""Ground-truth perception — the ceiling, and the counterfactual probe.

Reads the true scene graph, so it is excluded from every headline number. It
exists to answer "would perfect eyes have saved this episode?", which is half
of the attribution ladder.

**What "perfect" means here matters, and is a deliberate choice.**

By default the oracle reports only objects that are *actually visible in the
frame* — exact colour, shape, and position for those, and silence about the
rest. It is a perfect vision system, not a clairvoyant one.

The alternative was tempting and wrong. An oracle that reports hidden objects
too would make every `occluded_search` episode trivially winnable, and the
attribution ladder would then blame *perception* for every occlusion failure.
But no vision model can see through a cylinder; the agent's real job in those
episodes is to notice that the object it needs is absent, move the occluder,
and look again. That is a planning capability, and when it is missing the
failure should be recorded as a planning failure. Setting `visible_only=False`
gives the clairvoyant variant, which is useful for diagnosis and is never used
in the attribution ladder.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from evla.perception.base import DetectedObject, Percept
from evla.sim.render import RenderConfig, ground_truth_boxes
from evla.sim.scene import Scene

# Below this visible fraction, a real vision system has essentially nothing to
# go on, so the oracle stays quiet about the object.
MIN_VISIBLE = 0.10


class OraclePerception:
    """Perfect perception of whatever the camera can actually see."""

    def __init__(self, env, visible_only: bool = True, min_visible: float = MIN_VISIBLE):
        self.env = env
        self.visible_only = visible_only
        self.min_visible = min_visible
        self.name = "oracle" if visible_only else "oracle_clairvoyant"

    def attach(self, env) -> None:
        """Bind to the environment the runner just created for this episode."""
        self.env = env

    def _scene(self) -> Scene:
        return self.env.scene

    def _cfg(self) -> RenderConfig:
        return self.env.cfg

    def perceive(self, frame: Image.Image, instruction: str = "") -> Percept:
        scene, cfg = self._scene(), self._cfg()
        if self.visible_only:
            boxes = ground_truth_boxes(scene, cfg, min_visible=self.min_visible)
            visible = set(boxes)
        else:
            boxes, visible = {}, {b.id for b in scene.bodies}

        objects: list[DetectedObject] = []
        for i, body in enumerate(scene.bodies):
            if body.id not in visible:
                continue
            if scene.gripper.holding == body.id:
                continue  # in the gripper, not on the table
            box = boxes.get(body.id)
            objects.append(
                DetectedObject(
                    id=f"obj_{i}",
                    color=body.color,
                    shape=body.kind,
                    xy=body.pos[:2].copy(),
                    top_z=float(body.top_z),
                    base_z=float(body.pos[2]),
                    bbox=box.bbox if box else (0, 0, 0, 0),
                    confidence=1.0,
                )
            )
        return Percept(objects=objects, source=self.name,
                       frame_size=(cfg.width, cfg.height))


class GeometricCeilingPerception(OraclePerception):
    """Perfect *detection*, but positions recovered through the real pipeline.

    Takes the ground-truth bounding boxes and runs them through the same
    box-to-table un-projection the VLM and CV detectors use. It therefore
    isolates the error contributed by the geometry itself, with model error set
    to zero.

    Without this arm, every millimetre of un-projection bias would be charged to
    the vision model, and the report would overstate how much a better model
    could buy.
    """

    def __init__(self, env, min_visible: float = MIN_VISIBLE):
        super().__init__(env, visible_only=True, min_visible=min_visible)
        self.name = "geometric_ceiling"

    def perceive(self, frame: Image.Image, instruction: str = "") -> Percept:
        from evla.sim.render import Camera, bbox_to_table_xy

        scene, cfg = self._scene(), self._cfg()
        cam = Camera(cfg, scale=1)
        boxes = ground_truth_boxes(scene, cfg, min_visible=self.min_visible)

        objects: list[DetectedObject] = []
        for i, body in enumerate(scene.bodies):
            box = boxes.get(body.id)
            if box is None or scene.gripper.holding == body.id:
                continue
            xy = bbox_to_table_xy(box.bbox, cam)
            if not np.all(np.isfinite(xy)):
                continue
            top_z = max(0.0, cam.height_at(xy, box.bbox[1]))
            objects.append(
                DetectedObject(
                    id=f"obj_{i}", color=body.color, shape=body.kind, xy=xy,
                    top_z=float(top_z), base_z=0.0, bbox=box.bbox, confidence=1.0,
                )
            )
        return Percept(objects=objects, source=self.name,
                       frame_size=(cfg.width, cfg.height))
