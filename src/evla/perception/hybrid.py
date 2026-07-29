"""VLM semantics + classical-CV geometry.

The Phase 0 probe produced a clean split. Against the same 30 frames,
Qwen2.5-VL-7B and an OpenCV colour segmenter each won half the problem:

    arm   detection F1   colour   shape   position error
    cv        0.809       0.595   0.763       15.3mm
    vlm       0.884       0.840   0.989       43.0mm

The VLM knows *what* it is looking at. The segmenter knows *where* things are,
to nearly three times the precision. Neither alone is enough to run the
benchmark: at 43mm against a 30mm grasp tolerance, a VLM-only agent misses 77%
of its grasps, every episode fails for the same reason, and the attribution
experiment has no signal left to measure.

So this arm keeps each component's strength. CV proposes precise regions;
the VLM labels them. Concretely, every VLM detection is snapped to the
overlapping CV blob, taking the VLM's colour and shape and the segmenter's
box. A VLM detection with no CV support is kept at its own (imprecise)
position rather than dropped — losing an object entirely is worse for a
planner than knowing roughly where it is, and keeping it makes the arm's
recall no worse than the VLM's.

This is not a workaround for a weak model. It is the decomposition real
perception stacks use — an open-vocabulary model for semantics, a geometric
front end for pose — and building it as its own arm lets the report *measure*
the what/where split rather than assert it.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from evla.perception.base import DetectedObject, Percept
from evla.perception.cv_baseline import CVPerception
from evla.sim.render import Camera, RenderConfig, bbox_to_table_xy

# Minimum box overlap for a CV blob to be accepted as the same object the VLM
# saw. Deliberately loose: the VLM's boxes average 0.54 IoU against ground
# truth, so demanding a tight match would reject the correct blob most of the
# time.
MIN_IOU = 0.15
# ...and a fallback for when boxes overlap poorly but clearly refer to the same
# thing: centre distance as a fraction of the CV blob's diagonal.
MAX_CENTER_FRAC = 0.9

# A snap must *refine* a detection, not relocate it. Without a guard, the first
# version of this class lost colour accuracy (0.840 -> 0.713) even while halving
# position error: VLM detections were snapping onto neighbouring objects' blobs,
# moving a correctly-labelled detection onto the wrong object so that its colour
# then counted as wrong.
#
# Both guards were swept on the **val** split (`bench/eval_hybrid.py`), which is
# what val is for. The colour-group check turned out to be the one that matters
# — it alone restores colour to 0.830 and shape to 0.979, essentially the VLM's
# own figures — while the distance limit mostly trades position error against
# recall. 100mm was the best point on that frontier.
MAX_SNAP_SHIFT = 0.100

# Colours the segmenter routinely confuses. A snap between two colours in the
# same group is plausible; one across groups means we are almost certainly
# looking at a different object, and the snap is refused.
_GROUPS = (
    ("red", "crimson", "orange"),
    ("blue", "navy", "purple"),
    ("green", "olive", "yellow"),
    ("gray",),
)
_GROUP_OF = {c: i for i, g in enumerate(_GROUPS) for c in g}


def _iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


def _center(b) -> np.ndarray:
    return np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0])


class HybridPerception:
    """Snap VLM detections onto CV-proposed regions."""

    name = "hybrid"

    def __init__(self, vlm_perception, cfg: RenderConfig | None = None,
                 cv_perception: CVPerception | None = None,
                 max_snap_shift: float = MAX_SNAP_SHIFT,
                 require_color_group: bool = True):
        self.vlm = vlm_perception
        self.cfg = cfg or RenderConfig()
        self.cv = cv_perception or CVPerception(self.cfg)
        self.cam = Camera(self.cfg, scale=1)
        self.max_snap_shift = max_snap_shift
        self.require_color_group = require_color_group

    def perceive(self, frame: Image.Image, instruction: str = "") -> Percept:
        vlm_percept = self.vlm.perceive(frame, instruction)
        cv_percept = self.cv.perceive(frame, instruction)

        # Each CV blob may back at most one VLM detection, so two VLM boxes
        # over the same object cannot both claim it and become duplicates.
        taken: set[str] = set()
        objects: list[DetectedObject] = []
        n_snapped = 0

        for det in vlm_percept.objects:
            blob = self._best_blob(det, cv_percept, taken)
            if blob is None:
                objects.append(det)  # keep the VLM's own estimate
                continue
            xy = bbox_to_table_xy(blob.bbox, self.cam)
            if not np.all(np.isfinite(xy)):
                xy = det.xy
            if float(np.linalg.norm(xy - det.xy)) > self.max_snap_shift:
                # Too far to be the same object. Refuse rather than relocate.
                objects.append(det)
                continue
            taken.add(blob.id)
            n_snapped += 1
            top_z = max(0.0, float(self.cam.height_at(xy, blob.bbox[1])))
            objects.append(
                DetectedObject(
                    id=det.id,
                    color=det.color,       # semantics from the VLM
                    shape=det.shape,
                    xy=xy,                 # geometry from the segmenter
                    top_z=top_z,
                    base_z=0.0,
                    bbox=blob.bbox,
                    confidence=det.confidence,
                )
            )

        percept = Percept(objects=objects, source=self.name,
                          frame_size=(self.cfg.width, self.cfg.height),
                          raw=vlm_percept.raw,
                          parse_repaired=vlm_percept.parse_repaired,
                          parse_failed=not objects)
        percept.n_snapped = n_snapped  # type: ignore[attr-defined]
        percept.n_vlm = len(vlm_percept.objects)  # type: ignore[attr-defined]
        return percept

    def _best_blob(self, det: DetectedObject, cv_percept: Percept,
                   taken: set[str]) -> DetectedObject | None:
        candidates = [b for b in cv_percept.objects
                      if b.id not in taken and self._compatible(det, b)]

        best, best_score = None, 0.0
        for blob in candidates:
            score = _iou(det.bbox, blob.bbox)
            if score > best_score:
                best, best_score = blob, score
        if best is not None and best_score >= MIN_IOU:
            return best

        # Overlap was poor. Fall back to proximity, which rescues the common
        # case of a correctly-identified object whose VLM box is badly sized.
        best, best_d = None, np.inf
        for blob in candidates:
            diag = float(np.hypot(blob.bbox[2] - blob.bbox[0],
                                  blob.bbox[3] - blob.bbox[1]))
            d = float(np.linalg.norm(_center(det.bbox) - _center(blob.bbox)))
            if d < best_d and d <= MAX_CENTER_FRAC * max(diag, 1.0):
                best, best_d = blob, d
        return best

    def _compatible(self, det: DetectedObject, blob: DetectedObject) -> bool:
        """Could these two detections be the same physical object?"""
        if not self.require_color_group:
            return True
        a, b = _GROUP_OF.get(det.color), _GROUP_OF.get(blob.color)
        return a is None or b is None or a == b
