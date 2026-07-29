"""Scoring a `Percept` against ground truth.

This is the *direct* perception measure, and it sits alongside — not instead of
— the counterfactual attribution. The two answer different questions:

  * scoring here: "how wrong were the eyes at this instant?"
  * attribution:  "did being wrong actually cost the episode?"

Reporting only the first would be the common mistake: a detector can be
measurably poor and still support a perfect success rate, because the agent
only needs the few objects the task names, and only to within a grasp
tolerance. Where the two measures disagree is a finding, not an inconsistency.

Matching is one-to-one by position, solved with the Hungarian algorithm rather
than greedy nearest-neighbour. Greedy matching is order-dependent, and on
cluttered tiers it can chain a whole row of objects onto their neighbours,
turning one localisation error into a cascade of phantom misclassifications.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from evla.perception.base import Percept
from evla.sim.render import RenderConfig, ground_truth_boxes
from evla.sim.scene import GRASP_TOL, Scene

# A detection further than this from any true object is a false positive rather
# than a badly-placed hit. Set well above the grasp tolerance so that
# "detected but mislocalised" stays distinguishable from "hallucinated".
MATCH_RADIUS = 0.08


@dataclass
class PerceptionScore:
    """Per-frame perception quality."""

    n_truth: int = 0
    n_detected: int = 0
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    color_correct: int = 0
    shape_correct: int = 0
    position_errors: list[float] = field(default_factory=list)
    # Detections that matched but landed outside grasp tolerance — the subset
    # of "correct" perceptions that will still produce a missed grasp.
    beyond_grasp_tol: int = 0

    @property
    def precision(self) -> float:
        d = self.true_positives + self.false_positives
        return self.true_positives / d if d else 0.0

    @property
    def recall(self) -> float:
        d = self.true_positives + self.false_negatives
        return self.true_positives / d if d else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def color_accuracy(self) -> float:
        return self.color_correct / self.true_positives if self.true_positives else 0.0

    @property
    def shape_accuracy(self) -> float:
        return self.shape_correct / self.true_positives if self.true_positives else 0.0

    @property
    def mean_position_error(self) -> float:
        return float(np.mean(self.position_errors)) if self.position_errors else float("nan")

    def to_dict(self) -> dict:
        return {
            "n_truth": self.n_truth,
            "n_detected": self.n_detected,
            "tp": self.true_positives,
            "fp": self.false_positives,
            "fn": self.false_negatives,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "color_accuracy": round(self.color_accuracy, 4),
            "shape_accuracy": round(self.shape_accuracy, 4),
            "mean_position_error_mm": (
                round(self.mean_position_error * 1000, 2)
                if self.position_errors else None
            ),
            "beyond_grasp_tol": self.beyond_grasp_tol,
        }


def score_percept(percept: Percept, scene: Scene, cfg: RenderConfig | None = None,
                  min_visible: float = 0.10, grasp_tol: float = GRASP_TOL) -> PerceptionScore:
    """Compare a belief against what was really there and really visible.

    Only objects the camera could actually see count as ground truth. Faulting
    a detector for missing a fully occluded object would measure the scene
    generator, not the detector; and a detector that reports one anyway is
    guessing from prior rather than looking, so it lands in `false_positives`.
    """
    cfg = cfg or RenderConfig()
    truth_boxes = ground_truth_boxes(scene, cfg, min_visible=min_visible)
    held = scene.gripper.holding
    truth = [scene.get(bid) for bid in truth_boxes if bid != held]

    det = list(percept.objects)
    score = PerceptionScore(n_truth=len(truth), n_detected=len(det))

    if not truth or not det:
        score.false_negatives = len(truth)
        score.false_positives = len(det)
        return score

    cost = np.full((len(truth), len(det)), 1e3)
    for i, t in enumerate(truth):
        for j, d in enumerate(det):
            dist = float(np.linalg.norm(t.pos[:2] - d.xy))
            if dist <= MATCH_RADIUS:
                cost[i, j] = dist

    rows, cols = linear_sum_assignment(cost)
    matched_t, matched_d = set(), set()
    for i, j in zip(rows, cols):
        if cost[i, j] >= 1e3:
            continue  # assignment filler, not a real match
        matched_t.add(i)
        matched_d.add(j)
        score.true_positives += 1
        score.position_errors.append(cost[i, j])
        if cost[i, j] > grasp_tol:
            score.beyond_grasp_tol += 1
        if truth[i].color == det[j].color:
            score.color_correct += 1
        if truth[i].kind == det[j].shape:
            score.shape_correct += 1

    score.false_negatives = len(truth) - len(matched_t)
    score.false_positives = len(det) - len(matched_d)
    return score


def aggregate(scores: list[PerceptionScore]) -> dict:
    """Pool a list of per-frame scores into corpus-level numbers.

    Counts are pooled before ratios are taken, rather than averaging per-frame
    ratios. Averaging ratios would weight a frame holding three objects the
    same as one holding ten, which quietly flatters performance on the
    cluttered tiers where the errors actually are.
    """
    if not scores:
        return {}
    tp = sum(s.true_positives for s in scores)
    fp = sum(s.false_positives for s in scores)
    fn = sum(s.false_negatives for s in scores)
    col = sum(s.color_correct for s in scores)
    shp = sum(s.shape_correct for s in scores)
    beyond = sum(s.beyond_grasp_tol for s in scores)
    errs = [e for s in scores for e in s.position_errors]

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "n_frames": len(scores),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "color_accuracy": round(col / tp, 4) if tp else 0.0,
        "shape_accuracy": round(shp / tp, 4) if tp else 0.0,
        "mean_position_error_mm": round(float(np.mean(errs)) * 1000, 2) if errs else None,
        "p90_position_error_mm": round(float(np.percentile(errs, 90)) * 1000, 2) if errs else None,
        "frac_beyond_grasp_tol": round(beyond / tp, 4) if tp else 0.0,
    }
