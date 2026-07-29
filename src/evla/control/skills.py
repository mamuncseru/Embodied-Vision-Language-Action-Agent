"""The controller: turns a subgoal into a stream of low-level motor actions.

This is the bottom layer of the three-layer stack:

    planner  ->  subgoals      ("pick obj_3", "place it in tray_1")
    control  ->  motor actions ("move_xy(+0.03,-0.01)", "grasp")
    env      ->  world

The controller is closed-loop on **proprioception only** — gripper position and
whether something is held. It never sees the scene. Every spatial target it
needs arrives inside the `Subgoal`, filled in by whoever planned it: from the
`Percept` for the real agent, from ground truth for the oracle solvability
probe. That is what keeps the perception contract intact while letting both
share one controller.

The consequence worth stating plainly: if perception says the cube is at
x=0.10 and it is really at x=0.14, the controller will drive precisely to 0.10,
close the gripper on nothing, and report `grasp_missed`. It has no way to know
better, which is exactly the failure this project exists to measure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from evla.sim.tabletop import MAX_DXY, MAX_DZ, Action, Observation

SubgoalKind = Literal["pick", "place_in", "place_on", "place_at"]

# Travel height for traversing the table. Must clear the tallest body the
# generator can produce (0.20m occluder) plus the payload hanging below.
TRAVEL_Z = 0.25
XY_TOL = 0.004
Z_TOL = 0.006
# How far above a target's base the gripper descends before closing.
GRASP_OFFSET_Z = 0.015
# Slots within a tray, so two objects bound for the same tray do not stack.
TRAY_SLOTS = (np.array([-0.035, 0.0]), np.array([0.035, 0.0]))

# Offsets tried, in order, after a grasp closes on nothing. The first ring sits
# just outside the 30mm grasp tolerance and the second further out, so the
# search covers the annulus where a mislocalised object actually is: an error
# small enough to be inside the tolerance would not have missed in the first
# place.
#
# This exists because of a Phase 0 finding. Perception here is deterministic, so
# re-perceiving an unchanged scene returns the same estimate and the grasp
# misses in exactly the same spot -- replanning alone can never fix a
# localisation error, it just burns the budget converging on nothing. Real
# manipulators solve this with a local search or force feedback.
#
# It is bounded and it is an ablation (`SkillController(recovery=False)`), so
# the report can say what closed-loop recovery buys rather than folding it
# silently into the headline success rate.
_R1, _R2 = 0.030, 0.052
GRASP_RECOVERY_OFFSETS = (
    np.array([_R1, 0.0]), np.array([-_R1, 0.0]),
    np.array([0.0, _R1]), np.array([0.0, -_R1]),
    np.array([_R2 * 0.707, _R2 * 0.707]), np.array([-_R2 * 0.707, -_R2 * 0.707]),
    np.array([_R2 * 0.707, -_R2 * 0.707]), np.array([-_R2 * 0.707, _R2 * 0.707]),
)
DEFAULT_RECOVERY_ATTEMPTS = 4


@dataclass
class Subgoal:
    """One planner-level intention, with the coordinates to execute it.

    `target_xy` / `target_z` are *estimates*. Their accuracy is the whole
    experiment.
    """

    kind: SubgoalKind
    target_xy: np.ndarray
    target_z: float = 0.0
    object_id: str = ""       # for logging and attribution only
    receptacle_id: str = ""
    slot: int = 0
    travel_z: float = TRAVEL_Z

    def __post_init__(self) -> None:
        self.target_xy = np.asarray(self.target_xy, dtype=float).reshape(2)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "target_xy": [round(float(v), 4) for v in self.target_xy],
            "target_z": round(float(self.target_z), 4),
            "object_id": self.object_id,
            "receptacle_id": self.receptacle_id,
            "slot": self.slot,
        }

    def __str__(self) -> str:
        who = self.object_id or self.receptacle_id or "?"
        return f"{self.kind}({who} @ {self.target_xy[0]:+.3f},{self.target_xy[1]:+.3f})"


Status = Literal["running", "complete", "stalled"]


@dataclass
class SkillController:
    """A phase machine driving one `Subgoal` to completion.

    Phases: lift to travel height, translate over the target, descend, act
    (grasp or release), retreat. Traversing high and only then descending is
    what keeps the payload from being dragged through other objects — the
    environment blocks such moves, so a controller that translated at low
    height would simply stall.
    """

    subgoal: Subgoal
    phase: str = "lift"
    steps: int = 0
    max_steps: int = 90
    status: Status = "running"
    recovery: bool = True
    recovery_attempts: int = DEFAULT_RECOVERY_ATTEMPTS
    _travel_z: float = 0.0
    _collisions: int = 0
    _recoveries: int = 0
    log: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._travel_z = float(self.subgoal.travel_z)

    @property
    def n_recoveries(self) -> int:
        """How many local-search retries this skill used. Reported, not hidden."""
        return self._recoveries

    # -- geometry ----------------------------------------------------------

    def _work_xy(self) -> np.ndarray:
        """Where to hover, accounting for the tray slot if placing in a tray."""
        xy = self.subgoal.target_xy.copy()
        if self.subgoal.kind == "place_in":
            xy = xy + TRAY_SLOTS[self.subgoal.slot % len(TRAY_SLOTS)]
        if self._recoveries > 0:
            xy = xy + GRASP_RECOVERY_OFFSETS[
                (self._recoveries - 1) % len(GRASP_RECOVERY_OFFSETS)]
        return xy

    def _work_z(self) -> float:
        """Height to descend to before acting."""
        if self.subgoal.kind == "pick":
            return float(self.subgoal.target_z) + GRASP_OFFSET_Z
        # Releasing: hover above the surface and let the object drop, so we do
        # not need to know the payload's height.
        return float(self.subgoal.target_z) + 0.075

    # -- policy ------------------------------------------------------------

    def next_action(self, obs: Observation) -> Action | None:
        """Next motor command, or None when the skill is finished or stuck."""
        if self.status != "running":
            return None
        self.steps += 1
        if self.steps > self.max_steps:
            self.status = "stalled"
            self.log.append(f"stalled in phase={self.phase} after {self.steps} steps")
            return None

        # A blocked translation means we are too low. Climb and retry rather
        # than grinding against the obstacle.
        if obs.event == "collision" and self.phase == "translate":
            self._collisions += 1
            if self._collisions > 6:
                self.status = "stalled"
                self.log.append("stalled: repeated collisions while translating")
                return None
            self._travel_z = min(0.29, self._travel_z + 0.03)
            self.phase = "lift"

        g = np.asarray(obs.gripper_pos, dtype=float)

        if self.phase == "lift":
            if g[2] < self._travel_z - Z_TOL:
                return Action.move_z(min(MAX_DZ, self._travel_z - g[2]))
            self.phase = "translate"

        if self.phase == "translate":
            d = self._work_xy() - g[:2]
            if float(np.linalg.norm(d)) > XY_TOL:
                n = float(np.linalg.norm(d))
                step = d * min(1.0, MAX_DXY / n)
                return Action.move_xy(float(step[0]), float(step[1]))
            self.phase = "descend"

        if self.phase == "descend":
            want = self._work_z()
            if g[2] > want + Z_TOL:
                return Action.move_z(max(-MAX_DZ, want - g[2]))
            self.phase = "act"

        if self.phase == "act":
            self.phase = "retreat"
            return Action.grasp() if self.subgoal.kind == "pick" else Action.release()

        # The grasp closed on nothing. Lift clear and try the next point on the
        # search pattern, rather than reporting failure to a replanner that
        # would only re-derive the same target.
        if (self.phase == "retreat" and self.subgoal.kind == "pick"
                and obs.event == "grasp_missed" and self.recovery
                and self._recoveries < self.recovery_attempts):
            self._recoveries += 1
            self.log.append(f"grasp missed; local search attempt {self._recoveries}")
            self.phase = "lift"
            return Action.move_z(min(MAX_DZ, max(0.01, self._travel_z - g[2])))

        if self.phase == "retreat":
            if g[2] < self._travel_z - Z_TOL:
                return Action.move_z(min(MAX_DZ, self._travel_z - g[2]))
            self.status = "complete"
            return None

        self.status = "complete"
        return None


def run_subgoal(env, subgoal: Subgoal, max_steps: int = 90, recovery: bool = True):
    """Execute one subgoal to completion. Returns (status, last_event, n_steps).

    Used by the oracle solvability probe and by the runner. The runner also
    inspects `last_event`, because "the skill completed" and "the grasp
    actually worked" are different claims.
    """
    ctrl = SkillController(subgoal, max_steps=max_steps, recovery=recovery)
    obs = env.observe()
    used, last_event = 0, "ok"
    while True:
        act = ctrl.next_action(obs)
        if act is None:
            return ctrl.status, last_event, used
        res = env.step(act)
        obs, last_event, used = res.obs, res.event, used + 1
        if res.done:
            return ("complete" if ctrl.status == "running" else ctrl.status), last_event, used
