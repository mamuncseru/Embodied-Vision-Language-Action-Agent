"""The tabletop environment: low-level actions and their consequences.

The action space is deliberately *motor-level* — bounded Cartesian deltas and a
gripper toggle — rather than symbolic `pick(red_cube)`. That choice is load
bearing. With symbolic actions, a perception error that misplaces an object by
3cm is silently absorbed: the symbol still resolves to the right object and the
pick succeeds. With motor actions, the gripper closes on empty air, and the
failure is *caused* by the perception error in a way that can be traced. The
entire attribution experiment depends on that causal link existing.

Dynamics are kinematic, not physical. A grasp succeeds iff the gripper is
within `GRASP_TOL` of an object's centre; a release drops the held object onto
whatever supports it. There is no contact simulation, and that is a deliberate
omission (see ROADMAP.md): contact dynamics would add a third failure source
that is neither perception nor planning, and it would swamp the signal this
project is trying to isolate.

What the agent observes is a rendered frame plus proprioception. It never sees
object poses. The `event` returned by `step` — "grasp_missed", "collision" — is
observable to a real robot too (the fingers closed on nothing, the arm stalled),
so reporting it is not ground-truth leakage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from PIL import Image

from evla.sim.render import RenderConfig, render
from evla.sim.scene import TABLE_HALF_X, TABLE_HALF_Y, Scene
from evla.sim.tasks import Episode

ActionKind = Literal["move_xy", "move_z", "grasp", "release", "done", "noop"]

MAX_DXY = 0.04  # metres per step
MAX_DZ = 0.04
Z_MIN, Z_MAX = 0.006, 0.30
# Gripper may not translate below this height while carrying, unless the path
# is clear — see `_blocked`.
FINGER_RADIUS = 0.030

Event = Literal[
    "ok",
    "grasp_missed",     # closed on nothing — the signature of a localisation error
    "grasp_occupied",   # already holding something
    "release_empty",    # opened with nothing held
    "collision",        # move blocked by another body
    "out_of_bounds",    # move clamped at the workspace edge
    "done",
]


@dataclass(frozen=True)
class Action:
    kind: ActionKind
    dx: float = 0.0
    dy: float = 0.0
    dz: float = 0.0

    @staticmethod
    def move_xy(dx: float, dy: float) -> "Action":
        return Action("move_xy", dx=dx, dy=dy)

    @staticmethod
    def move_z(dz: float) -> "Action":
        return Action("move_z", dz=dz)

    @staticmethod
    def grasp() -> "Action":
        return Action("grasp")

    @staticmethod
    def release() -> "Action":
        return Action("release")

    @staticmethod
    def done() -> "Action":
        return Action("done")

    def to_dict(self) -> dict:
        d = {"kind": self.kind}
        if self.kind == "move_xy":
            d |= {"dx": round(self.dx, 4), "dy": round(self.dy, 4)}
        elif self.kind == "move_z":
            d |= {"dz": round(self.dz, 4)}
        return d

    def __str__(self) -> str:
        if self.kind == "move_xy":
            return f"move_xy({self.dx:+.3f},{self.dy:+.3f})"
        if self.kind == "move_z":
            return f"move_z({self.dz:+.3f})"
        return f"{self.kind}()"


@dataclass
class Observation:
    """Everything the agent is allowed to know at a timestep.

    The camera frame is rendered **lazily**. Every motor step produces an
    observation, but only the few steps where the agent actually perceives ever
    look at the pixels — the controller runs on proprioception alone. Rendering
    eagerly meant ~124 frames per episode where 4 were used, which at the
    working resolution is 17 seconds of wasted rasterising per episode.

    The frame is cached once computed, so repeated access is free and an
    observation stays a consistent snapshot of its moment.
    """

    gripper_pos: np.ndarray
    holding: bool
    step: int
    event: Event = "ok"
    instruction: str = ""
    _render: object = None          # callable returning the frame
    _frame: Image.Image | None = None

    @property
    def frame(self) -> Image.Image:
        if self._frame is None:
            if self._render is None:
                raise RuntimeError("observation has no renderer attached")
            self._frame = self._render()
        return self._frame

    def proprioception(self) -> str:
        """The text form handed to the planner alongside the frame."""
        x, y, z = self.gripper_pos
        return (
            f"gripper at x={x:+.3f} y={y:+.3f} z={z:.3f} (metres); "
            f"{'holding an object' if self.holding else 'gripper empty'}"
        )


@dataclass
class StepResult:
    obs: Observation
    event: Event
    done: bool
    success: bool
    info: dict = field(default_factory=dict)


class TabletopEnv:
    """Stateful episode environment. Deterministic given the episode seed."""

    def __init__(self, episode: Episode, render_cfg: RenderConfig | None = None):
        self.episode = episode
        self.cfg = render_cfg or episode.render_cfg
        self.scene: Scene = episode.scene.copy()
        self.steps = 0
        self.terminated = False
        self._hold_dz = 0.0
        self._rng = np.random.default_rng(episode.seed + 7919)
        self._last_event: Event = "ok"

    # -- observation -------------------------------------------------------

    def observe(self) -> Observation:
        # Snapshot the state now, but defer rasterising until someone asks for
        # pixels. The closure captures a *copy* of the scene, so the frame is
        # still this instant's even if it is requested after further stepping.
        snapshot = self.scene.copy()
        seed = self.episode.seed * 100003 + self.steps
        cfg = self.cfg

        def _render():
            return render(snapshot, cfg, np.random.default_rng(seed))

        return Observation(
            gripper_pos=self.scene.gripper.pos.copy(),
            holding=self.scene.gripper.holding is not None,
            step=self.steps,
            event=self._last_event,
            instruction=self.episode.instruction,
            _render=_render,
        )

    def reset(self) -> Observation:
        self.scene = self.episode.scene.copy()
        self.steps = 0
        self.terminated = False
        self._hold_dz = 0.0
        self._last_event = "ok"
        return self.observe()

    # -- goal --------------------------------------------------------------

    def success(self) -> bool:
        return bool(self.episode.goal.satisfied(self.scene))

    # -- dynamics ----------------------------------------------------------

    def _blocked(self, new_xy: np.ndarray) -> bool:
        """Would translating to `new_xy` drive the gripper or its payload
        through another body?

        This is what forces the agent to lift before it traverses. Without it,
        objects would slide through each other and the plan "grasp, then move
        straight to the tray" would always work, removing a real planning
        requirement.
        """
        g = self.scene.gripper
        held = self.scene.find(g.holding) if g.holding else None
        if held is not None:
            probe_r = held.radius
            probe_bottom = g.pos[2] + self._hold_dz
        else:
            probe_r = FINGER_RADIUS
            probe_bottom = g.pos[2]

        for b in self.scene.bodies:
            if held is not None and b.id == held.id:
                continue
            if b.kind == "tray":
                # Tray walls are low; only block if we would clip a wall while
                # travelling below rim height, near the border of the tray.
                if probe_bottom >= b.top_z:
                    continue
                near = b.footprint_contains(new_xy, margin=probe_r)
                inside = b.footprint_contains(new_xy, margin=-probe_r)
                if near and not inside:
                    return True
                continue
            if probe_bottom >= b.top_z - 1e-4:
                continue
            d = float(np.linalg.norm(b.pos[:2] - new_xy[:2]))
            if d < probe_r + b.radius:
                return True
        return False

    def _sync_held(self) -> None:
        g = self.scene.gripper
        if not g.holding:
            return
        held = self.scene.get(g.holding)
        held.pos[0], held.pos[1] = g.pos[0], g.pos[1]
        held.pos[2] = g.pos[2] + self._hold_dz

    def step(self, action: Action) -> StepResult:
        if self.terminated:
            return StepResult(self.observe(), "done", True, self.success())

        self.steps += 1
        g = self.scene.gripper
        event: Event = "ok"

        if action.kind == "move_xy":
            d = np.array([action.dx, action.dy], dtype=float)
            n = float(np.linalg.norm(d))
            if n > MAX_DXY:
                d *= MAX_DXY / n
            target = g.pos[:2] + d
            clamped = np.clip(target, [-TABLE_HALF_X, -TABLE_HALF_Y],
                              [TABLE_HALF_X, TABLE_HALF_Y])
            if not np.allclose(clamped, target):
                event = "out_of_bounds"
            if self._blocked(clamped):
                event = "collision"
            else:
                g.pos[:2] = clamped
                self._sync_held()

        elif action.kind == "move_z":
            dz = float(np.clip(action.dz, -MAX_DZ, MAX_DZ))
            new_z = float(np.clip(g.pos[2] + dz, Z_MIN, Z_MAX))
            held = self.scene.find(g.holding) if g.holding else None
            if held is not None:
                # Do not push the payload through whatever is beneath it.
                floor = self.scene.support_z(held.pos[:2], ignore=held.id)
                new_z = max(new_z, floor - self._hold_dz)
            g.pos[2] = new_z
            self._sync_held()

        elif action.kind == "grasp":
            if g.holding is not None:
                event = "grasp_occupied"
            else:
                body = self.scene.graspable_at(g.pos)
                g.closed = True
                if body is None:
                    # The signature failure of a bad position estimate.
                    event = "grasp_missed"
                else:
                    g.holding = body.id
                    self._hold_dz = float(body.pos[2] - g.pos[2])
                    body.pos[0], body.pos[1] = g.pos[0], g.pos[1]

        elif action.kind == "release":
            if g.holding is None:
                event = "release_empty"
            else:
                held = self.scene.get(g.holding)
                rest_z = self.scene.support_z(held.pos[:2], ignore=held.id)
                held.pos[2] = rest_z
                g.holding = None
                g.closed = False
                self._hold_dz = 0.0

        elif action.kind == "done":
            self.terminated = True
            event = "done"

        elif action.kind != "noop":
            raise ValueError(f"unknown action kind {action.kind!r}")

        self._last_event = event
        if self.steps >= self.episode.max_steps:
            self.terminated = True

        return StepResult(
            obs=self.observe(),
            event=event,
            done=self.terminated,
            success=self.success(),
            info={"steps": self.steps, "holding": g.holding},
        )
