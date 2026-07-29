"""Ground-truth scene graph for the tabletop environment.

This module is the single source of truth about what is actually in the world.
Two consumers are allowed to read it:

  * the renderer, which turns it into pixels, and
  * `OraclePerception` / the scoring code, which use it to measure how wrong
    the vision model was.

Nothing on the planning side may import it. That is the perception contract
(see ROADMAP.md), and `tests/test_contracts.py` enforces it.

Coordinates are metres in a right-handed world frame: +x right across the
table, +y away from the camera, +z up. A body's `pos` is the centre of its
*base*, so a body resting on the table has `pos[2] == 0`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterator, Literal

import numpy as np

Kind = Literal["cube", "cylinder", "tray"]

# Colours are chosen so that some pairs are genuinely hard to tell apart under
# the renderer's shading. The confusable pairs are the point: they let the
# `clutter` and `occluded` tiers create classification errors that a colour
# thresholder and a VLM fail on differently.
PALETTE: dict[str, tuple[int, int, int]] = {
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

CONFUSABLE_PAIRS: tuple[tuple[str, str], ...] = (
    ("red", "crimson"),
    ("blue", "navy"),
    ("yellow", "orange"),
    ("green", "olive"),
)

# Table extents in metres. The gripper is clamped to this box.
TABLE_HALF_X = 0.36
TABLE_HALF_Y = 0.26
TABLE_COLOR = (176, 168, 154)

# A grasp succeeds iff the gripper is within this horizontal distance of the
# object centre. It is the tolerance that converts a localisation error into a
# missed grasp, so it is a headline hyperparameter, not an implementation
# detail.
#
# The value is *measured*, not chosen by feel. Recovering an object's position
# from a 2D box costs about 10mm of error even with perfect detection (the box
# gives the near edge, not the centre; see `bbox_to_table_xy`). At 20mm the
# geometric ceiling was only 94.7% per grasp, which compounds to a 65% ceiling
# on an eight-grasp `sort` episode — the benchmark would have been measuring
# its own calibration pipeline. At 30mm the ceiling is 98.9% per grasp and 92%
# per sort episode, while still being tight enough that a detector with the
# ~40mm errors a weak model produces fails. See `bench/probe.py`.
#
# The failure this guards against is specifically nasty: re-perceiving an
# unchanged scene reproduces the same estimate, so a grasp that misses for
# geometric reasons misses again on every retry. Replanning cannot rescue it.
GRASP_TOL = 0.030
# ...and this far above the object's base, vertically.
GRASP_Z_TOL = 0.025


@dataclass
class Body:
    """A rigid body resting on the table.

    `dims` holds full extents (dx, dy, dz). For a cylinder dx == dy == 2 * radius.
    A tray is an open box: `dims[2]` is its wall height and objects placed
    inside rest on its floor at `pos[2]`.
    """

    id: str
    kind: Kind
    color: str
    pos: np.ndarray
    dims: np.ndarray
    movable: bool = True

    def __post_init__(self) -> None:
        self.pos = np.asarray(self.pos, dtype=float).reshape(3)
        self.dims = np.asarray(self.dims, dtype=float).reshape(3)
        if self.color not in PALETTE:
            raise ValueError(f"unknown colour {self.color!r}")

    @property
    def rgb(self) -> tuple[int, int, int]:
        return PALETTE[self.color]

    @property
    def center(self) -> np.ndarray:
        """Centre of the bounding volume (not the base)."""
        return self.pos + np.array([0.0, 0.0, self.dims[2] / 2.0])

    @property
    def top_z(self) -> float:
        return float(self.pos[2] + self.dims[2])

    @property
    def radius(self) -> float:
        """Circumscribed horizontal radius — used for collision and spacing."""
        return float(np.hypot(self.dims[0], self.dims[1]) / 2.0)

    def footprint_contains(self, xy: np.ndarray, margin: float = 0.0) -> bool:
        """Is `xy` inside this body's horizontal footprint?"""
        d = np.abs(np.asarray(xy, dtype=float)[:2] - self.pos[:2])
        if self.kind == "cylinder":
            return bool(np.hypot(*d) <= self.dims[0] / 2.0 + margin)
        return bool(np.all(d <= self.dims[:2] / 2.0 + margin))

    def describe(self) -> str:
        return f"{self.color} {self.kind}"


@dataclass
class Gripper:
    """A position-controlled gripper. Kinematic — there is no contact physics."""

    pos: np.ndarray = field(default_factory=lambda: np.array([0.0, -0.18, 0.22]))
    closed: bool = False
    holding: str | None = None

    def __post_init__(self) -> None:
        self.pos = np.asarray(self.pos, dtype=float).reshape(3)


@dataclass
class Scene:
    """The complete ground-truth world state."""

    bodies: list[Body] = field(default_factory=list)
    gripper: Gripper = field(default_factory=Gripper)
    seed: int = 0

    def __iter__(self) -> Iterator[Body]:
        return iter(self.bodies)

    def __len__(self) -> int:
        return len(self.bodies)

    def get(self, body_id: str) -> Body:
        for b in self.bodies:
            if b.id == body_id:
                return b
        raise KeyError(f"no body {body_id!r} in scene")

    def find(self, body_id: str) -> Body | None:
        for b in self.bodies:
            if b.id == body_id:
                return b
        return None

    def of_kind(self, kind: Kind) -> list[Body]:
        return [b for b in self.bodies if b.kind == kind]

    @property
    def trays(self) -> list[Body]:
        return self.of_kind("tray")

    @property
    def objects(self) -> list[Body]:
        """Movable, non-tray bodies — the things a task can ask us to move."""
        return [b for b in self.bodies if b.kind != "tray" and b.movable]

    def copy(self) -> "Scene":
        return Scene(
            bodies=[
                replace(b, pos=b.pos.copy(), dims=b.dims.copy()) for b in self.bodies
            ],
            gripper=Gripper(
                pos=self.gripper.pos.copy(),
                closed=self.gripper.closed,
                holding=self.gripper.holding,
            ),
            seed=self.seed,
        )

    # -- spatial predicates ------------------------------------------------
    # These are used by goal checking and by the scripted planner. They are
    # deliberately simple and exact: a fuzzy goal predicate would make the
    # success rate itself a matter of opinion.

    def inside_tray(self, body_id: str, tray_id: str) -> bool:
        """Is the body resting within the tray's walls?"""
        body, tray = self.get(body_id), self.get(tray_id)
        if body.kind == "tray":
            return False
        if not tray.footprint_contains(body.pos[:2], margin=-body.radius * 0.35):
            return False
        # Resting on the tray floor, not stacked on its rim or hovering.
        return abs(body.pos[2] - tray.pos[2]) < 0.015

    def stacked_on(self, top_id: str, bottom_id: str) -> bool:
        """Is `top` resting on top of `bottom`?"""
        top, bottom = self.get(top_id), self.get(bottom_id)
        if abs(top.pos[2] - bottom.top_z) > 0.015:
            return False
        d = float(np.linalg.norm(top.pos[:2] - bottom.pos[:2]))
        return d < max(bottom.dims[0], bottom.dims[1]) / 2.0

    def support_z(self, xy: np.ndarray, ignore: str | None = None) -> float:
        """Height at which an object dropped at `xy` would come to rest.

        Trays support objects on their floor; other bodies support on their top
        face. This is the whole of the drop physics, and deliberately so.
        """
        xy = np.asarray(xy, dtype=float)[:2]
        z = 0.0
        for b in self.bodies:
            if b.id == ignore or not b.footprint_contains(xy):
                continue
            cand = b.pos[2] if b.kind == "tray" else b.top_z
            z = max(z, cand)
        return z

    def occupied(self, xy: np.ndarray, clearance: float, ignore: str | None = None) -> bool:
        xy = np.asarray(xy, dtype=float)[:2]
        for b in self.bodies:
            if b.id == ignore or b.kind == "tray":
                continue
            if float(np.linalg.norm(b.pos[:2] - xy)) < clearance + b.radius:
                return True
        return False

    def graspable_at(self, pos: np.ndarray) -> Body | None:
        """Which body, if any, would a `grasp()` at `pos` pick up?

        Returns the closest body whose centre is within `GRASP_TOL`
        horizontally and whose graspable span contains the gripper height.
        Trays are fixed furniture and never graspable.
        """
        pos = np.asarray(pos, dtype=float)
        best, best_d = None, GRASP_TOL
        for b in self.bodies:
            if b.kind == "tray" or not b.movable:
                continue
            d = float(np.linalg.norm(b.pos[:2] - pos[:2]))
            if d > best_d:
                continue
            lo, hi = b.pos[2], b.top_z + GRASP_Z_TOL
            if lo - GRASP_Z_TOL <= pos[2] <= hi:
                best, best_d = b, d
        return best

    def summary(self) -> str:
        """Human-readable dump, for logs and debugging."""
        rows = [
            f"  {b.id:10s} {b.color:8s} {b.kind:9s} "
            f"pos=({b.pos[0]:+.3f},{b.pos[1]:+.3f},{b.pos[2]:.3f}) "
            f"dims=({b.dims[0]:.3f},{b.dims[1]:.3f},{b.dims[2]:.3f})"
            for b in self.bodies
        ]
        g = self.gripper
        rows.append(
            f"  gripper    pos=({g.pos[0]:+.3f},{g.pos[1]:+.3f},{g.pos[2]:.3f}) "
            f"closed={g.closed} holding={g.holding}"
        )
        return "\n".join(rows)
