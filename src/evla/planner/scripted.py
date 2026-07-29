"""Ground-truth subgoal sequences — the environment solvability probe.

`oracle_subgoals` reads the true scene graph, so it is **not an agent** and
never appears in a headline number. It answers one question that has to be
settled before any agent result is interpretable:

> Is this episode winnable at all?

If a perfect planner with perfect eyes cannot close an episode, then an agent
failing it tells us nothing about the agent. `tests/test_sim.py` runs this over
the entire test split, and a failure there is a bug in the environment, not a
finding about perception.

The `ScriptedPlanner` that consumes a `Percept` — the planning *ceiling* used
in the ablations — is a different object and arrives in Phase 3.
"""

from __future__ import annotations

import numpy as np

from evla.control.skills import Subgoal
from evla.sim.scene import Scene
from evla.sim.tasks import AllOf, Episode, InTray, StackedOn

CLEARANCE = 0.075


def _free_spot(scene: Scene, ignore: str, clearance: float = CLEARANCE) -> np.ndarray:
    """A parking spot for an object we need out of the way.

    Deterministic grid scan rather than random sampling, so the oracle's
    behaviour is reproducible across runs and the probe cannot flake.
    """
    best, best_score = None, -1.0
    for x in np.linspace(-0.26, 0.26, 17):
        for y in np.linspace(-0.20, 0.16, 13):
            xy = np.array([x, y])
            if any(t.footprint_contains(xy, margin=0.07) for t in scene.trays):
                continue
            d = min(
                (float(np.linalg.norm(b.pos[:2] - xy)) - b.radius)
                for b in scene.bodies
                if b.id != ignore
            )
            if d > best_score:
                best, best_score = xy, d
    if best is None or best_score < clearance:
        raise RuntimeError("no free spot on the table")
    return best


def _pick(scene: Scene, body_id: str) -> Subgoal:
    b = scene.get(body_id)
    return Subgoal("pick", target_xy=b.pos[:2].copy(), target_z=float(b.pos[2]),
                   object_id=body_id)


def _place_in(scene: Scene, tray_id: str, body_id: str, slot: int) -> Subgoal:
    t = scene.get(tray_id)
    return Subgoal("place_in", target_xy=t.pos[:2].copy(), target_z=float(t.pos[2]),
                   object_id=body_id, receptacle_id=tray_id, slot=slot)


def _place_on(scene: Scene, bottom_id: str, body_id: str) -> Subgoal:
    b = scene.get(bottom_id)
    return Subgoal("place_on", target_xy=b.pos[:2].copy(), target_z=float(b.top_z),
                   object_id=body_id, receptacle_id=bottom_id)


def oracle_subgoals(ep: Episode) -> list[Subgoal]:
    """The correct plan, computed from ground truth."""
    scene = ep.scene
    subs: list[Subgoal] = []

    # Anything hiding a goal object has to move first.
    occluder = ep.meta.get("occluder")
    if occluder:
        spot = _free_spot(scene, ignore=occluder)
        subs.append(_pick(scene, occluder))
        subs.append(Subgoal("place_at", target_xy=spot, target_z=0.0,
                            object_id=occluder))

    goals = ep.goal.goals if isinstance(ep.goal, AllOf) else (ep.goal,)
    slots: dict[str, int] = {}
    for g in goals:
        if isinstance(g, InTray):
            slot = slots.get(g.tray_id, 0)
            slots[g.tray_id] = slot + 1
            subs.append(_pick(scene, g.body_id))
            subs.append(_place_in(scene, g.tray_id, g.body_id, slot))
        elif isinstance(g, StackedOn):
            subs.append(_pick(scene, g.top_id))
            subs.append(_place_on(scene, g.bottom_id, g.top_id))
        else:
            raise TypeError(f"oracle cannot plan for goal {g!r}")
    return subs
