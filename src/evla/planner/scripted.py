"""`ScriptedPlanner` — the planning ceiling.

It stands for a planner that understands the instruction perfectly and orders
its subgoals correctly, while still being subject to the perception contract:
it finds objects by searching the `Percept` for matching attributes, exactly as
the LLM planner does, and it never sees the scene graph. Enforced by
`tests/test_contracts.py`.

That constraint is what makes it useful in the attribution ladder. When an
episode fails under oracle perception *and* this planner, neither the eyes nor
the plan were at fault, so the cause lies in control or the environment. If this
class could read ground truth it would be a second oracle, the bottom rung of
the ladder would always succeed, and "control failure" would never be
attributable.

It is not a baseline an agent competes against on equal terms — it is handed a
structured `goal_spec`, i.e. the instruction pre-parsed. Language understanding
is the one thing it gets for free, and that is the point: it isolates
*everything else* about planning.
"""

from __future__ import annotations

import numpy as np

from evla.control.skills import Subgoal
from evla.perception.base import DetectedObject, Percept
from evla.planner.base import compile_plan

# Horizontal margin for "left of", in metres. Objects closer than this to the
# anchor are treated as ambiguous rather than left.
RELATION_MARGIN = 0.02


def _matches(obj: DetectedObject, desc: dict) -> bool:
    if desc.get("color") is not None and obj.color != desc["color"]:
        return False
    if desc.get("shape") is not None and obj.shape != desc["shape"]:
        return False
    return True


def _resolve_anchor(percept: Percept, desc: dict) -> DetectedObject | None:
    candidates = [o for o in percept.objects if _matches(o, desc)]
    if not candidates:
        return None
    if desc.get("tallest"):
        return max(candidates, key=lambda o: o.top_z)
    return candidates[0]


def _select(percept: Percept, desc: dict, quantifier: str) -> list[DetectedObject]:
    """Find the objects a goal clause refers to, within the percept."""
    found = [o for o in percept.objects if _matches(o, desc)]

    relation = desc.get("relation")
    if relation:
        anchor = _resolve_anchor(percept, relation.get("anchor", {}))
        if anchor is None:
            return []
        if relation.get("kind") == "left_of":
            found = [o for o in found
                     if o.id != anchor.id and o.xy[0] < anchor.xy[0] - RELATION_MARGIN]
        elif relation.get("kind") == "right_of":
            found = [o for o in found
                     if o.id != anchor.id and o.xy[0] > anchor.xy[0] + RELATION_MARGIN]

    found.sort(key=lambda o: (o.xy[0], o.xy[1]))
    return found if quantifier == "all" else found[:1]


def _free_spot(percept: Percept, ignore: str) -> tuple[float, float]:
    """An empty patch of table, judged from the percept alone.

    Deterministic grid scan so the ceiling's behaviour is reproducible; the
    same reasoning as in the solvability probe, but over believed objects
    rather than real ones.
    """
    others = [o for o in percept.objects if o.id != ignore]
    best, best_score = (0.0, -0.15), -1e9
    for x in np.linspace(-0.24, 0.24, 17):
        for y in np.linspace(-0.18, 0.14, 13):
            if not others:
                return float(x), float(y)
            d = min(float(np.linalg.norm(o.xy - np.array([x, y]))) for o in others)
            if d > best_score:
                best, best_score = (float(x), float(y)), d
    return best


class ScriptedPlanner:
    """Correct-by-construction planning over the percept."""

    name = "scripted"

    def __init__(self, goal_spec: list[dict] | None = None):
        self.goal_spec = goal_spec or []

    def for_episode(self, episode) -> "ScriptedPlanner":
        """Bind to an episode's goal spec. Reads task metadata, never the scene."""
        return ScriptedPlanner(episode.meta.get("goal_spec", []))

    def plan(self, percept: Percept, instruction: str, proprioception: str = "",
             failure_reason: str | None = None) -> tuple[list[Subgoal], str]:
        if not self.goal_spec:
            return [], "no goal_spec bound"

        steps: list[dict] = []
        notes: list[str] = []
        placed_per_receptacle: dict[str, int] = {}

        for clause in self.goal_spec:
            recept_desc = clause.get("receptacle")
            recept = None
            if recept_desc:
                matches = [o for o in percept.objects if _matches(o, recept_desc)]
                recept = matches[0] if matches else None
                if recept is None:
                    notes.append(f"receptacle {recept_desc} not visible")
                    continue

            targets = _select(percept, clause["target"], clause.get("quantifier", "one"))
            if not targets:
                # Nothing matches. The likely cause is occlusion, so clear the
                # tallest object and let the next cycle re-perceive. This is
                # the behaviour the occluded_search task is testing for, and
                # the ceiling has to demonstrate it like anyone else.
                occluder = _tallest_non_tray(percept)
                if occluder is not None:
                    x, y = _free_spot(percept, occluder.id)
                    steps.append({"action": "pick", "object": occluder.id})
                    steps.append({"action": "place_at", "object": occluder.id,
                                  "x_cm": x * 100, "y_cm": y * 100})
                    notes.append(f"target {clause['target']} not visible; "
                                 f"clearing {occluder.id}")
                    break
                notes.append(f"target {clause['target']} not visible, nothing to clear")
                continue

            for obj in targets:
                if recept is None:
                    continue
                slot = placed_per_receptacle.get(recept.id, 0)
                placed_per_receptacle[recept.id] = slot + 1
                steps.append({"action": "pick", "object": obj.id})
                steps.append({"action": clause["action"], "object": obj.id,
                              "receptacle": recept.id, "slot": slot})

        subgoals = compile_plan(steps, percept)
        return subgoals, "scripted: " + ("; ".join(notes) if notes else "ok")


def _tallest_non_tray(percept: Percept) -> DetectedObject | None:
    candidates = [o for o in percept.objects if o.shape != "tray"]
    return max(candidates, key=lambda o: o.top_z) if candidates else None
