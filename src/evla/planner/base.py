"""Plan representation, and compilation from symbols to coordinates.

The division of labour here is the perception contract made concrete:

  * the **planner** works purely in symbols — "pick obj_3, put it in obj_7". It
    never sees or emits object coordinates.
  * **compilation** looks those symbols up in the `Percept` and attaches the
    coordinates the controller will drive to.

So every spatial number the arm acts on came from perception. A planner cannot
quietly correct a mislocalised object, because it never learns where anything
is; a localisation error flows straight through to the motors, which is the
causal chain the project is built to measure. It also keeps the planning
problem in the representation language models are actually good at — discrete
choices over named entities — rather than asking them to do metric geometry.

The one exception is `place_at`, which does carry coordinates: putting an
occluder down in free space is a spatial choice with no object to name. Those
coordinates describe empty table, not a perceived object, so they leak nothing.
"""

from __future__ import annotations

import json
import re
from typing import Protocol, runtime_checkable

import numpy as np

from evla.control.skills import Subgoal
from evla.perception.base import Percept

# Vertical clearance above a placement surface before the object is released.
PLACE_CLEARANCE = 0.0


class PlanError(Exception):
    """A plan that cannot be compiled. The message goes back into the replan."""


def extract_json_object(text: str) -> tuple[dict | list | None, bool]:
    """Pull a JSON object or array out of a model reply. Returns (value, repaired)."""
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t.strip())
    try:
        return json.loads(t), False
    except json.JSONDecodeError:
        pass

    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = t.find(opener), t.rfind(closer)
        if start != -1 and end > start:
            candidate = re.sub(r",\s*([\]}])", r"\1", t[start:end + 1])
            try:
                return json.loads(candidate), True
            except json.JSONDecodeError:
                continue
    return None, True


def compile_plan(steps: list[dict], percept: Percept,
                 travel_z: float | None = None) -> list[Subgoal]:
    """Turn symbolic plan steps into executable subgoals.

    Raises `PlanError` with a message written for the model, because that
    message is fed back into the replanning prompt. "obj_9 is not in the scene"
    gives the planner something to act on; "KeyError" does not.
    """
    if not isinstance(steps, list):
        raise PlanError("the plan must be a JSON list of steps")

    # Travel height must clear the tallest thing we believe is on the table.
    if travel_z is None:
        tallest = max((o.top_z for o in percept.objects), default=0.0)
        travel_z = float(np.clip(tallest + 0.075, 0.16, 0.29))

    out: list[Subgoal] = []
    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            raise PlanError(f"step {i} is not a JSON object")
        kind = str(step.get("action", "")).strip().lower()

        if kind == "pick":
            obj = _lookup(step.get("object"), percept, i)
            out.append(Subgoal("pick", target_xy=obj.xy.copy(),
                               target_z=float(obj.base_z), object_id=obj.id,
                               travel_z=travel_z))

        elif kind in ("place_in", "place_on"):
            recept = _lookup(step.get("receptacle"), percept, i, role="receptacle")
            if kind == "place_in" and recept.shape != "tray":
                raise PlanError(
                    f"step {i}: place_in needs a tray, but {recept.id} is a "
                    f"{recept.shape}. Use place_on to stack on a non-tray object."
                )
            # Into a tray: drop to its floor. Onto an object: drop onto its top.
            target_z = float(recept.base_z) if kind == "place_in" else float(recept.top_z)
            out.append(Subgoal(kind, target_xy=recept.xy.copy(), target_z=target_z,
                               object_id=str(step.get("object", "")),
                               receptacle_id=recept.id,
                               slot=int(step.get("slot", 0) or 0),
                               travel_z=travel_z))

        elif kind == "place_at":
            try:
                x = float(step["x_cm"]) / 100.0
                y = float(step["y_cm"]) / 100.0
            except (KeyError, TypeError, ValueError):
                raise PlanError(
                    f"step {i}: place_at needs numeric x_cm and y_cm"
                ) from None
            x = float(np.clip(x, -0.26, 0.26))
            y = float(np.clip(y, -0.19, 0.19))
            out.append(Subgoal("place_at", target_xy=np.array([x, y]), target_z=0.0,
                               object_id=str(step.get("object", "")),
                               travel_z=travel_z))
        else:
            raise PlanError(
                f"step {i}: unknown action {kind!r}. "
                "Use pick, place_in, place_on, or place_at."
            )
    return out


def _lookup(obj_id, percept: Percept, i: int, role: str = "object"):
    if not obj_id:
        raise PlanError(f"step {i} is missing its {role} id")
    found = percept.get(str(obj_id))
    if found is None:
        known = ", ".join(o.id for o in percept.objects) or "(nothing detected)"
        raise PlanError(
            f"step {i}: {role} {obj_id!r} is not in the scene. Visible: {known}"
        )
    return found


def check_plan_shape(subgoals: list[Subgoal]) -> None:
    """Reject plans that violate the gripper's basic physics.

    Catching "pick, pick" here rather than letting the arm discover it saves a
    wasted execution *and* produces a much more useful replan message than the
    `grasp_occupied` event the environment would eventually emit.
    """
    holding = False
    for i, s in enumerate(subgoals):
        if s.kind == "pick":
            if holding:
                raise PlanError(
                    f"step {i}: cannot pick while already holding something. "
                    "Place the held object before picking another."
                )
            holding = True
        else:
            if not holding:
                raise PlanError(
                    f"step {i}: cannot place -- the gripper is empty. "
                    "Every place must follow a pick."
                )
            holding = False


@runtime_checkable
class Planner(Protocol):
    name: str

    def plan(self, percept: Percept, instruction: str, proprioception: str = "",
             failure_reason: str | None = None) -> tuple[list[Subgoal], str]:
        ...
