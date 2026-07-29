"""Two baselines below the LLM: random selection, and keyword matching.

`RandomPlanner` is the floor. If it scores much above zero the task is too easy
or the goal predicate is too loose, so it is a check on the benchmark as much as
a comparison for the agent.

`ReactivePlanner` is the more informative one, and the more uncomfortable. It
does no reasoning at all: it scans the instruction for colour and shape words,
grabs the first percept object matching the first pair, and puts it in the first
matching tray. That is enough to solve a well-formed `pick_place` instruction.

Including it is the honest move. "We used an LLM and the agent worked" is not a
result if a regular expression scores the same. The LLM has to earn its cost on
the tasks where word order and reference actually matter — `relational` ("the
cube to the *left of* the tall cylinder", where keyword matching has no way to
apply the relation), `sort` (a quantifier over several objects and two
receptacles), and `occluded_search` (where the named object is absent from the
percept and something has to be moved first). If the LLM's advantage does not
show up there, it does not exist.
"""

from __future__ import annotations

import re

import numpy as np

from evla.control.skills import Subgoal
from evla.perception.base import SHAPES, Percept
from evla.planner.base import PlanError, compile_plan

COLORS = ("crimson", "navy", "olive", "orange", "purple", "yellow",
          "green", "blue", "gray", "red")


def _words_in(text: str, vocab) -> list[str]:
    """Vocabulary terms appearing in `text`, in order of appearance.

    Longer terms are matched first so that "crimson" is not swallowed by a
    substring check against a shorter colour, and word boundaries are required
    so "orange" does not match inside another token.
    """
    found = []
    low = text.lower()
    for w in sorted(vocab, key=len, reverse=True):
        for m in re.finditer(rf"\b{re.escape(w)}\b", low):
            found.append((m.start(), w))
    return [w for _, w in sorted(found)]


class RandomPlanner:
    """Picks an object and a receptacle uniformly at random."""

    name = "random"

    def __init__(self, seed: int = 0):
        self._rng = np.random.default_rng(seed)

    def plan(self, percept: Percept, instruction: str, proprioception: str = "",
             failure_reason: str | None = None) -> tuple[list[Subgoal], str]:
        movable = [o for o in percept.objects if o.shape != "tray"]
        trays = percept.trays
        if not movable or not trays:
            return [], "random: nothing to move"
        obj = movable[int(self._rng.integers(len(movable)))]
        tray = trays[int(self._rng.integers(len(trays)))]
        steps = [{"action": "pick", "object": obj.id},
                 {"action": "place_in", "object": obj.id, "receptacle": tray.id}]
        try:
            return compile_plan(steps, percept), f"random: {obj.id} -> {tray.id}"
        except PlanError as exc:
            return [], f"random: {exc}"


class ReactivePlanner:
    """Keyword matching over the instruction. No reasoning, no LLM."""

    name = "reactive"

    def plan(self, percept: Percept, instruction: str, proprioception: str = "",
             failure_reason: str | None = None) -> tuple[list[Subgoal], str]:
        colors = _words_in(instruction, COLORS)
        shapes = _words_in(instruction, SHAPES)

        # First colour + first non-tray shape names the thing to move; the
        # first colour that labels a tray names where it goes. Crude on
        # purpose -- that is the baseline's whole point.
        target_color = colors[0] if colors else None
        target_shape = next((s for s in shapes if s != "tray"), "cube")

        target = next((o for o in percept.objects
                       if o.shape == target_shape
                       and (target_color is None or o.color == target_color)), None)
        if target is None:
            target = next((o for o in percept.objects if o.shape != "tray"), None)
        if target is None:
            return [], "reactive: no movable object detected"

        tray_color = next((c for c in colors[1:]
                           if any(t.color == c for t in percept.trays)), None)
        tray = next((t for t in percept.trays if t.color == tray_color), None)
        if tray is None:
            tray = percept.trays[0] if percept.trays else None

        if tray is not None:
            steps = [{"action": "pick", "object": target.id},
                     {"action": "place_in", "object": target.id,
                      "receptacle": tray.id}]
        else:
            # No tray in view: the instruction is probably a stack.
            other = next((o for o in percept.objects
                          if o.shape != "tray" and o.id != target.id), None)
            if other is None:
                return [], "reactive: nothing to place onto"
            steps = [{"action": "pick", "object": target.id},
                     {"action": "place_on", "object": target.id,
                      "receptacle": other.id}]
        try:
            return compile_plan(steps, percept), f"reactive: {steps}"
        except PlanError as exc:
            return [], f"reactive: {exc}"
