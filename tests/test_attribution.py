"""The attribution engine must be validated against faults we injected.

A failure-attribution method is uniquely easy to fool yourself with: it always
produces a confident-looking answer, and on real failures there is no
independent truth to check it against. So these tests do the one thing that
settles it — break perception on purpose, and require the engine to say
"perception"; break the planner on purpose, and require it to say "planning".

If the engine cannot recover a cause we planted ourselves, its verdicts on real
failures are worthless.
"""

from __future__ import annotations

import numpy as np
import pytest

from evla.attribution import (
    CONTROL, PERCEPTION, PLANNING, SUCCESS, attribute_episode, summarise,
)
from evla.control.skills import Subgoal
from evla.perception.noisy import NoiseProfile, NoisyPerception
from evla.perception.oracle import OraclePerception
from evla.planner.base import compile_plan
from evla.planner.scripted import ScriptedPlanner
from evla.sim.tasks import generate_episode, split_seeds

RUNNER_KW = {"max_replans": 2, "log_steps": False}

# The injected-fault tests disable grasp recovery. They exist to check the
# attribution *ladder*, so the planted fault has to be reliably fatal — and it
# is not, with recovery on: the local search rescued a 90mm localisation error
# on seed 2005 outright. That is a real and welcome property of the recovery
# behaviour (measured as an ablation in Phase 6), but here it would just make
# the test flaky and stop it testing attribution at all.
FAULT_KW = {**RUNNER_KW, "grasp_recovery": False}


# -- injected faults ------------------------------------------------------


class BlindPlanner:
    """A planner that always picks the wrong object. A deliberate brain fault."""

    name = "wrong_object"

    def plan(self, percept, instruction, proprioception="", failure_reason=None):
        movable = [o for o in percept.objects if o.shape != "tray"]
        trays = percept.trays
        if len(movable) < 2 or not trays:
            return [], "no alternative object"
        # Deliberately choose an object the instruction did not name.
        wrong = movable[-1]
        steps = [{"action": "pick", "object": wrong.id},
                 {"action": "place_in", "object": wrong.id,
                  "receptacle": trays[0].id}]
        return compile_plan(steps, percept), f"deliberately wrong: {wrong.id}"


def _oracle():
    return OraclePerception(None)


def _scripted():
    return ScriptedPlanner()


# -- the engine must recover the cause we planted -------------------------


@pytest.mark.parametrize("seed", [2000, 2005, 2010, 2015])
def test_injected_perception_fault_is_attributed_to_perception(seed):
    """Wreck localisation only. The verdict must be PERCEPTION."""
    ep = generate_episode(seed)

    def broken_eyes():
        # Far beyond the 30mm grasp tolerance: every grasp misses, and no
        # amount of replanning can help because the estimate is stable.
        return NoisyPerception(None, NoiseProfile(position_sigma=0.09), seed=seed)

    attribution, runs = attribute_episode(ep, broken_eyes, _scripted, FAULT_KW)
    assert not attribution.headline_success, "the injected fault should break it"
    assert attribution.cause == PERCEPTION, (
        f"seed {seed}: planted a perception fault, engine said {attribution.cause}"
    )
    assert attribution.oracle_perception_success is True


@pytest.mark.parametrize("seed", [2000, 2005, 2010])
def test_injected_planning_fault_is_attributed_to_planning(seed):
    """Leave perception perfect and wreck the plan. The verdict must be PLANNING."""
    ep = generate_episode(seed)
    attribution, runs = attribute_episode(ep, _oracle, BlindPlanner, FAULT_KW)
    if attribution.headline_success:
        pytest.skip("the wrong object happened to satisfy this goal")
    assert attribution.cause == PLANNING, (
        f"seed {seed}: planted a planning fault, engine said {attribution.cause}"
    )
    assert attribution.oracle_perception_success is False
    assert attribution.oracle_both_success is True


def test_a_healthy_agent_is_attributed_as_success():
    ok = 0
    for seed in split_seeds("test"):
        ep = generate_episode(seed)
        attribution, _ = attribute_episode(ep, _oracle, _scripted, RUNNER_KW)
        assert attribution.cause in (SUCCESS, PLANNING, CONTROL)
        ok += attribution.cause == SUCCESS
    assert ok >= 19, f"ceiling should solve essentially everything, got {ok}/20"


def test_ladder_is_deterministic():
    """Same episode, same components, same verdict. Without this the whole
    method is unusable — a cause that changes between runs is not a cause."""
    ep = generate_episode(2003)

    def eyes():
        return NoisyPerception(None, NoiseProfile(position_sigma=0.09), seed=7)

    first, _ = attribute_episode(ep, eyes, _scripted, FAULT_KW)
    second, _ = attribute_episode(ep, eyes, _scripted, FAULT_KW)
    assert first.to_dict() == second.to_dict()


def test_factories_are_called_fresh_each_run():
    """Reusing a component across the ladder would carry RNG and memory state
    into the counterfactuals, so run B would not be a clean swap of run A."""
    made = []

    def counting_planner():
        made.append(1)
        return ScriptedPlanner()

    ep = generate_episode(2000)

    def eyes():
        return NoisyPerception(None, NoiseProfile(position_sigma=0.09), seed=1)

    attribute_episode(ep, eyes, counting_planner, FAULT_KW)
    assert len(made) >= 2, "planner factory should be called for runs A and B"


# -- the summary must not lie about what it counted ----------------------


def test_summary_shares_are_over_failures_not_episodes():
    from evla.attribution import Attribution

    atts = [
        Attribution(0, "pick_place", "clean", SUCCESS, True),
        Attribution(1, "pick_place", "clean", SUCCESS, True),
        Attribution(2, "sort", "clutter", PERCEPTION, False),
        Attribution(3, "sort", "clutter", PLANNING, False),
    ]
    s = summarise(atts)
    assert s["success_rate"] == 0.5
    # Shares are of the two failures, not of all four episodes.
    assert s["failure_share"][PERCEPTION] == 0.5
    assert s["failure_share"][PLANNING] == 0.5
    assert s["failure_share"][CONTROL] == 0.0
