"""Why did this episode fail — the eyes, or the brain?

This is the project's deliverable, and the reason it exists. Almost every VLA
paper reports a success rate; very few can say what the failures were made of,
because the two candidate causes are entangled. A correct plan over a
hallucinated scene and a wrong plan over a correct scene look *identical* in
the trajectory log: in both cases the arm goes to the wrong place.

The method here is counterfactual replay rather than judgement. The episode is
re-run from the same seed with one component swapped at a time, and the cause is
read off which swap rescues it:

    A  real perception + real planner    -> failed. What was to blame?
    B  ORACLE perception + real planner  -> succeeds? Perfect eyes fixed it.
                                            => PERCEPTION
    C  oracle perception + SCRIPTED plan -> succeeds? Eyes were not enough,
                                            but a correct plan was.
                                            => PLANNING
       still fails                       => CONTROL / ENVIRONMENT

The alternative — showing a language model the trajectory and asking what went
wrong — was rejected deliberately. It would produce a fluent, plausible, and
entirely unfalsifiable story. An LLM asked "was this a perception error?" will
find a reason to say yes. Replay produces a number instead of a narrative, and
it is deterministic: the same episode attributes the same way every time.

**What the ladder assumes, stated plainly.** It assumes single causes, and
charges an episode to the *first* swap that rescues it. An episode ruined by
both a misperception and a clumsy plan is recorded as perception, because
perfect eyes happened to be enough. That is a real limitation, not a hidden one
— `both_plausible` flags the cases where the direct perception score was also
poor, so the report can say how often the single-cause reading is doing work.

Alongside the causal measure, each attribution carries the **direct** perception
score at the moment of failure. The two can disagree, and where they do is
itself a finding: an episode with dreadful perception numbers that still
succeeds means the agent was robust to error, which is worth knowing and is
invisible to either measure alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from evla.perception.oracle import OraclePerception
from evla.planner.scripted import ScriptedPlanner
from evla.runner import EpisodeResult, Runner
from evla.sim.tasks import Episode

# Causes, in the order the ladder establishes them.
PERCEPTION = "perception"
PLANNING = "planning"
CONTROL = "control_or_env"
SUCCESS = "success"

CAUSES = (SUCCESS, PERCEPTION, PLANNING, CONTROL)

CAUSE_DESCRIPTIONS = {
    SUCCESS: "the episode succeeded",
    PERCEPTION: "perfect perception rescued the episode; the vision system was at fault",
    PLANNING: "perfect perception was not enough, but a correct plan was; the planner was at fault",
    CONTROL: "neither perfect perception nor a correct plan rescued it; "
             "the failure is in control, or the episode is unwinnable as it stands",
}

# A percept this wrong at the point of failure counts as "perception was also
# bad", used only to flag episodes where the single-cause reading is shaky.
POOR_F1 = 0.75
POOR_POSITION_MM = 30.0


@dataclass
class Attribution:
    """One episode's verdict, with the evidence behind it."""

    seed: int
    task: str
    tier: str
    cause: str
    headline_success: bool
    oracle_perception_success: bool | None = None
    oracle_both_success: bool | None = None
    failure_reason: str | None = None
    # The direct (correlational) perception measure at the failing cycle.
    percept_f1_at_failure: float | None = None
    percept_error_mm_at_failure: float | None = None
    both_plausible: bool = False
    replans: int = 0
    steps: int = 0

    def to_dict(self) -> dict:
        return {
            "seed": self.seed, "task": self.task, "tier": self.tier,
            "cause": self.cause, "headline_success": self.headline_success,
            "oracle_perception_success": self.oracle_perception_success,
            "oracle_both_success": self.oracle_both_success,
            "failure_reason": self.failure_reason,
            "percept_f1_at_failure": self.percept_f1_at_failure,
            "percept_error_mm_at_failure": self.percept_error_mm_at_failure,
            "both_plausible": self.both_plausible,
            "replans": self.replans, "steps": self.steps,
        }


def _failing_cycle_score(result: EpisodeResult) -> tuple[float | None, float | None]:
    """Perception quality at the cycle where things went wrong.

    Uses the cycle that recorded a failure; falls back to the last cycle, which
    is the relevant one when the episode simply ran out of budget.
    """
    if not result.cycle_logs:
        return None, None
    failing = next((c for c in result.cycle_logs if c.failure), result.cycle_logs[-1])
    score = failing.percept_score
    if not score:
        return None, None
    return score.get("f1"), score.get("mean_position_error_mm")


def attribute_episode(episode: Episode, make_perception, make_planner,
                      runner_kwargs: dict | None = None) -> tuple[Attribution, dict]:
    """Run the counterfactual ladder for one episode.

    `make_perception` and `make_planner` are *factories*, called fresh for every
    run. Reusing instances would carry RNG state and per-episode memory across
    the counterfactuals, so run B would not be a clean swap of run A and the
    comparison would be meaningless.

    Returns the attribution and the three raw results, so a report can show the
    trajectories behind a verdict rather than asking to be believed.
    """
    kw = {"max_replans": 3, "log_steps": False, **(runner_kwargs or {})}

    run_a = Runner(make_perception(), make_planner(), **kw).run(episode)
    f1, err = _failing_cycle_score(run_a)

    attribution = Attribution(
        seed=episode.seed, task=episode.task, tier=episode.tier,
        cause=SUCCESS if run_a.success else CONTROL,
        headline_success=run_a.success,
        failure_reason=run_a.failure_reason,
        percept_f1_at_failure=f1, percept_error_mm_at_failure=err,
        replans=run_a.replans, steps=run_a.steps,
    )
    runs = {"a_headline": run_a}

    if run_a.success:
        return attribution, runs

    # B: perfect eyes, same brain.
    run_b = Runner(OraclePerception(None), make_planner(), **kw).run(episode)
    runs["b_oracle_perception"] = run_b
    attribution.oracle_perception_success = run_b.success

    if run_b.success:
        attribution.cause = PERCEPTION
    else:
        # C: perfect eyes and a correct plan.
        run_c = Runner(OraclePerception(None), ScriptedPlanner(), **kw).run(episode)
        runs["c_oracle_both"] = run_c
        attribution.oracle_both_success = run_c.success
        attribution.cause = PLANNING if run_c.success else CONTROL

    # Flag episodes where the single-cause reading is doing real work: the
    # ladder blamed planning, but perception was measurably poor too.
    if attribution.cause in (PLANNING, CONTROL):
        bad_percept = (
            (f1 is not None and f1 < POOR_F1)
            or (err is not None and err > POOR_POSITION_MM)
        )
        attribution.both_plausible = bool(bad_percept)

    return attribution, runs


@dataclass
class AttributionSummary:
    counts: dict = field(default_factory=dict)
    n: int = 0

    def to_dict(self) -> dict:
        return {"n_episodes": self.n, "counts": self.counts}


def summarise(attributions: list[Attribution]) -> dict:
    """Aggregate verdicts into the failure-mode table the report needs."""
    n = len(attributions)
    if n == 0:
        return {}

    counts = {c: sum(1 for a in attributions if a.cause == c) for c in CAUSES}
    n_fail = n - counts[SUCCESS]

    by_tier: dict[str, dict] = {}
    by_task: dict[str, dict] = {}
    for group, key in ((by_tier, "tier"), (by_task, "task")):
        for a in attributions:
            bucket = group.setdefault(getattr(a, key), {c: 0 for c in CAUSES})
            bucket[a.cause] += 1

    scores = [a.percept_error_mm_at_failure for a in attributions
              if a.percept_error_mm_at_failure is not None]

    return {
        "n_episodes": n,
        "success_rate": round(counts[SUCCESS] / n, 4),
        "counts": counts,
        "failure_share": {
            c: (round(counts[c] / n_fail, 4) if n_fail else 0.0)
            for c in (PERCEPTION, PLANNING, CONTROL)
        },
        "n_both_plausible": sum(1 for a in attributions if a.both_plausible),
        "mean_percept_error_mm": (round(sum(scores) / len(scores), 2) if scores else None),
        "by_tier": by_tier,
        "by_task": by_task,
        "failure_reasons": _tally(a.failure_reason for a in attributions
                                  if not a.headline_success),
    }


def _tally(items) -> dict:
    out: dict[str, int] = {}
    for i in items:
        out[str(i)] = out.get(str(i), 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))
