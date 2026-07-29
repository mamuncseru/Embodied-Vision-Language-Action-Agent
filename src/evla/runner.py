"""The perceive-plan-act loop, with failure detection and replanning.

The shape of one episode:

    reset
    loop:
        perceive          frame -> Percept
        plan              Percept + instruction -> [Subgoal]
        for each subgoal:
            execute       Subgoal -> motor actions, closed loop on proprioception
            check         did it do what it claimed?
            on failure -> break out and replan, carrying the reason forward
    until goal satisfied, replan budget spent, or step budget spent

Two things are worth stating because they are easy to get subtly wrong.

**Failure detection uses only observable signals.** A missed grasp is known
because the gripper reports closing on nothing, not because the runner peeked
at the scene and noticed the object was elsewhere. A real robot has exactly
these signals — gripper state, joint stalls, its own commanded position — so
using them is not cheating. The runner *does* hold the environment and *does*
check the goal predicate, but only to decide when the episode ends and whether
it was won; that verdict never reaches the agent.

**Replanning carries the failure reason forward.** A replan that re-runs the
same prompt gets the same plan and fails identically, burning tokens to no
effect. The reason for the failure goes into the next planning prompt, so the
loop has some chance of doing something different. Whether that actually helps
is a Phase 6 ablation, not an assumption.
"""

from __future__ import annotations

import json
import pathlib
import time
from dataclasses import dataclass, field

from evla.control.skills import SkillController, Subgoal
from evla.ledger import CallLedger
from evla.perception.base import Percept
from evla.perception.scoring import PerceptionScore, score_percept
from evla.sim.tabletop import Action, TabletopEnv
from evla.sim.tasks import Episode

# Reasons a subgoal can be judged to have failed, all observable to the agent.
FAILURE_REASONS = {
    "grasp_missed": "the gripper closed on empty space -- the object was not where I expected",
    "grasp_empty_after": "the gripper reports holding nothing after a pick",
    "still_holding": "the object is still in the gripper after a place",
    "stalled": "the arm could not reach the target -- repeated collisions or step limit",
    "no_such_object": "the plan referred to an object that is not in the scene",
    "no_plan": "no valid plan could be parsed",
    "empty_plan": "the planner returned no steps",
}


@dataclass
class StepLog:
    """One motor step. Enough to replay the episode exactly."""

    t: int
    action: dict
    event: str
    gripper: list[float]
    holding: bool


@dataclass
class SubgoalLog:
    subgoal: dict
    status: str
    last_event: str
    steps: int
    failure: str | None = None
    recoveries: int = 0


@dataclass
class CycleLog:
    """One perceive-plan-act cycle: a percept, a plan, and how it went."""

    cycle: int
    percept: dict
    percept_score: dict | None
    plan: list[dict]
    plan_raw: str
    subgoals: list[SubgoalLog] = field(default_factory=list)
    failure: str | None = None


@dataclass
class EpisodeResult:
    seed: int
    task: str
    tier: str
    instruction: str
    success: bool
    steps: int
    max_steps: int
    cycles: int
    replans: int
    failure_reason: str | None
    perception: str
    planner: str
    seconds: float
    ledger: dict
    cycle_logs: list[CycleLog] = field(default_factory=list)
    step_logs: list[StepLog] = field(default_factory=list)

    def to_dict(self, include_steps: bool = True) -> dict:
        d = {
            "seed": self.seed, "task": self.task, "tier": self.tier,
            "instruction": self.instruction, "success": self.success,
            "steps": self.steps, "max_steps": self.max_steps,
            "cycles": self.cycles, "replans": self.replans,
            "failure_reason": self.failure_reason,
            "perception": self.perception, "planner": self.planner,
            "seconds": round(self.seconds, 2), "ledger": self.ledger,
            "cycle_logs": [
                {
                    "cycle": c.cycle, "percept": c.percept,
                    "percept_score": c.percept_score, "plan": c.plan,
                    "plan_raw": c.plan_raw[:2000],
                    "failure": c.failure,
                    "subgoals": [vars(s) for s in c.subgoals],
                }
                for c in self.cycle_logs
            ],
        }
        if include_steps:
            d["steps_log"] = [vars(s) for s in self.step_logs]
        return d


class Runner:
    """Drives one episode end to end."""

    def __init__(self, perception, planner, ledger: CallLedger | None = None,
                 max_replans: int = 3, score_perception: bool = True,
                 log_steps: bool = True, grasp_recovery: bool = True):
        self.perception = perception
        self.planner = planner
        self.ledger = ledger if ledger is not None else CallLedger()
        self.max_replans = max_replans
        self.score_perception = score_perception
        self.log_steps = log_steps
        self.grasp_recovery = grasp_recovery

    # -- failure detection, from observable signals only -------------------

    def _judge(self, subgoal: Subgoal, status: str, last_event: str,
               holding_before: bool, holding_after: bool) -> str | None:
        """Did the subgoal accomplish what it claimed? None means yes."""
        if status == "stalled":
            return "stalled"
        if last_event == "grasp_missed":
            return "grasp_missed"
        if subgoal.kind == "pick" and not holding_after:
            return "grasp_empty_after"
        if subgoal.kind.startswith("place") and holding_before and holding_after:
            return "still_holding"
        return None

    # -- the loop ----------------------------------------------------------

    def run(self, episode: Episode) -> EpisodeResult:
        t_start = time.time()
        before = self.ledger.n_calls
        env = TabletopEnv(episode)

        # Some components need binding to this episode before they can work:
        # the oracle and noisy perceptions read the env they are measuring
        # against, and the scripted planner needs the episode's goal_spec. The
        # runner owns the environment, so it has to hand those out here rather
        # than at construction time. Components that need neither are untouched.
        perception = self.perception
        if hasattr(perception, "attach"):
            perception.attach(env)
        planner = self.planner
        if hasattr(planner, "for_episode"):
            planner = planner.for_episode(episode)

        obs = env.reset()

        cycle_logs: list[CycleLog] = []
        step_logs: list[StepLog] = []
        failure_reason: str | None = None
        cycle = 0

        while cycle <= self.max_replans and not env.terminated:
            percept = perception.perceive(obs.frame, episode.instruction)

            score: PerceptionScore | None = None
            if self.score_perception:
                score = score_percept(percept, env.scene, env.cfg)

            plan, raw = planner.plan(
                percept=percept,
                instruction=episode.instruction,
                proprioception=obs.proprioception(),
                failure_reason=failure_reason,
            )
            log = CycleLog(cycle=cycle, percept=percept.to_dict(),
                           percept_score=score.to_dict() if score else None,
                           plan=[s.to_dict() for s in plan], plan_raw=raw)
            cycle_logs.append(log)

            if not plan:
                log.failure = failure_reason = "empty_plan"
                cycle += 1
                continue

            failure_reason = None
            for subgoal in plan:
                holding_before = env.scene.gripper.holding is not None
                status, last_event, used, obs, n_rec = self._execute(
                    env, subgoal, obs, step_logs)
                holding_after = env.scene.gripper.holding is not None

                reason = self._judge(subgoal, status, last_event,
                                     holding_before, holding_after)
                log.subgoals.append(SubgoalLog(subgoal.to_dict(), status,
                                               last_event, used, reason, n_rec))
                if reason:
                    log.failure = failure_reason = reason
                    break
                if env.terminated or env.success():
                    break

            if env.success() or env.terminated:
                break
            cycle += 1

        # A plan can finish with the goal met but the episode not formally
        # ended; the goal predicate is the authority either way.
        success = env.success()
        if not success and failure_reason is None:
            failure_reason = "goal_not_reached"

        purpose_counts = self.ledger.by_purpose()
        return EpisodeResult(
            seed=episode.seed, task=episode.task, tier=episode.tier,
            instruction=episode.instruction, success=success, steps=env.steps,
            max_steps=episode.max_steps, cycles=len(cycle_logs),
            replans=max(0, len(cycle_logs) - 1), failure_reason=failure_reason,
            perception=getattr(perception, "name", "?"),
            planner=getattr(planner, "name", "?"),
            seconds=time.time() - t_start,
            ledger={"calls_this_episode": self.ledger.n_calls - before,
                    "by_purpose": purpose_counts},
            cycle_logs=cycle_logs,
            step_logs=step_logs if self.log_steps else [],
        )

    def _execute(self, env: TabletopEnv, subgoal: Subgoal, obs,
                 step_logs: list[StepLog]):
        """Run one subgoal's controller against the environment."""
        ctrl = SkillController(subgoal, recovery=self.grasp_recovery)
        used, last_event = 0, "ok"
        while True:
            action = ctrl.next_action(obs)
            if action is None:
                return ctrl.status, last_event, used, obs, ctrl.n_recoveries
            res = env.step(action)
            obs, last_event, used = res.obs, res.event, used + 1
            if self.log_steps:
                step_logs.append(StepLog(
                    t=env.steps, action=action.to_dict(), event=res.event,
                    gripper=[round(float(v), 4) for v in res.obs.gripper_pos],
                    holding=res.obs.holding,
                ))
            if res.done:
                status = "complete" if ctrl.status == "running" else ctrl.status
                return status, last_event, used, obs, ctrl.n_recoveries


def write_jsonl(results: list[EpisodeResult], path: str | pathlib.Path,
                include_steps: bool = True) -> pathlib.Path:
    """Write trajectories as JSONL, one episode per line."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as fh:
        for r in results:
            fh.write(json.dumps(r.to_dict(include_steps=include_steps)) + "\n")
    return p
