# 04 · Attributing a failure

`attribute_episode()` (`src/evla/attribution.py`) implements the
counterfactual replay ladder:

- **Run A (headline):** real perception + real planner. If it succeeds, verdict
  is `success`.
- **Run B:** `OraclePerception` + real planner. If it succeeds, verdict is
  `perception`.
- **Run C:** `OraclePerception` + `ScriptedPlanner`. If it succeeds, verdict is
  `planning`; otherwise `control_or_env`.

Because it takes **factories** (`make_perception`, `make_planner`), every run
starts with clean state and identical seeds.

## Case 1: Degraded perception + perfect planner

Here perception has 45mm position noise and a 20% miss rate, paired with
`ScriptedPlanner`:

```python
from evla.attribution import attribute_episode, summarise
from evla.perception.noisy import NoiseProfile, NoisyPerception
from evla.planner.scripted import ScriptedPlanner
from evla.sim.tasks import generate_episode, split_seeds

atts = []
for s in split_seeds("test", 5):
    ep = generate_episode(s)
    a, _ = attribute_episode(
        ep,
        make_perception=lambda s=s: NoisyPerception(
            None, NoiseProfile(position_sigma=0.045, miss_rate=0.2), seed=s
        ),
        make_planner=lambda: ScriptedPlanner(),
        runner_kwargs={"max_replans": 2, "grasp_recovery": False},
    )
    atts.append(a)
    print(f"seed={s} {ep.task:15s} cause={a.cause:14s} "
          f"f1={a.percept_f1_at_failure} err={a.percept_error_mm_at_failure}mm")

print("summary:", summarise(atts)["counts"])
```

Output:

```text
seed=2000 pick_place      cause=success        f1=0.5882 err=35.77mm
seed=2001 stack           cause=perception     f1=0.8889 err=51.47mm
seed=2002 sort            cause=perception     f1=0.8235 err=46.07mm
seed=2003 occluded_search cause=perception     f1=0.7143 err=37.87mm
seed=2004 relational      cause=success        f1=1.0 err=52.27mm
summary: {'success': 2, 'perception': 3, 'planning': 0, 'control_or_env': 0}
```

Notice the causal vs. correlational split on seeds `2000` and `2004`: both
succeeded despite poor frame-level perception (`f1=0.5882` on `2000`, mean
error `52.27mm` on `2004`), because the task-relevant objects happened to fall
within grasp tolerance. Every failure was rescued by `OraclePerception` and
attributed to `perception`.

## Case 2: Perfect perception + keyword-matching planner

Now give `ReactivePlanner` (which only matches colour/shape keywords, with no
spatial or multi-step reasoning) `OraclePerception`:

```python
from evla.perception.oracle import OraclePerception
from evla.planner.reactive import ReactivePlanner

atts = []
for s in split_seeds("test", 5):
    ep = generate_episode(s)
    a, _ = attribute_episode(
        ep,
        make_perception=lambda: OraclePerception(None),
        make_planner=lambda: ReactivePlanner(),
        runner_kwargs={"max_replans": 2},
    )
    atts.append(a)
    print(f"seed={s} {ep.task:15s} cause={a.cause:14s} reason={a.failure_reason}")

print("summary:", summarise(atts)["counts"])
```

Output:

```text
seed=2000 pick_place      cause=success        reason=None
seed=2001 stack           cause=success        reason=None
seed=2002 sort            cause=planning       reason=goal_not_reached
seed=2003 occluded_search cause=planning       reason=stalled
seed=2004 relational      cause=planning       reason=goal_not_reached
summary: {'success': 2, 'perception': 0, 'planning': 3, 'control_or_env': 0}
```

`ReactivePlanner` solves `pick_place` and `stack` by keyword matching alone,
and fails on `sort`, `occluded_search`, and `relational` — all three cleanly
attributed to `planning`.

## Run attribution from the CLI

Any `evla.cli run` command accepts `--attribute`:

```bash
python3 -m evla.cli run --arm oracle+reactive --split test --attribute \
  --out runs/oracle_reactive_test
```

The resulting `summary.json` includes `attribution.counts`,
`attribution.failure_share`, `attribution.n_both_plausible`, and per-episode
verdicts for `evla.cli report`.
