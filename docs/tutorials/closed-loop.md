# 03 · Closing the loop

`Runner` (`src/evla/runner.py`) drives the perceive–plan–act loop:

1. **Perceive:** `frame -> Percept` (scored against ground truth for logging).
2. **Plan:** `Percept + instruction + proprioception + failure_reason -> [Subgoal]`.
3. **Execute:** `SkillController` converts each `Subgoal` into motor commands
   (`lift -> translate -> descend -> act -> retreat`).
4. **Judge:** using observable signals only (`grasp_missed`, `stalled`,
   `grasp_empty_after`, `still_holding`), decide whether to continue or replan.

## Why `occluded_search` requires replanning

On `occluded_search` (seed `2003`), the target cube starts behind a tall
cylinder (`visible_fraction <= 0.05`). In cycle 0, the target is absent from
the percept, so `ScriptedPlanner` moves the tall occluder to a free spot near
the back of the table. Only in cycle 1 — after re-perceiving — can it see the
revealed target and place it in the tray.

```python
from evla.sim.tasks import generate_episode
from evla.perception.oracle import OraclePerception
from evla.planner.scripted import ScriptedPlanner
from evla.runner import Runner

ep = generate_episode(2003)  # occluded_search/clutter

r_ok = Runner(OraclePerception(None), ScriptedPlanner(),
              max_replans=3, log_steps=False).run(ep)
print(f"max_replans=3: success={r_ok.success} steps={r_ok.steps} "
      f"cycles={r_ok.cycles} replans={r_ok.replans}")

r_norep = Runner(OraclePerception(None), ScriptedPlanner(),
                 max_replans=0, log_steps=False).run(ep)
print(f"max_replans=0: success={r_norep.success} steps={r_norep.steps} "
      f"cycles={r_norep.cycles} reason={r_norep.failure_reason}")
```

Output:

```text
max_replans=3: success=True steps=75 cycles=2 replans=1
max_replans=0: success=False steps=38 cycles=1 reason=goal_not_reached
```

## Bounded grasp recovery under noisy perception

When a grasp closes on empty space (`grasp_missed`), deterministic perception
will return the exact same coordinates on a replan. `SkillController` therefore
supports a bounded local search (`GRASP_RECOVERY_OFFSETS`: 4 tries on 30mm /
52mm rings around the initial estimate). You can toggle it with
`grasp_recovery=False` (or `--no-grasp-recovery` on the CLI):

```python
from evla.perception.noisy import NoiseProfile, NoisyPerception

ep_pick = generate_episode(2010)  # pick_place/clean
for rec in (False, True):
    prof = NoiseProfile(position_sigma=0.025)
    r = Runner(NoisyPerception(None, prof, seed=7), ScriptedPlanner(),
               max_replans=3, log_steps=False, grasp_recovery=rec).run(ep_pick)
    print(f"sigma=25mm recovery={str(rec):5s}: success={r.success} "
          f"steps={r.steps} replans={r.replans} reason={r.failure_reason}")
```

Output:

```text
sigma=25mm recovery=False: success=True steps=61 replans=3 reason=None
sigma=25mm recovery=True : success=True steps=50 replans=0 reason=None
```

With `recovery=False`, the agent only succeeded because `NoisyPerception` drew
fresh Gaussian samples across 3 replans (spending 61 steps and 3 extra
perceive–plan cycles). With `recovery=True`, local search caught the cube in 0
replans and 50 steps — and under a deterministic VLM, recovery is the only
mechanism that can rescue a single-frame localisation miss without changing
the scene.

## Sweep perception noise from the CLI

To measure the full curve across `0, 10, 18, 25, 35, 50` mm with recovery on
and off:

```bash
python3 -m evla.cli sweep --split test --out runs/sweep_perception.json
```
