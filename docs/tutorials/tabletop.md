# 01 · Meet the tabletop

The tabletop environment is a deterministic 3D scene graph paired with a
numpy/PIL software rasterizer. Every episode is a pure function of its integer
seed: the task, perceptual difficulty tier, object poses, instruction, and
exact goal predicate are fixed by `generate_episode(seed)`.

## Generate and inspect an episode

```python
from evla.sim.tasks import generate_episode
from evla.sim.tabletop import TabletopEnv, Action

ep = generate_episode(2000)
print(f"seed={ep.seed} task={ep.task} tier={ep.tier} max_steps={ep.max_steps}")
print(f"instruction: {ep.instruction}")
print(f"goal: {ep.goal.to_dict()}")
print(f"bodies: {len(ep.scene.bodies)} ({len(ep.scene.objects)} movable, {len(ep.scene.trays)} trays)")
```

Output:

```text
seed=2000 task=pick_place tier=clutter max_steps=124
instruction: Put the red cube in the gray tray.
goal: {'type': 'in_tray', 'body': 'cube_1', 'tray': 'tray_1'}
bodies: 10 (9 movable, 1 trays)
```

The generator also **verifies** what each tier promises (`_verify` in
`src/evla/sim/tasks.py`):

- The goal is never already satisfied at reset, and no movable object spawns
  inside a tray.
- For `occluded_search`, the target is re-sampled until the renderer confirms
  `visible_fraction <= 0.05`, and removing the occluder raises it above `0.5`.
- For `relational`, the generator enforces that exactly one cube sits to the
  left of the tall anchor cylinder.

## Step the low-level motor environment

The environment only accepts motor actions (`move_xy`, `move_z`, `grasp`,
`release`, `done`), never symbolic `pick(red_cube)`:

```python
env = TabletopEnv(ep)
obs = env.reset()
print("initial:", obs.proprioception())
res = env.step(Action.grasp())
print("grasp in mid-air -> event:", res.event, "holding:", res.obs.holding)
```

Output:

```text
initial: gripper at x=+0.000 y=-0.200 z=0.240 (metres); gripper empty
grasp in mid-air -> event: grasp_missed holding: False
```

Notice two things:

1. `obs.frame` is rendered **lazily** on first access. While `SkillController`
   steps the arm using proprioception alone, zero frames are rasterised.
2. `res.event == "grasp_missed"` is an observable proprioceptive signal (the
   fingers closed on nothing), not ground-truth leakage. That is what lets the
   runner detect a missed grasp without peeking at `env.scene`.

## Render a frame from the CLI

To inspect any seed visually:

```bash
python3 -m evla.cli render --seed 2000 --out bench/frame.png
```

You can override `--task` (`pick_place`, `stack`, `sort`, `occluded_search`,
`relational`) and `--tier` (`clean`, `clutter`, `occluded`) to inspect specific
combinations.
