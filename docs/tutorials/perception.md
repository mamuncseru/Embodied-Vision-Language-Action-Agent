# 02 · Perception arms and scoring

Every perception arm implements one method:
`perceive(frame: PIL.Image, instruction: str = "") -> Percept`. Before plugging
a perception arm into a planner, we measure it standalone against ground truth
with `score_percept()` (`src/evla/perception/scoring.py`).

## Compare three CPU perception arms on one frame

```python
from evla.sim.tasks import generate_episode
from evla.sim.tabletop import TabletopEnv
from evla.perception.oracle import OraclePerception, GeometricCeilingPerception
from evla.perception.cv_baseline import CVPerception
from evla.perception.scoring import score_percept

ep = generate_episode(2010)
env = TabletopEnv(ep)
obs = env.reset()
print(f"seed={ep.seed} {ep.task}/{ep.tier}: {ep.instruction}")

for name, perc in [
    ("oracle", OraclePerception(env)),
    ("geometric_ceiling", GeometricCeilingPerception(env)),
    ("cv", CVPerception(ep.render_cfg)),
]:
    p = perc.perceive(obs.frame, ep.instruction)
    sc = score_percept(p, env.scene, ep.render_cfg)
    print(f"  {name:18s} n={len(p):2d} F1={sc.f1:.3f} col={sc.color_accuracy:.3f} "
          f"shp={sc.shape_accuracy:.3f} err={sc.mean_position_error*1000:.1f}mm")
```

Output:

```text
seed=2010 pick_place/clean: Put the gray cube in the green tray.
  oracle             n= 4 F1=1.000 col=1.000 shp=1.000 err=0.0mm
  geometric_ceiling  n= 4 F1=1.000 col=1.000 shp=1.000 err=14.3mm
  cv                 n= 3 F1=0.857 col=0.333 shp=1.000 err=14.6mm
```

Look closely at the middle row (`geometric_ceiling`):

- It receives **exact** ground-truth 2D bounding boxes, colours, and shapes,
  and still has **14.3mm** mean position error on this frame.
- That error comes from un-projecting a 2D bounding box onto the table plane
  `z = 0` (`bbox_to_table_xy`), because a bounding box's bottom edge is the
  object's near edge rather than its 3D centre.
- Reporting `geometric_ceiling` alongside `cv` and `vlm` keeps pipeline error
  separate from vision-model error.

## How scoring works

`score_percept()` matches detected objects to visible ground-truth objects
(`visible_fraction >= 0.10`, excluding any held object) one-to-one using the
Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) within
`MATCH_RADIUS = 0.08m`:

- **True positive:** matched within 8cm. Colour accuracy, shape accuracy, and
  position error (mm) are computed over true positives.
- **Beyond grasp tolerance:** true positives whose position error exceeds
  `GRASP_TOL` (30mm) — detections that look "found" in F1 yet will miss when
  the gripper closes.
- **False positive:** unmatched detections, including any hallucination of an
  object that is completely hidden behind an occluder.

## Run the 30-frame Phase 0 probe on CPU

```bash
python3 bench/probe.py --arms geometric_ceiling,cv --out bench/probe_cpu.json
```

This aggregates `score_percept()` across 30 `val` episodes (seeds 1000–1029),
overall and split by `clean`, `clutter`, and `occluded`. See
[Results](../results.md) for the comparison against `Qwen2.5-VL-7B-Instruct`
at 504×392 and 1008×784.
