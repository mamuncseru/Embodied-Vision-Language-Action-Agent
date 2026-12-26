# Concepts

This project exists to measure *why* an embodied vision-language-action agent
fails, not just how often. Every design choice in `src/evla/` serves that
measurement.

---

## The perception contract

The system is split at a narrow waist: `Percept` (`src/evla/perception/base.py`).

- **Perception** takes a rendered RGB `PIL.Image` and returns a `Percept`: a
  list of `DetectedObject(id, color, shape, xy, top_z, base_z, bbox, confidence)`.
- **Planning** takes the `Percept`, the natural-language instruction, gripper
  proprioception, and any prior failure reason, and returns a list of `Subgoal`
  objects.
- **Control** (`SkillController`) turns each `Subgoal` into low-level motor
  commands using proprioception alone.

No module on the agent path may import `evla.sim.scene` or `evla.sim.tasks`.
`tests/test_contracts.py` enforces this statically by parsing the AST of every
file under `src/evla/`:

- **Restricted modules:** `control/skills.py`, `perception/vlm.py`,
  `perception/cv_baseline.py`, `perception/hybrid.py`, `planner/llm.py`,
  `planner/scripted.py`, `planner/reactive.py`.
- **Allowed ground-truth readers:** only the simulator itself, `OraclePerception`
  / `GeometricCeilingPerception` / `NoisyPerception`, `scoring.py`,
  `attribution.py`, `runner.py`, `cli.py`, and `report.py`. Any new ground-truth
  reader fails the test suite until explicitly allowlisted with a justification.

Percept object IDs (`obj_0`, `obj_1`, …) are perception's own labels, unrelated
to simulator body IDs and not guaranteed stable across frames. That prevents
an agent from getting object permanence for free across re-perception.

---

## The counterfactual attribution ladder

When an episode fails, `attribute_episode()` (`src/evla/attribution.py`) does
not ask an LLM judge what went wrong. It replays the exact same seed with
components swapped one at a time:

| Run | Perception | Planner | Outcome | Verdict |
| --- | --- | --- | --- | --- |
| A (headline) | real | real | fail | — |
| B | `OraclePerception` | real | **success** | `perception` — perfect eyes fixed it |
| B | `OraclePerception` | real | fail | not perception alone → run C |
| C | `OraclePerception` | `ScriptedPlanner` | **success** | `planning` — perfect eyes + correct plan fixed it |
| C | `OraclePerception` | `ScriptedPlanner` | fail | `control_or_env` — neither eyes nor brain fixed it |

Each run constructs fresh perception and planner instances via zero-argument
factories so no RNG state or per-episode memory leaks between runs A, B, and C.

### Causal vs. correlational measurement

Alongside the counterfactual verdict, every perceive cycle is scored directly
against the ground-truth scene graph via `score_percept()`
(`src/evla/perception/scoring.py`), using Hungarian matching
(`scipy.optimize.linear_sum_assignment`) within `MATCH_RADIUS = 0.08m`:

- **Direct (correlational):** detection F1, colour accuracy, shape accuracy,
  mean position error (mm), and fraction beyond `GRASP_TOL` (30mm).
- **Causal:** did swapping in `OraclePerception` rescue the episode?

Where the two disagree is informative. An episode can succeed despite poor
frame-level F1 (if the task-relevant objects were still found), or fail with
attribution `planning` while perception was also poor. The ladder flags the
latter as `both_plausible=True` (when failing-cycle F1 < 0.75 or mean position
error > 30mm) so the single-cause assumption is never hidden.

---

## 2D bounding boxes and the geometric ceiling

The VLM is asked for **2D pixel bounding boxes**, not metric table coordinates.
Bounding boxes are what VLMs are trained to emit and can be verified against
the frame; metric table coordinates require knowing the camera calibration and
world origin.

`bbox_to_table_xy()` (`src/evla/sim/render.py`) un-projects the bottom-centre
pixel of a 2D box onto the table plane `z = 0` using the calibrated pinhole
`Camera`, then applies a half-width correction away from the camera because the
box bottom edge sits on the object's *near* edge rather than its centre.

Even with perfect ground-truth 2D boxes (`GeometricCeilingPerception`), this
pipeline has an irreducible floor of **12.96mm** mean position error across 30
`val` frames. Reporting `geometric_ceiling` alongside `vlm` separates
2D→3D pipeline error from vision-model error.

---

## Low-level motor actions and grasp recovery

The environment (`TabletopEnv` in `src/evla/sim/tabletop.py`) only accepts
motor-level commands:

| Action | Effect |
| --- | --- |
| `move_xy(dx, dy)` | Translate gripper horizontally, clamped to ±4cm per step; blocked by collisions |
| `move_z(dz)` | Raise or lower gripper, clamped to ±4cm per step |
| `grasp()` | Closes gripper; succeeds **iff** within `GRASP_TOL = 30mm` horizontally and `GRASP_Z_TOL = 25mm` vertically of a movable object |
| `release()` | Drops held object onto the supporting surface beneath it |
| `done()` | Terminates the episode |

Why not symbolic `pick(red_cube)`? A symbolic action silently absorbs a 35mm
localisation error. With motor actions, a 35mm localisation error causes the
gripper to close on empty air and emit `event = "grasp_missed"`.

Because perception here is deterministic, re-perceiving an unchanged scene
after a missed grasp returns the same coordinates and misses again. To handle
this cleanly without hiding it, `SkillController` includes a bounded local
search (`GRASP_RECOVERY_OFFSETS`: 4 retries at 30mm / 52mm rings around the
initial estimate) that is toggleable via `--no-grasp-recovery` so its effect is
measured as an explicit ablation.

---

## Tasks, difficulty tiers, and splits

Five tasks stress different capabilities:

| Task | Description | What it stresses |
| --- | --- | --- |
| `pick_place` | Put the ⟨colour⟩ cube in the ⟨colour⟩ tray | Baseline detection + localisation |
| `stack` | Stack cube A on cube B | Precise localisation + ordering |
| `sort` | All ⟨colour A⟩ cubes in left tray, all ⟨colour B⟩ in right | Multi-step planning + complete recall (4 targets) |
| `occluded_search` | Target starts hidden behind a tall cylinder (`visible_fraction <= 0.05`) | Noticing absence, moving the occluder, re-perceiving |
| `relational` | "Pick up the cube to the left of the tall ⟨colour⟩ cylinder..." | Spatial grounding + language-to-scene binding |

Three perceptual difficulty tiers vary independently of task:

| Tier | Movable objects | Colours | Shadows & sensor noise |
| --- | --- | --- | --- |
| `clean` | 3–4 | well separated | none (`noise_sigma=0.0`, `blur=0.0`) |
| `clutter` | 7–9 | confusable pairs (`red/crimson`, `blue/navy`, `yellow/orange`, `green/olive`) | shadows + mild noise (`3.5`, blur `0.4`) |
| `occluded` | 7–9 | confusable pairs | shadows + noise (`4.5`, blur `0.6`) |

Splits are fixed in `src/evla/sim/tasks.py`:

- `train`: seeds `0–999`
- `val`: seeds `1000–1199`
- `test`: seeds `2000–2019` (the 20 held-out episodes)
- `test100`: seeds `2000–2099` (secondary 100-episode check)

Because N = 20 gives a 95% bootstrap CI of roughly ±22 percentage points around
50%, `src/evla/analysis.py` attaches 10,000-resample percentile bootstrap CIs
to every rate and uses a **paired** bootstrap over shared seeds when comparing
two arms.
