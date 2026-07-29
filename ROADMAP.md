# Roadmap — Embodied Vision-Language-Action Agent

Living plan. Updated as phases land.

**Goal.** An agent that sees a rendered camera frame, parses it with a vision
model into a structured scene, plans with an LLM, and executes **low-level
motor actions** in a closed perceive–plan–act loop, replanning when execution
fails. Evaluated on task success over 20 held-out episodes, with every failure
mechanically attributed to **perception** or **planning**.

The interesting question is not "can an LLM plan a pick-and-place." It can.
The question this project exists to answer is:

> **When a vision-language-action agent fails, what actually broke — the eyes or
> the brain? And is that attribution something we can measure rather than
> guess?**

Almost every VLA paper reports a success rate. Very few can tell you *why* the
other episodes failed, because the two candidate causes are entangled: a plan
built on a hallucinated object is a correct plan over a wrong world, and it
looks identical in the logs to a wrong plan over a correct world. Untangling
that is the deliverable.

## Decisions locked in

| Decision | Choice | Why |
| --- | --- | --- |
| Compute | Slurm `gpu` partition — `nedc_[006,007,008,012]` idle, 4× A40 48GB | Same cluster as the sibling projects. One A40 holds a 7B VLM in bf16 with room for the planner LLM alongside |
| Simulator | **Custom 3D tabletop with a software rasterizer** (numpy + PIL), not MuJoCo / MiniGrid / AI2-THOR | Nothing is installed, the node is headless, and — more importantly — attribution *requires* a ground-truth scene graph and controllable perceptual difficulty. See "Why a custom simulator" |
| Rendering | Perspective camera, painter's-algorithm depth sort, Lambertian shading, cast shadows, sensor noise, at **1008×784** | Occlusion has to be **real** — a tall cylinder must actually hide the block behind it — or the perception failures we measure are synthetic and the whole result is circular. The resolution is set by measurement, not taste; see below |
| Vision model | `Qwen2.5-VL-7B-Instruct`, confirmed by Phase 0 measurement: F1 0.969, position error 17mm against a 12.5mm ceiling | If no VLM parsed these scenes above the classical-CV floor, the premise would be falsified on day one. It clears it — but only at adequate resolution |
| Planner LLM | `Qwen2.5-7B-Instruct`, separate from the VLM | Decoupling is what makes attribution possible at all. A monolithic VLA is run as an *ablation*, not the headline |
| Backends | Mock-first (deterministic, offline) behind one interface, real `hf` backend, `anthropic` stubbed | No API key on this host, and tests must run with no GPU and no network |
| Action space | Bounded low-level deltas + gripper toggle, **not** symbolic `pick(red_block)` | Symbolic actions hide the failure mode that matters most: a mislocalized percept produces a grasp that misses. That must be able to happen |
| Grasp tolerance | **30mm, set by measurement** (Phase 0) | At the 20mm first guess, the *geometric ceiling* — perfect detection through the real 2D→3D pipeline — was only 94.7% per grasp, which compounds to a 65% ceiling on an 8-grasp `sort` episode. The benchmark would have been measuring its own calibration pipeline |
| Object localisation | VLM emits **2D boxes**; geometry un-projects them onto the table plane | Boxes are what VLMs are trained to produce and can be checked against the image. Metric table coordinates are something the model cannot know — it was never told where the origin is — so asking for them invites confident nonsense |
| Attribution | **Counterfactual replay**, not an LLM judge | An LLM asked "was this a perception error?" produces a plausible narrative, not a measurement. See "The attribution contract" |
| Determinism | Env fully deterministic given a seed; sampling temperature fixed and logged | A stochastic sim would confound "the agent misjudged" with "the world rolled badly" — exactly the distinction being measured |
| Accounting | Every VLM and LLM call charged to one shared `CallLedger` | A method that self-reports its own cost flatters itself |

## The two contracts

An attribution result is only as honest as the isolation it is measured under.
Both contracts are enforced in code, not by convention, and both have tests.

### 1. The perception contract — the planner may never see the world

The planner consumes a `Percept`: a list of detected objects with estimated
class, colour, and 3D position, plus the model's own confidence. It holds **no
reference to `Scene` or `TabletopEnv`**, cannot import them, and is constructed
without them. Everything it knows about the world arrived through the camera.

This is the easiest thing in the project to get wrong by accident. A planner
that can peek at ground-truth object positions is not a VLA agent; it is a
symbolic planner with a webcam bolted on, and every number derived from it is
meaningless.

The one deliberate exception is `OraclePerception`, which reads the true scene
graph and emits a perfect `Percept`. It exists precisely to measure the ceiling
and to drive counterfactual attribution, and it is excluded from all headline
numbers.

### 2. The attribution contract — causes are established by replay, not opinion

When an episode fails, the runner does not ask a model what went wrong. It
re-runs the episode from the same seed with components swapped, and reads the
cause off the results:

| Run | Perception | Planner | Outcome | Conclusion |
| --- | --- | --- | --- | --- |
| A (headline) | VLM | LLM | fail | — |
| B | **oracle** | LLM | **success** | **Perception error.** Perfect eyes fix it |
| B | **oracle** | LLM | fail | not perception alone → run C |
| C | oracle | **scripted** | **success** | **Planning error.** Perfect eyes + correct plan fix it |
| C | oracle | scripted | fail | **Control / environment error.** Neither eyes nor brain is at fault |

Three runs per failed episode, deterministic, no judgement calls. The taxonomy
is *derived* from the counterfactual ladder rather than imposed on it.

Alongside this, every step logs a **direct** perception score — matching the
`Percept` against the ground-truth scene graph for detection F1, class accuracy,
and mean position error. So the project reports both a *correlational* measure
(how wrong were the eyes at the moment of failure) and a *causal* one (did
fixing the eyes fix the episode). Where those two disagree is itself a finding:
it means the agent was robust to perception error, or that it failed for reasons
upstream of the frame.

## Why a custom simulator

MuJoCo/robosuite, MiniGrid, and AI2-THOR were all considered and rejected:

- **Attribution needs ground truth in the same schema as the percept.** Scoring
  "what the VLM saw" against "what was there" requires the simulator to hand
  over an exact object list with poses. Stock sims expose this unevenly, and
  MiniGrid's symbolic observation makes the vision step decoration — the agent
  can succeed without ever looking at a pixel, which defeats the entire premise.
- **Perceptual difficulty has to be a controllable variable.** The core
  experiment is sweeping how hard the scene is to see while holding the planning
  problem fixed. That means dialling occlusion, colour confusability, clutter,
  and sensor noise independently — a knob no stock benchmark exposes.
- **Headless rendering on a shared cluster is a liability.** MuJoCo and AI2-THOR
  need EGL/Unity GL contexts on nodes where that is not guaranteed. A numpy
  rasterizer has no such dependency and renders identically everywhere, which
  also makes episodes exactly reproducible.
- **Real physics would confound the measurement.** Contact dynamics introduce a
  third failure source that is neither perception nor planning, and it would
  swamp the signal. Grasping here is kinematic and tolerance-based: it succeeds
  iff the gripper is within tolerance of the object. That keeps "the grasp
  missed" traceable to "the position estimate was off," which is the causal
  chain under study.

The honest cost: results transfer to real robots less directly than a MuJoCo
study would. A robosuite adapter behind the same `Environment` interface is
Phase 8, as an external-validity check, once the effect is shown to exist.

## The environment: `tabletop`

A fixed camera views a table from an oblique angle. Objects — cubes, cylinders,
trays — sit on the surface with colour, size, and 3D pose. The agent controls a
gripper through bounded deltas.

**Low-level action space** (what the agent actually emits):

| Action | Effect |
| --- | --- |
| `move_xy(dx, dy)` | Translate gripper, clamped to ±4cm per step |
| `move_z(dz)` | Raise / lower, clamped to ±4cm |
| `grasp()` | Closes. Succeeds **iff** within `grasp_tol` (2cm) of an object centre and low enough |
| `release()` | Opens. Held object drops and settles |
| `done()` | Agent declares the task finished |

A skill library turns a subgoal (`pick(obj_3)`) into a sequence of these. The
planner emits subgoals; the controller emits motor commands; the environment
only ever sees motor commands. This layering is what lets a 2cm localisation
error become a failed grasp instead of being silently absorbed.

**Tasks**, ordered by what they stress:

| Task | Description | Stresses |
| --- | --- | --- |
| `pick_place` | Put the ⟨colour⟩ ⟨shape⟩ in the ⟨colour⟩ tray | Baseline. Detection + localisation |
| `stack` | Stack A on B | Precise localisation; ordering |
| `sort` | All red objects left tray, all blue right | Multi-step planning; complete detection (a *missed* object fails the task) |
| `occluded_search` | Target starts hidden behind a tall occluder | **Perception-limited by construction.** The agent must notice absence, move the occluder, re-perceive |
| `relational` | "Pick the block left of the tall cylinder" | Spatial grounding; language-to-scene binding |

**Perceptual difficulty tiers**, varied independently of task:

| Tier | Objects | Colours | Occlusion | Noise |
| --- | --- | --- | --- | --- |
| `clean` | 3–4 | well separated | none | none |
| `clutter` | 7–9 | includes confusable pairs (crimson/scarlet) | incidental | mild |
| `occluded` | 7–9 | confusable | deliberate, target-relevant | mild + shadow |

`clean` is the control: if perception errors dominate even there, the vision
model is simply unfit and no attribution result is interpretable.

## Phases

- [x] **Phase 0 — Scaffold, simulator & probe.** *Done.* Repo, this roadmap, the
      tabletop scene graph, the rasterizer, task generator, exact goal
      predicates. Then measure on the A40: can `Qwen2.5-VL` parse these frames
      into structured scenes above the cv2 floor? Pick the vision model from the
      measurement.
- [ ] **Phase 1 — Core runtime.** `Percept` / `Action` schemas, `LLMBackend` and
      `VLMBackend` (`mock` / `hf` / `anthropic`), `CallLedger`, the episode
      runner, JSONL trajectory logging with every frame, percept, plan, and
      action recorded for replay.
- [ ] **Phase 2 — Perception.** `OraclePerception` (ceiling), `CVPerception`
      (cv2 colour-contour floor), `VLMPerception` (structured scene parse with
      schema validation and repair). Plus `scoring.py`: Hungarian matching of
      percept to ground truth, detection F1, class accuracy, position error.
      Measured standalone **before** any planning, because a planner built on an
      unmeasured perceptron is uninterpretable.
- [ ] **Phase 3 — Planning & control.** The skill library and controller, the
      LLM planner emitting validated subgoal sequences, plus baselines: random,
      a greedy reactive policy, and `ScriptedPlanner` (symbolic, correct by
      construction, consumes `Percept` like everyone else) as the planning
      ceiling.
- [ ] **Phase 4 — The closed loop.** Failure detection (grasp missed, subgoal
      precondition violated, no-progress stall), re-perception, and replanning
      with the failure reason fed back into the prompt. Replan budget is a
      compute knob; **no-replan is a headline ablation** — if replanning does not
      pay for itself, that gets reported.

      One finding from Phase 0 shapes this phase and deserves stating up front:
      **perception here is deterministic, so replanning alone cannot fix a
      localisation error.** Re-perceiving an unchanged scene reproduces the same
      estimate, the grasp misses in exactly the same place, and the loop burns
      its budget converging on nothing. The camera does see the arm move between
      attempts, which perturbs things slightly, but that is a weak effect to
      rely on. Real manipulators handle this with a local search or force
      feedback, so the control layer gets a bounded **grasp-recovery** behaviour
      — and it is run as an ablation, reporting how much closed-loop recovery
      buys over open-loop execution, rather than quietly engineering the success
      rate upward.
- [ ] **Phase 5 — Attribution.** The counterfactual replay engine, the derived
      taxonomy, and per-step direct perception scoring. Agreement between the
      causal and correlational measures is itself reported.
- [ ] **Phase 6 — Benchmark.** 20 held-out episodes (the deliverable), all
      tasks, all tiers, with ablations: oracle-perception ceiling, cv-baseline
      floor, no-replan, monolithic VLM-as-VLA. Bootstrap CIs throughout.
- [ ] **Phase 7 — Report.** Markdown + self-contained HTML + JSON, with findings
      *derived from* the numbers and a failure-mode gallery of actual frames.
- [ ] **Phase 8 — External validity** *(stretch).* A robosuite adapter behind the
      same `Environment` interface, to check the effect survives real physics.

## What gets measured

Success rate is the headline, but alone it cannot distinguish a good agent from
a lucky one, or blind-but-robust from sighted-but-brittle. The full set:

| Metric | Why it is here |
| --- | --- |
| **Task success rate** | The headline. Goal predicate satisfied within the step limit |
| **Steps to success** | On successes only, always reported with the success rate attached — a method that only solves easy episodes gets a flattering step count |
| **Failure attribution split** | Perception / planning / control, by counterfactual replay. **The deliverable** |
| **Detection F1, class accuracy, position error** | The direct perception measure. Planning quality is bounded by these |
| **Replans per episode, and replan success rate** | Whether the closed loop earns its cost, or just burns tokens on the way to the same failure |
| **VLM + LLM calls and tokens per episode** | What the result costs. Without it no comparison is honest |
| **Oracle-perception gap** | Headline vs. perfect eyes. The total headroom available to a better vision model |
| **Causal / correlational agreement** | Do episodes with bad perception scores actually fail *of* perception? Disagreement means the agent is robust — or broken elsewhere |

## Evaluation protocol

Episodes are procedurally generated from seeds and split three ways with no
overlap. Ranges are fixed in code so the split cannot drift.

- **train** (seeds 0–999) — develops prompts, fits the percept schema, calibrates the mock.
- **val** (seeds 1000–1199) — chooses replan budget, grasp tolerance, prompt variant.
- **test** (seeds 2000–2019) — the 20 held-out episodes. Read **once**, by the report.

**On N=20.** Twenty episodes is what was asked for and what the headline will
report, but it is a small sample and the report will not pretend otherwise: a
50% success rate over 20 episodes carries a 95% bootstrap CI of roughly ±22
points, so only large differences between arms will be distinguishable. Every
number is reported with a CI, `--n-episodes` is a flag, and a 100-episode run
(seeds 2000–2099) is included as a secondary table where the compute allows. The
20-episode result is the deliverable; the wider run is there so the reader can
see which conclusions actually survive.

## What the probe actually found

Phase 0's go/no-go measurement, on 30 val episodes with Qwen2.5-VL-7B on an
A40. It changed two design decisions, and the second one nearly went the wrong
way.

| Arm | F1 | Colour | Shape | Position error | Beyond grasp tol |
| --- | --- | --- | --- | --- | --- |
| `geometric_ceiling` | 1.000 | 1.000 | 1.000 | 12.5mm | 7% |
| `cv` floor | 0.852 | 0.639 | 0.806 | 14.9mm | 12% |
| `vlm` @ 504×392 | 0.884 | 0.840 | 0.989 | **43.0mm** | **77%** |
| **`vlm` @ 1008×784** | **0.969** | **0.877** | **1.000** | **17.0mm** | **12%** |

**Resolution, not the model, was the binding constraint.** At 504×392 objects
are only ~40px across, Qwen2.5-VL's boxes average 0.54 IoU against ground
truth, and the resulting 43mm of position error would have missed 77% of
grasps — every episode failing for the same reason, with no signal left for the
attribution experiment to measure. Doubling the render resolution took the same
model on the same scenes to 17mm, near the 12.5mm geometric ceiling, for 8%
more inference time (8.6 → 9.3 s/frame).

Before finding that, the boring explanations were ruled out: box-scale
diagnostics showed implied scale ≈1.0 (so not a normalised-coordinate bug),
zero parse failures, clean JSON. And eight box→table geometry rules were swept
offline — the existing half-width correction is already optimal, and debiasing
the boxes despite a clear +5 to +10px systematic skew makes it *worse* (39.5%
vs 50.6% within tolerance). That avenue is closed by measurement, not assumed.

**The near-miss is worth recording.** The 504×392 numbers supported a tidy
story — "VLMs know *what*, classical CV knows *where*" — and a `HybridPerception`
arm was built on it that beat the VLM on every axis at once (F1 0.889, position
23.9mm). The story was an artefact of under-resolution. The hybrid survives as
an ablation, and it is genuinely the right architecture when resolution is
constrained, but it is not the headline and the what/where split is not a law.
The general lesson: *before concluding a model cannot do something, check it was
given enough pixels to do it with.*

One methodological note on the hybrid: its two guards were swept on **val**,
which is what val is for. Its first version halved position error while
*losing* colour accuracy (0.840 → 0.713), because a snap could relocate a
correctly-labelled detection onto a neighbouring object. A snap must refine, not
relocate — the colour-group guard is what fixes it, and the distance threshold
merely trades position error against recall.

## The fourth arm: the geometric ceiling

Alongside oracle perception there is a third reference point that turned out to
matter more than expected: **perfect detection run through the real geometry**.

Recovering a table position from a 2D box means un-projecting a ray onto the
table plane. But a box's bottom edge is the object's *near* edge, not its
centre, so the naive reading is biased away from the camera — 21.7mm on this
camera, measured. `bbox_to_table_xy` corrects it using observables only (box
width plus depth gives metric half-width), bringing mean error to 9.9mm.

What is left is irreducible without a better detector *representation*, and it
is not the vision model's fault. Charging it to the model would overstate what
a better model could buy, so it gets its own arm and its own number.

## Known limitations

*(Written from results, not hopes. Populated as phases land.)*

- **The 2D→3D pipeline has a floor of ~10mm mean position error** even with
  perfect detection, because a bounding box does not determine an object's
  centre. Reported as the `geometric_ceiling` arm throughout, so model error
  and pipeline error stay separable.
- **Kinematic grasping, no contact physics.** Deliberate — see above — but it
  means results transfer to real manipulation less directly than a MuJoCo study
  would.
- **Objects are axis-aligned and never topple.** Orientation estimation, a real
  perception problem, is entirely absent from this benchmark.

## Layout

```
src/evla/
  sim/          scene.py (ground truth), render.py (rasterizer),
                tabletop.py (env + low-level actions), tasks.py (generator + goals)
  perception/   base.py (Percept schema), oracle.py, cv_baseline.py, vlm.py, scoring.py
  planner/      base.py, llm.py, scripted.py, reactive.py, random_planner.py
  control/      skills.py — subgoal → low-level action sequence
  backends/     base.py, mock.py, hf.py, anthropic_backend.py
  ledger.py     CallLedger — single source of truth for compute spent
  runner.py     Perceive-plan-act loop, failure detection, replanning, JSONL logging
  attribution.py Counterfactual replay engine and the derived taxonomy
  analysis.py   Bootstrap CIs, per-tier and per-task breakdown
  report.py     Markdown + HTML + JSON
  cli.py        probe | render | play | run | attribute | report
```
