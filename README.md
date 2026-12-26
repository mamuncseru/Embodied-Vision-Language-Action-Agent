# Embodied Vision-Language-Action Agent

[![Docs](https://img.shields.io/badge/docs-mamuncseru.github.io-0d9488)](https://mamuncseru.github.io/Embodied-Vision-Language-Action-Agent/)
![Status](https://img.shields.io/badge/status-work%20in%20progress-f59e0b)
![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)

A perceive–plan–act agent on a rendered 3D tabletop that parses camera frames
into structured scenes with a vision-language model, plans with an LLM, and
executes **low-level motor actions** in a closed loop — built so that every
failed episode is mechanically attributed to **perception**, **planning**, or
**control** by counterfactual replay rather than by opinion.

📖 **Documentation:** <https://mamuncseru.github.io/Embodied-Vision-Language-Action-Agent/>

## The question

> When a vision-language-action agent fails, what actually broke — the eyes or
> the brain? And is that attribution something we can measure rather than
> guess?

Almost every VLA benchmark reports a success rate. Very few can say what the
failures were made of, because the two candidate causes are entangled: a
correct plan over a hallucinated scene and a wrong plan over a correct scene
produce the same trajectory log. This repo decouples perception from planning
behind a strict `Percept` contract and attributes failures by re-running each
failed seed with components swapped.

## Headline result so far

The Phase 0 perception probe (30 `val` episodes on an A40 GPU with
`Qwen2.5-VL-7B-Instruct`) settled the first design question before the full
benchmark ran:

| Arm | F1 | Colour | Shape | Position error | Beyond 30mm tol |
| --- | --- | --- | --- | --- | --- |
| `geometric_ceiling` | 1.000 | 1.000 | 1.000 | 12.96mm | 9.3% |
| `cv` floor | 0.809 | 0.595 | 0.763 | 15.31mm | 14.2% |
| `vlm` @ 504×392 | 0.884 | 0.840 | 0.989 | **42.96mm** | **77.0%** |
| **`vlm` @ 1008×784** | **0.969** | **0.877** | **1.000** | **17.02mm** | **12.2%** |

**Resolution, not the model, was the binding constraint.** At 504×392 objects
are ~40px wide and the VLM's boxes miss 77% of grasps. Doubling the render
resolution takes the same model on the same scenes to 17.02mm mean position
error — near the 12.96mm geometric ceiling of 2D→3D un-projection — for 8% more
inference time (258.2s → 280.1s over 30 frames).

On the 20 held-out `test` episodes (seeds 2000–2019), the planning ceiling
`oracle+scripted` solves **20/20 (100% [100, 100])** across all five tasks and
all three tiers (mean 56.5 steps, 0.2 replans). Full GPU benchmark runs for
`vlm+llm` and ablations are pending; see
[Results](https://mamuncseru.github.io/Embodied-Vision-Language-Action-Agent/results/)
for every table.

## Quick start

```bash
git clone https://github.com/mamuncseru/Embodied-Vision-Language-Action-Agent.git
cd Embodied-Vision-Language-Action-Agent
pip install -r requirements.txt

pytest                                                            # 85 passed, 1 skipped (CPU)
PYTHONPATH=src python3 -m evla.cli run --arm oracle+scripted --split test
PYTHONPATH=src python3 bench/probe.py --arms geometric_ceiling,cv # CPU perception floor/ceiling
```

## How the comparison is kept honest

| Contract | Enforced by |
| --- | --- |
| **Perception contract:** no perception/planner/control module may import `evla.sim.scene` or `evla.sim.tasks` | `tests/test_contracts.py` reads the AST import graph |
| **Attribution contract:** failed episodes are replayed from the same seed with `OraclePerception` (run B) and `ScriptedPlanner` (run C) | `src/evla/attribution.py` |
| **Low-level motor actions:** bounded Cartesian deltas + kinematic `grasp()` with 30mm tolerance, never symbolic `pick(red_cube)` | `src/evla/sim/tabletop.py`, `src/evla/control/skills.py` |
| **Shared compute accounting:** every VLM and LLM call is billed by purpose (`perceive`, `plan`, `replan`) | `CallLedger` (`src/evla/ledger.py`) |

## Status

| Phase | State |
| --- | --- |
| 0: Simulator, rasterizer, task generator, Phase 0 VLM probe | ✅ Done |
| 1–5: Runtime, perception arms, planners, closed loop, attribution engine | ✅ Built and tested (85 passed, 1 skipped) |
| 6–7: 20-episode test benchmark, paired bootstrap analysis, report builder | 🚧 Harness built and verified on `oracle+scripted` (20/20); GPU `vlm+llm` runs pending |
| 8: External validity (robosuite adapter) | ⏳ Not started |

The full plan, decisions and limitations are in [ROADMAP.md](ROADMAP.md).

## Layout

```
src/evla/
  sim/          scene.py (ground truth), render.py (software rasterizer),
                tabletop.py (env + motor actions), tasks.py (generator + goals)
  perception/   base.py (Percept), oracle.py, cv_baseline.py, vlm.py,
                hybrid.py, noisy.py, scoring.py
  planner/      base.py, llm.py, scripted.py, reactive.py, oracle_probe.py
  control/      skills.py — subgoal -> motor action phase machine + grasp recovery
  backends/     base.py, mock.py, hf.py
  ledger.py     CallLedger — single source of truth for compute spent
  runner.py     Perceive-plan-act loop, failure detection, replanning, JSONL logging
  attribution.py Counterfactual replay engine and derived taxonomy
  analysis.py   Percentile & paired bootstrap CIs
  report.py     Markdown + self-contained HTML + JSON report builder
  cli.py        render | run | sweep | compare | report
bench/          probe.py, eval_hybrid.py, analyse_boxes.py (+ Slurm wrappers)
runs/           committed ceiling summary and benchmark outputs
tests/          85 passing tests including AST import-graph contracts
docs/           this project's documentation site
```

## Documentation site

```bash
pip install -r requirements-docs.txt
mkdocs serve
```

It deploys to GitHub Pages automatically on every push to `main`.
