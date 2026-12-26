# Getting Started

This page takes you from a fresh clone to running the simulator, the CPU
perception baselines, and an attributed episode run. Nothing here needs a GPU
or a model download.

!!! warning "Work in progress"
    Phases 0–5 and the Phase 6–7 benchmark/report harness are built and tested,
    the Phase 0 GPU perception probe is complete, and the `oracle+scripted`
    ceiling passes 20/20 on `test`. Full GPU runs for `vlm+llm` and the Phase 6
    ablations are still pending. See the [roadmap](roadmap.md).

---

## Requirements

- **Python 3.10 or later** (developed on 3.11).
- Core CPU stack: `numpy`, `pillow`, `opencv-python`, `scipy`, `pyyaml`,
  `matplotlib`.
- GPU stack (only for `--backend hf` with real `Qwen2.5-VL` / `Qwen2.5`
  models): `torch >= 2.2`, `transformers >= 4.49`, `accelerate >= 0.30`,
  `huggingface_hub >= 0.20`.

## Install

```bash
git clone https://github.com/mamuncseru/Embodied-Vision-Language-Action-Agent.git
cd Embodied-Vision-Language-Action-Agent

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

There is no package install step. `pytest.ini` adds `src/` automatically for
tests; for CLI commands and Python scripts, set `PYTHONPATH` once:

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

---

## Step 1: Run the test suite

```bash
pytest
```

You should see **85 passed, 1 skipped** (the single skip is an optional path
placeholder `planner/random_planner.py` in `tests/test_contracts.py`, because
`RandomPlanner` lives in `planner/reactive.py`).

Two test files carry the load-bearing guarantees:

- `tests/test_contracts.py` parses the AST import graph of `src/evla/` and
  fails if any perception, planner, or control module imports
  `evla.sim.scene` or `evla.sim.tasks`.
- `tests/test_attribution.py` verifies the counterfactual replay ladder,
  `CallLedger` accounting, grasp recovery, and paired bootstrap statistics.

## Step 2: Render an episode frame

```bash
python3 -m evla.cli render --seed 2000 --out bench/frame.png
```

This generates episode `2000` (`pick_place/clutter`), renders it with the
software rasterizer at `1008×784`, saves `bench/frame.png`, and prints the
instruction, exact goal predicate, and ground-truth scene summary.

## Step 3: Score CPU perception arms (Phase 0 probe)

```bash
python3 bench/probe.py --arms geometric_ceiling,cv --out bench/probe_cpu.json
```

On the 30 `val` episodes (seeds 1000–1029), this compares perfect 2D boxes
through the real 2D→3D geometry (`geometric_ceiling`) against the OpenCV
colour-contour floor (`cv`):

```text
  geometric_ceiling    F1=1.000  colour=1.000  shape=1.000  err=12.96mm  beyond_tol=0.093
  cv                   F1=0.809  colour=0.595  shape=0.763  err=15.31mm  beyond_tol=0.142
```

## Step 4: Run an arm on the test split

An arm is `<perception>+<planner>`. Run the planning ceiling on the 20 held-out
`test` episodes (seeds 2000–2019):

```bash
python3 -m evla.cli run --arm oracle+scripted --split test --out runs/ceiling_check
```

It finishes in ~6 seconds on CPU and solves **20/20 (100% [100, 100])**.

To see the attribution engine in action on CPU, add `--attribute` with a
degraded perception arm or a keyword-matching planner:

```bash
python3 -m evla.cli run --arm oracle+reactive --split test --n 5 --attribute \
  --out runs/demo_reactive
```

---

## What next

- Follow the full pipeline in the [End-to-End Guide](end-to-end.md).
- Read [Concepts](concepts.md) for the perception contract, the 2D→3D geometry,
  and the counterfactual attribution ladder.
- See all committed numbers on the [Results](results.md) page.
