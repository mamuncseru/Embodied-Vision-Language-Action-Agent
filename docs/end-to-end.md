# End-to-End Guide

The benchmark runs as a sequence of CLI and script stages. Each stage writes
JSON and JSONL outputs to `bench/` or `runs/`, and `evla.cli report` builds the
final Markdown, self-contained HTML, and JSON reports directly from those
directories.

```mermaid
flowchart LR
  A["bench/probe.py<br/>Phase 0 perception"] --> B["bench/eval_hybrid.py<br/>offline hybrid sweep"]
  A --> C["evla.cli run<br/>oracle+scripted ceiling"]
  C --> D["evla.cli sweep<br/>noisy perception curve"]
  A -.-> E["evla.cli run --backend hf<br/>vlm+llm + ablations"]
  C --> F["evla.cli report<br/>Markdown + HTML + JSON"]
  E -.-> F
```

| Stage | Command | Output | Needs |
| --- | --- | --- | --- |
| Phase 0 perception probe (CPU) | `python3 bench/probe.py --arms geometric_ceiling,cv` | `bench/probe_cpu.json` | CPU, ~7s |
| Phase 0 perception probe (VLM) | `python3 bench/probe.py --arms vlm --render-scale 2` | `bench/probe_vlm7b_x2.json` | 1× GPU (~5 min) |
| Offline hybrid sweep | `python3 bench/eval_hybrid.py` | stdout table (from cached VLM replies) | CPU, seconds |
| Planning ceiling | `python3 -m evla.cli run --arm oracle+scripted --split test --attribute` | `runs/ceiling/{summary.json,trajectories.jsonl}` | CPU, ~6s |
| Perception-quality sweep | `python3 -m evla.cli sweep --split test` | `runs/sweep_perception.json` | CPU, ~1 min |
| Full agent + attribution | `python3 -m evla.cli --backend hf run --arm vlm+llm --split test --attribute` | `runs/vlm_llm_test/` | 1× GPU (48GB) |
| Paired comparison | `python3 -m evla.cli compare runs/a runs/b` | paired bootstrap diff JSON | CPU, seconds |
| Report builder | `python3 -m evla.cli report --runs runs --out runs/report` | `report.{md,html,json}` | CPU, seconds |

All commands assume `export PYTHONPATH="$PWD/src:$PYTHONPATH"`.

---

## 1. Measure perception standalone (Phase 0)

Before running a planner on top of a vision model, measure whether the vision
model clears the classical-CV floor and how close it gets to the geometric
ceiling:

```bash
# CPU floor and geometric ceiling on 30 val episodes
python3 bench/probe.py --arms geometric_ceiling,cv --out bench/probe_cpu.json

# Real VLM on GPU at 1008x784 (render_scale=2 if starting from 504x392, or
# default RenderConfig which is now 1008x784)
python3 bench/probe.py --arms vlm --model Qwen/Qwen2.5-VL-7B-Instruct \
  --out bench/probe_vlm7b_x2.json
```

`probe.py` also records `box_scale_diagnostics` (catching normalised-vs-pixel
coordinate bugs) and caches raw model replies beside ground-truth boxes so
geometry rules and `HybridPerception` guards can be swept offline with
`bench/analyse_boxes.py` and `bench/eval_hybrid.py`.

## 2. Verify the planning ceiling on `test`

```bash
python3 -m evla.cli run --arm oracle+scripted --split test --attribute \
  --out runs/ceiling
```

This checks that every episode in `test` (seeds 2000–2019) is solvable under
the real motor action space and step budget. The committed run in
`runs/ceiling/summary.json` scores **20/20**.

## 3. Sweep perception noise on CPU

To see how sensitive task success is to localisation error — and how much
bounded grasp recovery buys — sweep `NoisyPerception` against `ScriptedPlanner`:

```bash
python3 -m evla.cli sweep --split test --sigmas 0,10,18,25,35,50 \
  --out runs/sweep_perception.json
```

For each `sigma` (in mm), this runs `grasp_recovery=False` and
`grasp_recovery=True` on the same seeds and writes bootstrap CIs for every
point.

## 4. Run the real VLM + LLM arms (GPU)

Every combination of perception (`oracle`, `geometric_ceiling`, `cv`, `vlm`,
`hybrid`, `noisy`) and planner (`scripted`, `llm`, `reactive`, `random`) is
selected via `--arm <perception>+<planner>`:

```bash
# Headline arm with counterfactual attribution
python3 -m evla.cli --backend hf run --arm vlm+llm --split test --attribute \
  --out runs/vlm_llm_test

# Ablations on the exact same seeds
python3 -m evla.cli --backend hf run --arm oracle+llm --split test --out runs/oracle_llm_test
python3 -m evla.cli --backend hf run --arm vlm+scripted --split test --out runs/vlm_scripted_test
python3 -m evla.cli --backend hf run --arm vlm+llm --split test --max-replans 0 --out runs/vlm_llm_noreplan
python3 -m evla.cli --backend hf run --arm vlm+llm --split test --no-grasp-recovery --out runs/vlm_llm_norecovery
```

On a Slurm cluster, `bench/bench.sh` wraps `python3 -u -m evla.cli "$@"`. See
the [cluster guide](guides/cluster.md) and [running the real models](guides/real-models.md).

## 5. Compare arms and build the report

```bash
python3 -m evla.cli compare runs/vlm_llm_test runs/ceiling
python3 -m evla.cli report --runs runs --out runs/report
```

`report.py` scans every subdirectory under `--runs` containing a `summary.json`,
computes paired bootstrap comparisons against the ceiling, builds a failure-mode
gallery with inline PNG data URIs of failing episodes, and writes
`runs/report/report.md`, `report.html`, and `report.json`.
