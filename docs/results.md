# Results

Every number on this page comes from committed JSON outputs in `bench/` and
`runs/`.

!!! warning "Work in progress"
    The Phase 0 perception probe (30 `val` episodes on an A40 GPU) and the
    `oracle+scripted` ceiling verification (20 `test` episodes) are complete.
    Full GPU benchmark runs for `vlm+llm`, `oracle+llm`, `vlm+scripted`, and
    the Phase 6 ablations have not been committed yet.

---

## 1. Phase 0 perception probe (30 `val` episodes)

Source files: `bench/probe_cpu.json`, `bench/probe_vlm7b.json`, and
`bench/probe_vlm7b_x2.json`. Model: `Qwen/Qwen2.5-VL-7B-Instruct` on one
NVIDIA A40 (48GB), greedy decoding, 0 parse failures across all frames.

| Arm | Res. | F1 | Colour | Shape | Mean err | >30mm |
| --- | --- | --- | --- | --- | --- | --- |
| `geometric_ceiling` | 504×392 | 1.000 | 1.000 | 1.000 | 12.96mm | 9.3% |
| `cv` floor | 504×392 | 0.809 | 0.595 | 0.763 | 15.31mm | 14.2% |
| `vlm` | 504×392 | 0.884 | 0.840 | 0.989 | 42.96mm | 77.0% |
| **`vlm`** | **1008×784** | **0.969** | **0.877** | **1.000** | **17.02mm** | **12.2%** |

Precision / recall / p90 position error / wall-clock time (30 frames):
`geometric_ceiling` 1.000 / 1.000 / 29.51mm (3.9s CPU); `cv` 0.987 / 0.685 /
33.99mm (2.9s CPU); `vlm` @ 504×392 0.903 / 0.866 / 66.68mm (258.2s A40);
`vlm` @ 1008×784 **0.995 / 0.944 / 30.98mm (280.1s A40)**.

### Per-tier breakdown

| Arm | Tier | F1 | Colour | Shape | Mean err | >30mm |
| --- | --- | --- | --- | --- | --- | --- |
| `geometric_ceiling` | `clean` | 1.000 | 1.000 | 1.000 | 14.90mm | 18.6% |
| `geometric_ceiling` | `clutter` | 1.000 | 1.000 | 1.000 | 12.19mm | 8.0% |
| `geometric_ceiling` | `occluded` | 1.000 | 1.000 | 1.000 | 12.77mm | 5.9% |
| `cv` floor | `clean` | 0.822 | 0.467 | 0.833 | 18.07mm | 23.3% |
| `cv` floor | `clutter` | 0.813 | 0.607 | 0.705 | 14.65mm | 9.8% |
| `cv` floor | `occluded` | 0.797 | 0.649 | 0.789 | 14.56mm | 14.0% |
| `vlm` (504×392) | `clean` | 0.905 | 0.974 | 1.000 | 38.86mm | 63.2% |
| `vlm` (504×392) | `clutter` | 0.842 | 0.833 | 0.972 | 44.26mm | 87.5% |
| `vlm` (504×392) | `occluded` | 0.917 | 0.779 | 1.000 | 43.77mm | 74.0% |
| `vlm` (1008×784) | `clean` | 0.976 | 1.000 | 1.000 | 17.57mm | 14.6% |
| `vlm` (1008×784) | `clutter` | 0.959 | 0.878 | 1.000 | 15.99mm | 7.3% |
| `vlm` (1008×784) | `occluded` | 0.976 | 0.815 | 1.000 | 17.78mm | 16.1% |

### What the probe changed

<div class="ag-verdict" markdown>
**Resolution, not the model, was the binding constraint.** At 504×392 objects
are only ~40px across, so 77.0% of VLM detections landed outside the 30mm grasp
tolerance. Doubling render resolution to 1008×784 brought mean error down from
42.96mm to 17.02mm — within 4mm of the 12.96mm geometric ceiling — and lifted
F1 to 0.969 for 8% more inference time (8.6s → 9.3s/frame).
</div>

Before doubling resolution, two other hypotheses were tested and closed by
measurement:

- **Coordinate-scale bug ruled out:** `box_scale_diagnostics` showed implied
  scale ≈ 1.000–1.006 on both axes, with zero JSON parse failures.
- **Un-projection bias ruled out:** offline sweeps over eight box→table rules
  (`bench/analyse_boxes.py`) confirmed that the existing half-width correction
  in `bbox_to_table_xy` is already optimal; debiasing a +5–10px skew made
  within-tolerance accuracy worse (39.5% vs 50.6%).
- **The `HybridPerception` near-miss:** at 504×392, snapping VLM detections to
  CV blobs beat the VLM on every axis (F1 0.889, 23.9mm error), which initially
  looked like a general "VLMs know *what*, CV knows *where*" law. That turned
  out to be an artefact of under-resolution. `HybridPerception` remains in the
  repo as an ablation for resolution-constrained settings.

---

## 2. Test-split ceiling verification (`runs/ceiling/summary.json`)

20 held-out `test` episodes (seeds 2000–2019), covering all 5 tasks (4 episodes
each) and all 3 tiers (5 `clean`, 10 `clutter`, 5 `occluded`).

| Arm | N | Success (95% CI) | Replans | Steps | Calls/ep |
| --- | --- | --- | --- | --- | --- |
| `oracle+scripted` | 20 | **100% [100, 100]** (20/20) | 0.20 | 56.5 | 0.0 |

All 4 `occluded_search` episodes required exactly 1 replan (cycle 0 moves the
occluder out of the way; cycle 1 re-perceives the revealed target and places it
in the tray). The other 16 episodes solved in 0 replans.

---

## 3. Pending Phase 6 benchmark arms

The following arms are wired in `src/evla/cli.py` and `bench/bench.sh` and are
queued for the GPU benchmark run on `test` (seeds 2000–2019):

| Arm | Role in the experiment |
| --- | --- |
| `vlm+llm` (`--attribute`) | Headline VLA agent with counterfactual failure attribution |
| `oracle+llm` | Isolates the LLM planner under perfect perception |
| `vlm+scripted` | Isolates VLM perception under a correct-by-construction planner |
| `cv+llm` | Classical-CV perception floor |
| `hybrid+llm` | VLM semantics + CV geometry ablation |
| `vlm+llm --max-replans 0` | Open-loop (no-replan) ablation |
| `vlm+llm --no-grasp-recovery` | No local grasp-search ablation |
| `oracle+reactive` / `oracle+random` | Non-LLM planner floors |
