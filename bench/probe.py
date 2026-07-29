"""Phase 0 probe: can a vision-language model parse these scenes at all?

This is a go/no-go measurement taken *before* any agent is built, because the
project's premise depends on it. If a VLM cannot read these frames into a
structured scene better than fifty lines of OpenCV, then the "vision-language"
half of the vision-language-action agent is decoration, and it is far better to
learn that on day one than after building six phases on top of it.

Four arms, chosen so the result decomposes:

  geometric_ceiling  perfect detection, real 2D->3D geometry.
                     The best any detector could do through this pipeline.
  cv                 colour segmentation. The floor a VLM must clear.
  vlm                the candidate model.
  (per tier)         every arm split by clean / clutter / occluded, because an
                     average over tiers can hide a model that only works on the
                     easy ones.

Without the ceiling arm, every millimetre of un-projection bias would be
charged to the model, overstating what a better model could buy.

Usage:
    python3 bench/probe.py --arms geometric_ceiling,cv          # no GPU needed
    python3 bench/probe.py --arms all --model Qwen/Qwen2.5-VL-7B-Instruct
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from evla.ledger import CallLedger                                    # noqa: E402
from evla.perception.cv_baseline import CVPerception                  # noqa: E402
from evla.perception.oracle import GeometricCeilingPerception, OraclePerception  # noqa: E402
from evla.perception.scoring import aggregate, score_percept          # noqa: E402
from evla.sim.render import ground_truth_boxes                        # noqa: E402
from evla.sim.tabletop import TabletopEnv                             # noqa: E402
from evla.sim.tasks import generate_episode, split_seeds              # noqa: E402


def box_scale_diagnostic(percept, scene, cfg) -> dict:
    """Check whether the model's boxes live in the coordinate frame we assume.

    A vision-language model may return boxes normalised to 0-1000, or in the
    frame its preprocessor resized to, rather than in the pixels we rendered.
    Either mistake yields plausible-looking coordinates that are wrong by a
    constant factor, which would show up as a large position error and be
    misread as "the model cannot localise". Comparing the extent of predicted
    boxes against the extent of true boxes catches it immediately.
    """
    truth = ground_truth_boxes(scene, cfg)
    if not truth or not percept.objects:
        return {}
    t_max_x = max(b.bbox[2] for b in truth.values())
    t_max_y = max(b.bbox[3] for b in truth.values())
    p_max_x = max(o.bbox[2] for o in percept.objects)
    p_max_y = max(o.bbox[3] for o in percept.objects)
    return {
        "truth_max_xy": [t_max_x, t_max_y],
        "pred_max_xy": [p_max_x, p_max_y],
        "implied_scale_x": round(p_max_x / max(1, t_max_x), 3),
        "implied_scale_y": round(p_max_y / max(1, t_max_y), 3),
    }


def build_arm(name: str, env, cfg, args, ledger):
    if name == "geometric_ceiling":
        return GeometricCeilingPerception(env)
    if name == "oracle":
        return OraclePerception(env)
    if name == "cv":
        return CVPerception(cfg)
    if name == "vlm":
        from evla.backends.hf import HFBackend
        from evla.perception.vlm import VLMPerception
        backend = HFBackend(ledger=ledger, vlm_model=args.model)
        return VLMPerception(backend, cfg, name=f"vlm:{args.model.split('/')[-1]}")
    raise ValueError(f"unknown arm {name!r}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--arms", default="geometric_ceiling,cv")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--out", default="bench/probe_results.json")
    ap.add_argument("--dump-raw", type=int, default=3,
                    help="how many raw model replies to keep, for inspection")
    args = ap.parse_args()

    arms = ["geometric_ceiling", "cv", "vlm"] if args.arms == "all" \
        else [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = split_seeds(args.split, args.n)
    ledger = CallLedger()

    print(f"[probe] split={args.split} n={len(seeds)} arms={arms}")
    results: dict[str, dict] = {}
    raw_samples: dict[str, list] = {}

    for arm in arms:
        scores, by_tier, diagnostics = [], {}, []
        raw_samples[arm] = []
        t0 = time.time()
        n_failed_parse = 0

        for i, seed in enumerate(seeds):
            ep = generate_episode(seed)
            env = TabletopEnv(ep)
            obs = env.reset()
            perceiver = build_arm(arm, env, ep.render_cfg, args, ledger)

            percept = perceiver.perceive(obs.frame, ep.instruction)
            score = score_percept(percept, env.scene, ep.render_cfg)
            scores.append(score)
            by_tier.setdefault(ep.tier, []).append(score)
            if percept.parse_failed:
                n_failed_parse += 1
            if i < 3:
                d = box_scale_diagnostic(percept, env.scene, ep.render_cfg)
                if d:
                    diagnostics.append(d)
            if percept.raw and len(raw_samples[arm]) < args.dump_raw:
                raw_samples[arm].append({"seed": seed, "raw": percept.raw[:1500]})

            if arm == "vlm" and (i + 1) % 5 == 0:
                print(f"    [{arm}] {i + 1}/{len(seeds)}  "
                      f"{(time.time() - t0) / (i + 1):.1f}s/frame", flush=True)

        agg = aggregate(scores)
        agg["seconds"] = round(time.time() - t0, 1)
        agg["parse_failures"] = n_failed_parse
        agg["box_scale_diagnostics"] = diagnostics
        agg["by_tier"] = {t: aggregate(v) for t, v in sorted(by_tier.items())}
        results[arm] = agg

        print(f"  {arm:20s} F1={agg['f1']:.3f}  colour={agg['color_accuracy']:.3f}  "
              f"shape={agg['shape_accuracy']:.3f}  "
              f"err={agg['mean_position_error_mm']}mm  "
              f"beyond_tol={agg['frac_beyond_grasp_tol']:.3f}  "
              f"({agg['seconds']}s)", flush=True)

    payload = {
        "split": args.split, "n_episodes": len(seeds), "model": args.model,
        "results": results, "ledger": ledger.to_dict(), "raw_samples": raw_samples,
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"[probe] wrote {out}")

    # -- the verdict, stated in the terms the roadmap set out ------------
    if "vlm" in results and "cv" in results:
        v, c = results["vlm"], results["cv"]
        print("\n[verdict]")
        print(f"  VLM F1 {v['f1']:.3f} vs CV floor {c['f1']:.3f}  "
              f"-> {'VLM clears the floor' if v['f1'] > c['f1'] else 'VLM DOES NOT clear the floor'}")
        print(f"  VLM colour {v['color_accuracy']:.3f} vs CV {c['color_accuracy']:.3f}")
        if "geometric_ceiling" in results:
            g = results["geometric_ceiling"]
            print(f"  headroom to geometric ceiling: F1 {g['f1'] - v['f1']:+.3f}, "
                  f"position {v['mean_position_error_mm']} vs "
                  f"{g['mean_position_error_mm']}mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
