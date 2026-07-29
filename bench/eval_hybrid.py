"""Evaluate the VLM+CV hybrid offline, replaying cached model output.

The VLM's replies from the probe are on disk, and the frames are deterministic
functions of their seeds, so the whole hybrid can be scored without a GPU: read
back what the model said, re-render the frame, run the segmenter, and combine.
Seconds instead of a four-minute GPU job per idea.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from evla.perception.cv_baseline import CVPerception          # noqa: E402
from evla.perception.hybrid import HybridPerception           # noqa: E402
from evla.perception.scoring import aggregate, score_percept  # noqa: E402
from evla.perception.vlm import percept_from_items, _extract_json_array  # noqa: E402
from evla.sim.render import Camera                            # noqa: E402
from evla.sim.tabletop import TabletopEnv                     # noqa: E402
from evla.sim.tasks import generate_episode                   # noqa: E402


class ReplayVLM:
    """Serves a cached reply instead of calling the model."""

    name = "vlm_replay"

    def __init__(self, raw_by_seed: dict[int, str], cfg):
        self.raw_by_seed = raw_by_seed
        self.cfg = cfg
        self.cam = Camera(cfg, scale=1)
        self.seed = None

    def perceive(self, frame, instruction: str = ""):
        raw = self.raw_by_seed[self.seed]
        items, repaired = _extract_json_array(raw)
        return percept_from_items(items, self.cam, self.cfg, "vlm_replay",
                                  raw, repaired)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default="bench/probe_vlm7b_cached.json")
    args = ap.parse_args()

    data = json.load(open(args.probe))
    samples = data["raw_samples"]["vlm"]
    raw_by_seed = {s["seed"]: s["raw"] for s in samples}

    VARIANTS = [(0.055, True), (0.080, True), (0.100, True), (0.130, True), (9.99, True), (9.99, False)]
    arms = {"vlm (replayed)": [], "cv": []}
    for s, g in VARIANTS:
        arms[f"hybrid shift={s*1000:.0f}mm colgrp={g}"] = []
    by_tier = {name: {} for name in arms}
    snapped_total, vlm_total = 0, 0

    for s in samples:
        seed = s["seed"]
        ep = generate_episode(seed)
        env = TabletopEnv(ep)
        obs = env.reset()
        cfg = ep.render_cfg

        replay = ReplayVLM(raw_by_seed, cfg)
        replay.seed = seed
        cv = CVPerception(cfg)

        for name, perceiver in (("vlm (replayed)", replay), ("cv", cv),
                                *[(f"hybrid shift={s*1000:.0f}mm colgrp={g}",
                                   HybridPerception(replay, cfg, cv,
                                                    max_snap_shift=s,
                                                    require_color_group=g))
                                  for s, g in VARIANTS]):
            p = perceiver.perceive(obs.frame, ep.instruction)
            score = score_percept(p, env.scene, cfg)
            arms[name].append(score)
            by_tier[name].setdefault(ep.tier, []).append(score)
            if name.startswith("hybrid"):
                snapped_total += getattr(p, "n_snapped", 0)
                vlm_total += getattr(p, "n_vlm", 0)

    print(f"replayed {len(samples)} cached frames\n")
    hdr = f"{'arm':34s} {'F1':>6s} {'prec':>6s} {'recall':>7s} {'colour':>7s} {'shape':>7s} {'err':>8s} {'beyond tol':>11s}"
    print(hdr)
    print("-" * len(hdr))
    for name, scores in arms.items():
        a = aggregate(scores)
        print(f"{name:34s} {a['f1']:6.3f} {a['precision']:6.3f} {a['recall']:7.3f} "
              f"{a['color_accuracy']:7.3f} {a['shape_accuracy']:7.3f} "
              f"{a['mean_position_error_mm']:7.1f}m {a['frac_beyond_grasp_tol']:10.3f}")

    print(f"\nsnapped {snapped_total}/{vlm_total} VLM detections onto CV blobs "
          f"({100 * snapped_total / max(1, vlm_total):.0f}%)")

    print("\nper tier:")
    for name in arms:
        parts = []
        for tier, sc in sorted(by_tier[name].items()):
            a = aggregate(sc)
            parts.append(f"{tier}: F1={a['f1']:.2f} err={a['mean_position_error_mm']:.0f}mm")
        print(f"  {name:34s} " + "   ".join(parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
