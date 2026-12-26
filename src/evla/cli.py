"""Command line: build agents, run episodes, attribute failures, report.

    python3 -m evla.cli render --seed 2000 --out frame.png
    python3 -m evla.cli run    --arm oracle+scripted --split test
    python3 -m evla.cli run    --arm vlm+llm --split test --attribute
    python3 -m evla.cli sweep  --split test
    python3 -m evla.cli report --runs runs/bench

An "arm" is a perception and a planner joined by `+`, so every combination the
experiment needs is expressible without a new flag: `vlm+llm` is the headline,
`oracle+llm` isolates the planner, `vlm+scripted` isolates perception, and
`oracle+scripted` is the ceiling.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

from evla.analysis import compare_arms, summarise_arm
from evla.attribution import attribute_episode, summarise
from evla.ledger import CallLedger
from evla.runner import Runner, write_jsonl
from evla.sim.tasks import TASK_NAMES, TIERS, generate_episode, split_seeds

PERCEPTIONS = ("oracle", "geometric_ceiling", "cv", "vlm", "hybrid", "noisy")
PLANNERS = ("scripted", "llm", "reactive", "random")


def make_perception_factory(kind: str, args, backend_holder):
    """Return a zero-argument factory producing a fresh perception each call.

    Factories rather than instances, because the attribution ladder re-runs an
    episode several times and shared RNG state would make run B something other
    than a clean swap of run A.
    """
    from evla.sim.render import RenderConfig

    cfg = RenderConfig.for_tier("clutter")  # only width/height/fov are read here

    if kind == "oracle":
        from evla.perception.oracle import OraclePerception
        return lambda: OraclePerception(None)
    if kind == "geometric_ceiling":
        from evla.perception.oracle import GeometricCeilingPerception
        return lambda: GeometricCeilingPerception(None)
    if kind == "noisy":
        from evla.perception.noisy import NoiseProfile, NoisyPerception
        profile = NoiseProfile(
            miss_rate=args.noise_miss, color_error_rate=args.noise_color,
            position_sigma=args.noise_sigma,
        )
        return lambda: NoisyPerception(None, profile, seed=args.seed)
    if kind == "cv":
        from evla.perception.cv_baseline import CVPerception
        return lambda: CVPerception(cfg)
    if kind in ("vlm", "hybrid"):
        from evla.perception.cv_baseline import CVPerception
        from evla.perception.hybrid import HybridPerception
        from evla.perception.vlm import VLMPerception

        def build():
            backend = backend_holder()
            vlm = VLMPerception(backend, cfg, name=f"vlm:{args.vlm_model.split('/')[-1]}")
            return HybridPerception(vlm, cfg) if kind == "hybrid" else vlm
        return build
    raise ValueError(f"unknown perception {kind!r}; expected one of {PERCEPTIONS}")


def make_planner_factory(kind: str, args, backend_holder):
    if kind == "scripted":
        from evla.planner.scripted import ScriptedPlanner
        return lambda: ScriptedPlanner()
    if kind == "reactive":
        from evla.planner.reactive import ReactivePlanner
        return lambda: ReactivePlanner()
    if kind == "random":
        from evla.planner.reactive import RandomPlanner
        return lambda: RandomPlanner(seed=args.seed)
    if kind == "llm":
        from evla.planner.llm import LLMPlanner
        return lambda: LLMPlanner(backend_holder(),
                                  occlusion_hint=not args.no_occlusion_hint,
                                  name=f"llm:{args.llm_model.split('/')[-1]}")
    raise ValueError(f"unknown planner {kind!r}; expected one of {PLANNERS}")


def parse_arm(arm: str) -> tuple[str, str]:
    if "+" not in arm:
        raise ValueError(f"arm must look like 'perception+planner', got {arm!r}")
    p, q = arm.split("+", 1)
    return p.strip(), q.strip()


class BackendHolder:
    """Builds the model backend once, on first use.

    Loading a 16GB VLM per episode would exhaust the GPU; loading it at all for
    a mock-only run would be a pointless three-minute wait. Deferring both
    decisions to first use handles the two cases with one object.
    """

    def __init__(self, args, ledger: CallLedger):
        self.args = args
        self.ledger = ledger
        self._backend = None

    def __call__(self):
        if self._backend is None:
            if self.args.backend == "mock":
                from evla.backends.mock import MockBackend
                self._backend = MockBackend(ledger=self.ledger)
            else:
                from evla.backends.hf import HFBackend
                self._backend = HFBackend(ledger=self.ledger,
                                          vlm_model=self.args.vlm_model,
                                          llm_model=self.args.llm_model)
        return self._backend


# -- commands -------------------------------------------------------------


def cmd_render(args) -> int:
    from evla.sim.render import render
    ep = generate_episode(args.seed, task=args.task, tier=args.tier)
    img = render(ep.scene, ep.render_cfg)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    print(f"seed {ep.seed}  {ep.task}/{ep.tier}")
    print(f"  instruction: {ep.instruction}")
    print(f"  goal: {ep.goal.to_dict()}")
    print(ep.scene.summary())
    print(f"wrote {out}")
    return 0


def cmd_run(args) -> int:
    perception_kind, planner_kind = parse_arm(args.arm)
    seeds = split_seeds(args.split, args.n)
    ledger = CallLedger()
    holder = BackendHolder(args, ledger)

    make_perception = make_perception_factory(perception_kind, args, holder)
    make_planner = make_planner_factory(planner_kind, args, holder)
    runner_kwargs = {
        "max_replans": args.max_replans,
        "log_steps": not args.no_step_log,
        "grasp_recovery": not args.no_grasp_recovery,
    }

    out_dir = pathlib.Path(args.out or f"runs/{args.arm.replace('+', '_')}_{args.split}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[run] arm={args.arm} split={args.split} n={len(seeds)} "
          f"backend={args.backend} replans={args.max_replans} "
          f"grasp_recovery={not args.no_grasp_recovery}")

    results, attributions = [], []
    t0 = time.time()
    for i, seed in enumerate(seeds):
        ep = generate_episode(seed)
        if args.attribute:
            attribution, runs = attribute_episode(ep, make_perception, make_planner,
                                                  runner_kwargs)
            attributions.append(attribution)
            result = runs["a_headline"]
        else:
            result = Runner(make_perception(), make_planner(), ledger=ledger,
                            **runner_kwargs).run(ep)
        results.append(result)

        mark = "ok " if result.success else "FAIL"
        cause = f" cause={attributions[-1].cause}" if args.attribute else ""
        print(f"  [{i + 1:3d}/{len(seeds)}] seed={seed} {ep.task:16s} {ep.tier:9s} "
              f"{mark} steps={result.steps:3d}/{result.max_steps} "
              f"replans={result.replans}{cause}", flush=True)

    elapsed = time.time() - t0
    summary = summarise_arm(results)
    payload = {
        "arm": args.arm, "split": args.split, "n_episodes": len(seeds),
        "backend": args.backend, "vlm_model": args.vlm_model,
        "llm_model": args.llm_model, "max_replans": args.max_replans,
        "grasp_recovery": not args.no_grasp_recovery,
        "seconds": round(elapsed, 1), "summary": summary,
        "ledger": ledger.to_dict(),
    }
    if attributions:
        payload["attribution"] = summarise(attributions)
        payload["attributions"] = [a.to_dict() for a in attributions]

    write_jsonl(results, out_dir / "trajectories.jsonl",
                include_steps=not args.no_step_log)
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2))

    sr = summary["success_rate"]
    print(f"\n[run] success {summary['n_success']}/{len(seeds)} = "
          f"{100 * sr['point']:.0f}% [95% CI {100 * sr['low']:.0f}, {100 * sr['high']:.0f}]")
    print(f"[run] mean replans {summary['mean_replans']}, "
          f"model calls/episode {summary['mean_model_calls']}, {elapsed:.0f}s")
    if attributions:
        att = payload["attribution"]
        print(f"[run] failure attribution: {att['counts']}")
        print(f"[run] failure share: {att['failure_share']}")
    print(f"[run] wrote {out_dir}")
    return 0


def cmd_sweep(args) -> int:
    """Perception-quality sweep: how good would the eyes have to be?"""
    from evla.perception.noisy import NoiseProfile, NoisyPerception
    from evla.planner.scripted import ScriptedPlanner

    seeds = split_seeds(args.split, args.n)
    sigmas = [float(s) / 1000.0 for s in args.sigmas.split(",")]
    rows = []
    print(f"[sweep] split={args.split} n={len(seeds)} sigmas={args.sigmas} (mm)")

    for sigma in sigmas:
        for recovery in (False, True):
            results = []
            for seed in seeds:
                ep = generate_episode(seed)
                profile = NoiseProfile(position_sigma=sigma)
                results.append(
                    Runner(NoisyPerception(None, profile, seed=seed),
                           ScriptedPlanner(), max_replans=args.max_replans,
                           log_steps=False, grasp_recovery=recovery).run(ep)
                )
            s = summarise_arm(results)
            rows.append({"position_sigma_mm": round(sigma * 1000, 1),
                         "grasp_recovery": recovery, **s})
            sr = s["success_rate"]
            print(f"  sigma={sigma * 1000:5.1f}mm recovery={str(recovery):5s} -> "
                  f"{s['n_success']:2d}/{len(seeds)} "
                  f"[{100 * sr['low']:.0f}, {100 * sr['high']:.0f}]", flush=True)

    out = pathlib.Path(args.out or "runs/sweep_perception.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"split": args.split, "n_episodes": len(seeds),
                               "rows": rows}, indent=2))
    print(f"[sweep] wrote {out}")
    return 0


def cmd_compare(args) -> int:
    from evla.runner import EpisodeResult

    def load(path):
        rows = [json.loads(line) for line in
                pathlib.Path(path).joinpath("trajectories.jsonl").read_text().splitlines()]
        return [EpisodeResult(
            seed=r["seed"], task=r["task"], tier=r["tier"],
            instruction=r["instruction"], success=r["success"], steps=r["steps"],
            max_steps=r["max_steps"], cycles=r["cycles"], replans=r["replans"],
            failure_reason=r["failure_reason"], perception=r["perception"],
            planner=r["planner"], seconds=r["seconds"], ledger=r["ledger"],
        ) for r in rows]

    a, b = load(args.a), load(args.b)
    result = compare_arms(a, b, args.a, args.b)
    print(json.dumps(result, indent=2))
    return 0


def cmd_report(args) -> int:
    from evla.report import build_report
    return build_report(args.runs, args.out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="evla")
    ap.add_argument("--backend", default="mock", choices=("mock", "hf"))
    ap.add_argument("--vlm-model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--llm-model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--seed", type=int, default=0)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("render", help="render one episode to a png")
    p.add_argument("--seed", type=int, default=2000)
    p.add_argument("--task", choices=TASK_NAMES)
    p.add_argument("--tier", choices=TIERS)
    p.add_argument("--out", default="bench/frame.png")
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("run", help="run an arm over a split")
    p.add_argument("--arm", default="oracle+scripted",
                   help="perception+planner, e.g. vlm+llm")
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--max-replans", type=int, default=3)
    p.add_argument("--attribute", action="store_true",
                   help="run the counterfactual ladder on every episode")
    p.add_argument("--no-grasp-recovery", action="store_true")
    p.add_argument("--no-occlusion-hint", action="store_true")
    p.add_argument("--no-step-log", action="store_true")
    p.add_argument("--noise-sigma", type=float, default=0.0)
    p.add_argument("--noise-miss", type=float, default=0.0)
    p.add_argument("--noise-color", type=float, default=0.0)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("sweep", help="sweep perception quality against success")
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--sigmas", default="0,10,18,25,35,50")
    p.add_argument("--max-replans", type=int, default=3)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("compare", help="paired bootstrap between two run dirs")
    p.add_argument("a")
    p.add_argument("b")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("report", help="build the report from run directories")
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="runs/report")
    p.set_defaults(func=cmd_report)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
