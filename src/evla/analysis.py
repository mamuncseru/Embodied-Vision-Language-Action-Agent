"""Aggregation and uncertainty for benchmark results.

Every headline number carries a bootstrap confidence interval, for a reason
specific to this project's scale: the deliverable is 20 episodes, and a 50%
success rate over 20 episodes has a 95% interval of roughly ±22 points. Most
differences between arms at that sample size are not distinguishable from
noise, and a table of bare percentages would invite exactly the over-reading
the intervals are there to prevent.

Comparisons between arms use a **paired** bootstrap, resampling episodes rather
than arms independently. Arms are run on identical seeds, so pairing removes
episode difficulty as a source of variance — the question is whether arm A beat
arm B *on the same episodes*, not whether two independent samples differ.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_RESAMPLES = 10000


@dataclass
class Interval:
    point: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.point:.3f} [{self.low:.3f}, {self.high:.3f}]"

    def as_pct(self) -> str:
        return f"{100 * self.point:.0f}% [{100 * self.low:.0f}, {100 * self.high:.0f}]"

    def to_dict(self) -> dict:
        return {"point": round(self.point, 4), "low": round(self.low, 4),
                "high": round(self.high, 4)}


def bootstrap_mean(values, resamples: int = DEFAULT_RESAMPLES, alpha: float = 0.05,
                   seed: int = 0) -> Interval:
    """Percentile bootstrap interval for a mean (or a rate)."""
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return Interval(float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(resamples, arr.size))
    means = arr[idx].mean(axis=1)
    return Interval(
        point=float(arr.mean()),
        low=float(np.percentile(means, 100 * alpha / 2)),
        high=float(np.percentile(means, 100 * (1 - alpha / 2))),
    )


def paired_bootstrap_diff(a, b, resamples: int = DEFAULT_RESAMPLES,
                          alpha: float = 0.05, seed: int = 0) -> tuple[Interval, float]:
    """Interval for `mean(a) - mean(b)` over paired observations, plus a p-value.

    `a` and `b` must be aligned: element i of each is the same episode under two
    arms. Resampling episodes (not arms) is what makes this paired, and it
    matters here — episode difficulty varies enormously between a `clean`
    pick_place and an `occluded` sort, and unpaired intervals would be dominated
    by that rather than by the difference between arms.

    The p-value is a two-sided bootstrap estimate: the share of resamples whose
    difference falls on the other side of zero, doubled.
    """
    x = np.asarray(list(a), dtype=float)
    y = np.asarray(list(b), dtype=float)
    if x.size != y.size:
        raise ValueError(f"paired bootstrap needs aligned samples, got {x.size} and {y.size}")
    if x.size == 0:
        return Interval(float("nan"), float("nan"), float("nan")), float("nan")

    d = x - y
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(resamples, d.size))
    diffs = d[idx].mean(axis=1)
    point = float(d.mean())
    interval = Interval(
        point=point,
        low=float(np.percentile(diffs, 100 * alpha / 2)),
        high=float(np.percentile(diffs, 100 * (1 - alpha / 2))),
    )
    share_other_side = float((diffs <= 0).mean() if point > 0 else (diffs >= 0).mean())
    return interval, float(min(1.0, 2 * share_other_side))


def summarise_arm(results, seed: int = 0) -> dict:
    """Headline numbers for one arm's episode results."""
    if not results:
        return {}
    success = [float(r.success) for r in results]
    steps_ok = [r.steps for r in results if r.success]
    calls = [r.ledger.get("calls_this_episode", 0) for r in results]

    out = {
        "n_episodes": len(results),
        "success_rate": bootstrap_mean(success, seed=seed).to_dict(),
        "n_success": int(sum(success)),
        "mean_replans": round(float(np.mean([r.replans for r in results])), 2),
        "mean_steps_all": round(float(np.mean([r.steps for r in results])), 1),
        # Steps on successes only. Reported with the success rate always
        # attached: an arm that only solves the easy episodes gets a flattering
        # step count, and the number is misleading without its denominator.
        "mean_steps_on_success": (round(float(np.mean(steps_ok)), 1) if steps_ok else None),
        "mean_model_calls": round(float(np.mean(calls)), 2),
        "budget_exhausted": sum(1 for r in results if r.steps >= r.max_steps),
    }

    for key, attr in (("by_tier", "tier"), ("by_task", "task")):
        groups: dict[str, list] = {}
        for r in results:
            groups.setdefault(getattr(r, attr), []).append(float(r.success))
        out[key] = {
            k: {"n": len(v), "success_rate": round(float(np.mean(v)), 3)}
            for k, v in sorted(groups.items())
        }
    return out


def compare_arms(results_a, results_b, label_a: str, label_b: str,
                 seed: int = 0) -> dict:
    """Paired comparison of two arms run on the same seeds."""
    by_seed_a = {r.seed: r for r in results_a}
    by_seed_b = {r.seed: r for r in results_b}
    shared = sorted(set(by_seed_a) & set(by_seed_b))
    if not shared:
        return {"error": "no shared seeds between arms"}

    a = [float(by_seed_a[s].success) for s in shared]
    b = [float(by_seed_b[s].success) for s in shared]
    interval, p = paired_bootstrap_diff(a, b, seed=seed)
    return {
        "arm_a": label_a, "arm_b": label_b, "n_paired": len(shared),
        "success_a": round(float(np.mean(a)), 4),
        "success_b": round(float(np.mean(b)), 4),
        "difference": interval.to_dict(),
        "p_value": round(p, 4),
        "distinguishable": bool(interval.low > 0 or interval.high < 0),
    }
