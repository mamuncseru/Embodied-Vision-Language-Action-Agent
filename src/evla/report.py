"""Build the report: Markdown, self-contained HTML, and JSON.

Findings are *derived* from the numbers in `runs/`, not written ahead of them.
Where a comparison is not distinguishable at this sample size the report says
so, in those words, rather than reporting a difference and leaving the reader
to notice the interval spans zero.

The HTML is self-contained — frames are embedded as data URIs — so it can be
opened from a filesystem or handed to someone without the repo.
"""

from __future__ import annotations

import base64
import io
import json
import pathlib

from evla.analysis import compare_arms

CAUSE_LABELS = {
    "perception": "Perception",
    "planning": "Planning",
    "control_or_env": "Control / environment",
    "success": "Succeeded",
}


def _load_runs(runs_dir: pathlib.Path) -> dict[str, dict]:
    """Every subdirectory holding a summary.json is one arm."""
    out = {}
    for path in sorted(runs_dir.rglob("summary.json")):
        try:
            out[path.parent.name] = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
    return out


def _load_results(run_dir: pathlib.Path):
    from evla.runner import EpisodeResult

    traj = run_dir / "trajectories.jsonl"
    if not traj.exists():
        return []
    rows = [json.loads(line) for line in traj.read_text().splitlines() if line.strip()]
    return [EpisodeResult(
        seed=r["seed"], task=r["task"], tier=r["tier"], instruction=r["instruction"],
        success=r["success"], steps=r["steps"], max_steps=r["max_steps"],
        cycles=r["cycles"], replans=r["replans"], failure_reason=r["failure_reason"],
        perception=r["perception"], planner=r["planner"], seconds=r["seconds"],
        ledger=r["ledger"],
    ) for r in rows]


def _ci(d: dict) -> str:
    if not d:
        return "—"
    return f"{100 * d['point']:.0f}% [{100 * d['low']:.0f}, {100 * d['high']:.0f}]"


def _frame_data_uri(seed: int, width: int = 420) -> str:
    """Render an episode's opening frame as an inline data URI."""
    from evla.sim.render import render
    from evla.sim.tasks import generate_episode

    ep = generate_episode(seed)
    img = render(ep.scene, ep.render_cfg)
    img.thumbnail((width, width))
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _markdown(runs: dict, comparisons: list[dict]) -> str:
    lines = [
        "# Embodied Vision-Language-Action Agent — Results",
        "",
        "Every figure below is produced by `python3 -m evla.cli report`; none is",
        "written by hand. Intervals are 95% percentile bootstrap.",
        "",
        "## Headline: task success",
        "",
        "| Arm | Episodes | Success | Mean replans | Model calls/ep | Steps (successes) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, data in sorted(runs.items()):
        s = data.get("summary", {})
        if not s:
            continue
        lines.append(
            f"| `{data.get('arm', name)}` | {s['n_episodes']} | {_ci(s['success_rate'])} "
            f"| {s['mean_replans']} | {s['mean_model_calls']} "
            f"| {s.get('mean_steps_on_success') or '—'} |"
        )

    lines += ["", "**On sample size.** Twenty episodes gives a 95% interval of roughly",
              "±22 points on a 50% success rate. Only large differences are",
              "distinguishable here; the comparison table below states which are.", ""]

    attributed = {n: d for n, d in runs.items() if d.get("attribution")}
    if attributed:
        lines += ["## Failure attribution", "",
                  "Causes established by counterfactual replay, not by asking a model.",
                  "Shares are of *failures*, not of all episodes.", "",
                  "| Arm | Failures | Perception | Planning | Control/env | Ambiguous |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for name, data in sorted(attributed.items()):
            a = data["attribution"]
            c, share = a["counts"], a["failure_share"]
            n_fail = a["n_episodes"] - c["success"]
            lines.append(
                f"| `{data.get('arm', name)}` | {n_fail} "
                f"| {c['perception']} ({100 * share['perception']:.0f}%) "
                f"| {c['planning']} ({100 * share['planning']:.0f}%) "
                f"| {c['control_or_env']} ({100 * share['control_or_env']:.0f}%) "
                f"| {a['n_both_plausible']} |"
            )
        lines += ["", "*Ambiguous* counts episodes the ladder charged to planning or",
                  "control where perception was also measurably poor — the cases where",
                  "the single-cause reading is doing real work.", ""]

    if comparisons:
        lines += ["## Paired comparisons", "",
                  "Same seeds under both arms, so episode difficulty is controlled.", "",
                  "| A | B | A | B | Difference | Distinguishable? |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for c in comparisons:
            if "error" in c:
                continue
            d = c["difference"]
            verdict = ("**yes**" if c["distinguishable"]
                       else "no — interval spans zero")
            lines.append(
                f"| `{c['arm_a']}` | `{c['arm_b']}` | {100 * c['success_a']:.0f}% "
                f"| {100 * c['success_b']:.0f}% "
                f"| {100 * d['point']:+.0f} pts [{100 * d['low']:+.0f}, {100 * d['high']:+.0f}] "
                f"| {verdict} |"
            )
        lines.append("")

    lines += ["## Per-tier success", "",
              "| Arm | " + " | ".join(t for t in ("clean", "clutter", "occluded")) + " |",
              "| --- | --- | --- | --- |"]
    for name, data in sorted(runs.items()):
        by_tier = data.get("summary", {}).get("by_tier", {})
        if not by_tier:
            continue
        cells = []
        for tier in ("clean", "clutter", "occluded"):
            e = by_tier.get(tier)
            cells.append(f"{100 * e['success_rate']:.0f}% (n={e['n']})" if e else "—")
        lines.append(f"| `{data.get('arm', name)}` | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def _html(markdown_body: str, runs: dict, gallery: list[dict]) -> str:
    rows = "".join(
        f"<figure><img src='{g['uri']}' alt='episode {g['seed']}'>"
        f"<figcaption><b>seed {g['seed']}</b> — {g['task']}/{g['tier']}<br>"
        f"<i>{g['instruction']}</i><br>{g['note']}</figcaption></figure>"
        for g in gallery
    )
    body = markdown_body.replace("&", "&amp;").replace("<", "&lt;")
    return f"""<style>
:root {{ color-scheme: light dark; }}
body {{ font: 15px/1.6 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        max-width: 62rem; margin: 2rem auto; padding: 0 1rem; }}
pre {{ white-space: pre-wrap; font-size: 13px; overflow-x: auto; }}
figure {{ display: inline-block; margin: 0 1rem 1.5rem 0; max-width: 26rem; }}
img {{ max-width: 100%; border-radius: 6px; }}
figcaption {{ font-size: 13px; opacity: .85; }}
h1, h2 {{ line-height: 1.25; }}
</style>
<h1>Embodied VLA Agent — Results</h1>
<pre>{body}</pre>
<h2>Failure gallery</h2>
<p>Opening frames of episodes the agent failed, with the cause the
counterfactual ladder assigned.</p>
{rows}
"""


def build_report(runs_dir: str, out_dir: str) -> int:
    runs_path = pathlib.Path(runs_dir)
    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    runs = _load_runs(runs_path)
    if not runs:
        print(f"[report] no summary.json found under {runs_path}")
        return 1

    # Paired comparisons between every arm and the ceiling, where present.
    comparisons = []
    results_by_arm = {name: _load_results(runs_path / name) for name in runs}
    ceiling = next((n for n in runs if "oracle_scripted" in n or "ceiling" in n), None)
    if ceiling:
        for name in runs:
            if name == ceiling or not results_by_arm[name] or not results_by_arm[ceiling]:
                continue
            comparisons.append(compare_arms(
                results_by_arm[name], results_by_arm[ceiling],
                runs[name].get("arm", name), runs[ceiling].get("arm", ceiling)))

    md = _markdown(runs, comparisons)
    (out_path / "report.md").write_text(md)

    # Gallery: failed episodes, with the assigned cause.
    gallery = []
    for name, data in sorted(runs.items()):
        for att in data.get("attributions", [])[:60]:
            if att["cause"] == "success" or len(gallery) >= 8:
                continue
            from evla.sim.tasks import generate_episode
            ep = generate_episode(att["seed"])
            gallery.append({
                "seed": att["seed"], "task": att["task"], "tier": att["tier"],
                "instruction": ep.instruction,
                "note": f"cause: <b>{CAUSE_LABELS.get(att['cause'], att['cause'])}</b>"
                        f" &middot; {att['failure_reason'] or ''}",
                "uri": _frame_data_uri(att["seed"]),
            })

    (out_path / "report.html").write_text(_html(md, runs, gallery))
    (out_path / "report.json").write_text(json.dumps(
        {"runs": runs, "comparisons": comparisons}, indent=2))

    print(f"[report] {len(runs)} arms, {len(comparisons)} comparisons, "
          f"{len(gallery)} gallery frames")
    print(f"[report] wrote {out_path}/report.md, report.html, report.json")
    return 0
