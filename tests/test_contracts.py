"""Enforcement of the perception contract (ROADMAP.md).

The claim this project makes is that it can tell perception failures apart from
planning failures. That claim collapses the moment any component on the
perceive-plan-act path can read the true scene graph — a planner with access to
ground-truth poses is not a vision-language-action agent, and every attribution
number derived from it would be meaningless.

Convention is not enough to prevent that; someone (quite possibly me, three
phases from now, debugging at speed) will reach for `env.scene` because it is
right there. So the rule is a test.

The check is static: no module on the restricted list may import
`evla.sim.scene` or `evla.sim.tasks`, directly or via a `from` import. Modules
that legitimately need ground truth — the oracle, the scorer, the attribution
engine — are named explicitly below, with the reason.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "evla"

# Modules that must never see ground truth. Listed by path relative to src/evla.
# Absent files are skipped, so this list can name modules from later phases and
# will start enforcing them the moment they are written.
RESTRICTED = [
    "control/skills.py",
    "perception/vlm.py",
    "perception/cv_baseline.py",
    "perception/hybrid.py",
    "planner/llm.py",
    "planner/scripted.py",
    "planner/reactive.py",
    "planner/random_planner.py",
]

# Ground-truth readers, with justification. Each is excluded from headline
# agent numbers; see the roadmap's isolation discussion.
ALLOWED_GROUND_TRUTH_READERS = {
    "sim/__init__.py": "re-exports the scene types for the sim package",
    "sim/render.py": "turns the scene into pixels",
    "sim/tabletop.py": "is the environment",
    "sim/tasks.py": "generates and verifies episodes",
    "perception/oracle.py": "the perfect-perception ceiling, by construction",
    "perception/scoring.py": "measures percept error against truth",
    "perception/noisy.py": ("degrades ground truth by a measured error model -- "
                            "a simulation of a vision system, never a headline arm"),
    "planner/oracle_probe.py": "ground-truth solvability probe, never an agent",
    "attribution.py": "runs counterfactual replays",
    "runner.py": "owns the environment and checks the goal",
    "cli.py": "constructs episodes; it is the harness, not part of any agent",
    "report.py": "renders results, including ground-truth frames for the gallery",
}

FORBIDDEN_MODULES = {"evla.sim.scene", "evla.sim.tasks"}


def _imported_modules(path: pathlib.Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module)
    return found


@pytest.mark.parametrize("rel", RESTRICTED)
def test_restricted_modules_cannot_reach_ground_truth(rel):
    path = SRC / rel
    if not path.exists():
        pytest.skip(f"{rel} not written yet")
    leaked = _imported_modules(path) & FORBIDDEN_MODULES
    assert not leaked, (
        f"{rel} imports {sorted(leaked)}, which is ground truth. "
        "Spatial targets must arrive through the Percept, not the scene graph."
    )


def test_ground_truth_readers_are_declared():
    """Any new module that reads ground truth must be added to the allowlist
    above, with a reason. This makes the exception list visible rather than
    letting it grow quietly."""
    undeclared = []
    for path in SRC.rglob("*.py"):
        rel = path.relative_to(SRC).as_posix()
        if rel.startswith("sim/scene") or rel in ALLOWED_GROUND_TRUTH_READERS:
            continue
        if _imported_modules(path) & FORBIDDEN_MODULES:
            undeclared.append(rel)
    assert not undeclared, (
        f"undeclared ground-truth readers: {undeclared}. "
        "Add them to ALLOWED_GROUND_TRUTH_READERS with a justification, or "
        "route their spatial information through the Percept."
    )
