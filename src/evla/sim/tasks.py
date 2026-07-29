"""Task definitions, goal predicates, and the episode generator.

Goals are structured objects rather than lambdas so they can be serialised into
trajectory logs, compared across runs, and replayed by the attribution engine.
Every predicate is exact: no partial credit, no fuzzy matching. A success rate
built on a fuzzy goal is a matter of opinion, and this project's whole claim is
that it is measuring something instead of asserting it.

The generator *verifies* the property each tier promises — an `occluded`
episode is re-sampled until the target is genuinely hidden, as measured by the
renderer itself. Difficulty is therefore a fact about the frame, not an
intention in the config.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from evla.sim.render import RenderConfig, visible_fraction
from evla.sim.scene import Body, Gripper, Scene

TaskName = Literal["pick_place", "stack", "sort", "occluded_search", "relational"]
Tier = Literal["clean", "clutter", "occluded"]

TASK_NAMES: tuple[TaskName, ...] = (
    "pick_place",
    "stack",
    "sort",
    "occluded_search",
    "relational",
)
TIERS: tuple[Tier, ...] = ("clean", "clutter", "occluded")

# Colours that are hard to tell apart get grouped; `clean` draws one member per
# group, the harder tiers deliberately draw both.
COLOR_GROUPS: tuple[tuple[str, ...], ...] = (
    ("red", "crimson"),
    ("blue", "navy"),
    ("yellow", "orange"),
    ("green", "olive"),
    ("purple",),
    ("gray",),
)

# Placement region, inset from the table edge so nothing lands out of frame.
PLACE_X = 0.27
PLACE_Y = 0.19
MIN_CLEARANCE = 0.055

# Below this visible fraction we call an object occluded. Chosen so that a
# sliver of colour still shows for some objects (the interesting middle case)
# while `occluded_search` targets are pushed under 0.05.
OCCLUSION_THRESHOLD = 0.35


# --------------------------------------------------------------------------
# Goals
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class InTray:
    body_id: str
    tray_id: str

    def satisfied(self, scene: Scene) -> bool:
        return scene.inside_tray(self.body_id, self.tray_id)

    def to_dict(self) -> dict:
        return {"type": "in_tray", "body": self.body_id, "tray": self.tray_id}


@dataclass(frozen=True)
class StackedOn:
    top_id: str
    bottom_id: str

    def satisfied(self, scene: Scene) -> bool:
        return scene.stacked_on(self.top_id, self.bottom_id)

    def to_dict(self) -> dict:
        return {"type": "stacked_on", "top": self.top_id, "bottom": self.bottom_id}


@dataclass(frozen=True)
class AllOf:
    goals: tuple

    def satisfied(self, scene: Scene) -> bool:
        return all(g.satisfied(scene) for g in self.goals)

    def to_dict(self) -> dict:
        return {"type": "all_of", "goals": [g.to_dict() for g in self.goals]}


Goal = InTray | StackedOn | AllOf


@dataclass
class Episode:
    """One generated task instance: a world, an instruction, and a goal."""

    seed: int
    task: TaskName
    tier: Tier
    instruction: str
    goal: Goal
    scene: Scene
    render_cfg: RenderConfig
    max_steps: int = 60
    # Bookkeeping the runner and the analysis need but the agent may never see.
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "seed": self.seed,
            "task": self.task,
            "tier": self.tier,
            "instruction": self.instruction,
            "goal": self.goal.to_dict(),
            "max_steps": self.max_steps,
            "meta": self.meta,
            "bodies": [
                {
                    "id": b.id,
                    "kind": b.kind,
                    "color": b.color,
                    "pos": b.pos.tolist(),
                    "dims": b.dims.tolist(),
                }
                for b in self.scene.bodies
            ],
        }


# --------------------------------------------------------------------------
# Placement helpers
# --------------------------------------------------------------------------


def _sample_xy(rng: np.random.Generator, scene: Scene, clearance: float = MIN_CLEARANCE,
               tries: int = 400, region: tuple[float, float, float, float] | None = None,
               avoid_trays: bool = True) -> np.ndarray:
    """Rejection-sample a free spot on the table.

    Trays are avoided by default: a distractor that spawns inside a tray is
    visually confusing and can accidentally satisfy a goal predicate.
    """
    x0, x1, y0, y1 = region or (-PLACE_X, PLACE_X, -PLACE_Y, PLACE_Y)
    for _ in range(tries):
        xy = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
        if scene.occupied(xy, clearance):
            continue
        # The margin must cover the placed body's own radius, not just its
        # centre, or objects end up straddling a tray wall and look — to the
        # camera and to a human — as though they are already in it.
        if avoid_trays and any(t.footprint_contains(xy, margin=0.055) for t in scene.trays):
            continue
        return xy
    raise RuntimeError("could not place body: table too crowded")


def _cube(rng, bid, color, xy, size=None) -> Body:
    s = float(size if size is not None else rng.uniform(0.038, 0.050))
    return Body(bid, "cube", color, np.array([xy[0], xy[1], 0.0]), np.array([s, s, s]))


def _cylinder(rng, bid, color, xy, tall=False) -> Body:
    if tall:
        r, h = rng.uniform(0.026, 0.032), rng.uniform(0.115, 0.145)
    else:
        r, h = rng.uniform(0.020, 0.026), rng.uniform(0.045, 0.062)
    return Body(bid, "cylinder", color, np.array([xy[0], xy[1], 0.0]),
                np.array([2 * r, 2 * r, h]))


def _tray(bid, color, xy) -> Body:
    return Body(bid, "tray", color, np.array([xy[0], xy[1], 0.0]),
                np.array([0.150, 0.110, 0.030]), movable=False)


def _spec(target: tuple[str, str], action: str, receptacle: tuple[str, str] | None = None,
          quantifier: str = "one", slot: int = 0, relation: dict | None = None) -> dict:
    """One clause of a `goal_spec`.

    `goal_spec` states the task in terms of *object descriptions* — "the red
    cube goes in the gray tray" — rather than simulator body ids. That is what
    the `ScriptedPlanner` consumes: it stands for perfect understanding of the
    instruction, while still having to find the objects in the `Percept` like
    any other planner. Handing it body ids would have let it bypass perception
    entirely, making it a second oracle rather than a planning ceiling.
    """
    clause = {
        "target": {"color": target[0], "shape": target[1]},
        "action": action,
        "quantifier": quantifier,
        "slot": slot,
    }
    if receptacle:
        clause["receptacle"] = {"color": receptacle[0], "shape": receptacle[1]}
    if relation:
        clause["target"]["relation"] = relation
    return clause


def _pick_colors(rng: np.random.Generator, n: int, tier: Tier) -> list[str]:
    """Draw `n` colours, adding confusable pairs on the harder tiers."""
    groups = list(COLOR_GROUPS)
    rng.shuffle(groups)
    out: list[str] = []
    if tier == "clean":
        for g in groups:
            if len(out) >= n:
                break
            out.append(g[0])
    else:
        for g in groups:
            if len(out) >= n:
                break
            out.append(g[0])
            if len(g) > 1 and len(out) < n and rng.random() < 0.65:
                out.append(g[1])
    while len(out) < n:  # tiny scenes, or we ran out of groups
        out.append(groups[len(out) % len(groups)][0])
    return out[:n]


def _n_objects(rng: np.random.Generator, tier: Tier) -> int:
    return int(rng.integers(3, 5)) if tier == "clean" else int(rng.integers(7, 10))


def _place_occluder(rng: np.random.Generator, target: Body, color: str,
                    cfg: RenderConfig, tries: int = 60) -> Body | None:
    """Build a cylinder that actually hides `target` from the camera.

    Intuition first: the occluder must stand on the camera-to-target ray *and*
    be tall enough to reach the line of sight where it stands. Those two pull
    against each other — the closer to the camera, the higher the sight line,
    so the taller the occluder has to be. Guessing a position and hoping fails
    almost always (the first draft of this function did exactly that).

    So solve it. With eye `E` and target-top `T`, a point at ray parameter `t`
    sees the sight line at height `E.z - t*(E.z - T.z)`. Requiring that to fall
    below the occluder's top gives a lower bound on `t`; keeping the occluder
    from colliding with the target gives an upper bound. Sample inside the
    window, or resample the height if the window is empty.

    The result is still checked with `visible_fraction`, because geometry that
    is right in principle can still be wrong at the edges of the frame.
    """
    E = np.asarray(cfg.eye, dtype=float)
    T = np.array([target.pos[0], target.pos[1], target.top_z])
    d_xy = float(np.linalg.norm(T[:2] - E[:2]))
    drop = E[2] - T[2]
    if drop <= 1e-6 or d_xy < 1e-6:
        return None

    for _ in range(tries):
        h = float(rng.uniform(0.130, 0.200))
        r = float(rng.uniform(0.026, 0.034))
        t_min = (E[2] - h + 0.015) / drop          # tall enough to block
        t_max = 1.0 - (r + target.radius + 0.030) / d_xy  # far enough not to touch
        if t_min >= t_max:
            continue
        t = float(rng.uniform(max(t_min, 0.30), t_max))
        xy = E[:2] + t * (T[:2] - E[:2])
        if abs(xy[0]) > PLACE_X or abs(xy[1]) > PLACE_Y:
            continue
        return Body("cyl_occ", "cylinder", color, np.array([xy[0], xy[1], 0.0]),
                    np.array([2 * r, 2 * r, h]))
    return None


# --------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------


def generate_episode(seed: int, task: TaskName | None = None, tier: Tier | None = None) -> Episode:
    """Build one episode. Deterministic in `seed`.

    Task and tier default to a deterministic function of the seed, so a seed
    range covers the grid evenly and the train/val/test split cannot drift.
    """
    rng = np.random.default_rng(seed)
    task = task or TASK_NAMES[seed % len(TASK_NAMES)]
    tier = tier or TIERS[(seed // len(TASK_NAMES)) % len(TIERS)]
    cfg = RenderConfig.for_tier(tier)

    for attempt in range(60):
        try:
            ep = _build(np.random.default_rng(seed * 1000 + attempt), seed, task, tier, cfg)
        except RuntimeError:
            continue
        if _verify(ep):
            return ep
    raise RuntimeError(f"could not generate a valid episode for seed={seed} task={task} tier={tier}")


def _build(rng: np.random.Generator, seed: int, task: TaskName, tier: Tier,
           cfg: RenderConfig) -> Episode:
    scene = Scene(seed=seed, gripper=Gripper(pos=np.array([0.0, -0.20, 0.24])))
    builder = {
        "pick_place": _build_pick_place,
        "stack": _build_stack,
        "sort": _build_sort,
        "occluded_search": _build_occluded_search,
        "relational": _build_relational,
    }[task]
    instruction, goal, meta = builder(rng, scene, tier, cfg)
    n_sub = 2 * len(_goal_terms(goal)) + (2 if meta.get("occluder") else 0)
    meta["n_oracle_subgoals"] = n_sub
    return Episode(seed=seed, task=task, tier=tier, instruction=instruction, goal=goal,
                   scene=scene, render_cfg=cfg, max_steps=_step_budget(n_sub), meta=meta)


# A pick or place skill costs about 25 motor steps: lift, traverse, descend,
# act, retreat. The budget is that cost times the number of subgoals the task
# actually requires, times slack for the agent's mistakes and replanning.
# Deriving it this way — rather than hand-picking a number per task — is what
# stops the step limit from silently becoming the thing being measured.
STEPS_PER_SUBGOAL = 28
BUDGET_SLACK = 2.2


def _step_budget(n_subgoals: int) -> int:
    return int(np.ceil(STEPS_PER_SUBGOAL * max(1, n_subgoals) * BUDGET_SLACK))


def _goal_terms(goal: Goal) -> tuple:
    return goal.goals if isinstance(goal, AllOf) else (goal,)


def _fill_distractors(rng, scene: Scene, tier: Tier, used_colors: list[str], n_total: int) -> None:
    """Top the scene up to `n_total` movable objects with distractors."""
    need = max(0, n_total - len(scene.objects))
    colors = _pick_colors(rng, need + len(used_colors), tier)
    colors = [c for c in colors if c not in used_colors][:need]
    while len(colors) < need:
        colors.append(_pick_colors(rng, 1, tier)[0])
    for i, color in enumerate(colors):
        xy = _sample_xy(rng, scene)
        if rng.random() < 0.35:
            scene.bodies.append(_cylinder(rng, f"cyl_d{i}", color, xy, tall=rng.random() < 0.3))
        else:
            scene.bodies.append(_cube(rng, f"cube_d{i}", color, xy))


def _build_pick_place(rng, scene: Scene, tier: Tier, cfg: RenderConfig):
    colors = _pick_colors(rng, 3, tier)
    tray_color = colors[2]
    scene.bodies.append(_tray("tray_1", tray_color, _sample_xy(rng, scene, 0.13)))

    target = _cube(rng, "cube_1", colors[0], _sample_xy(rng, scene))
    scene.bodies.append(target)
    _fill_distractors(rng, scene, tier, [colors[0], tray_color], _n_objects(rng, tier))

    instruction = f"Put the {target.color} cube in the {tray_color} tray."
    return (instruction, InTray("cube_1", "tray_1"),
            {"target": "cube_1", "receptacle": "tray_1",
             "goal_spec": [_spec((target.color, "cube"), "place_in",
                                 (tray_color, "tray"))]})


def _build_stack(rng, scene: Scene, tier: Tier, cfg: RenderConfig):
    colors = _pick_colors(rng, 2, tier)
    top = _cube(rng, "cube_top", colors[0], _sample_xy(rng, scene), size=0.040)
    bottom = _cube(rng, "cube_bot", colors[1], _sample_xy(rng, scene), size=0.052)
    scene.bodies += [top, bottom]
    _fill_distractors(rng, scene, tier, list(colors), _n_objects(rng, tier))

    instruction = f"Stack the {top.color} cube on top of the {bottom.color} cube."
    return (instruction, StackedOn("cube_top", "cube_bot"),
            {"target": "cube_top", "receptacle": "cube_bot",
             "goal_spec": [_spec((top.color, "cube"), "place_on",
                                 (bottom.color, "cube"))]})


def _build_sort(rng, scene: Scene, tier: Tier, cfg: RenderConfig):
    colors = _pick_colors(rng, 4, tier)
    ca, cb = colors[0], colors[1]
    left = _tray("tray_left", colors[2], np.array([-0.20, rng.uniform(0.02, 0.14)]))
    right = _tray("tray_right", colors[3], np.array([0.20, rng.uniform(0.02, 0.14)]))
    scene.bodies += [left, right]

    goals, ids_a, ids_b = [], [], []
    n_each = 2
    for i in range(n_each):
        b = _cube(rng, f"cube_a{i}", ca, _sample_xy(rng, scene, region=(-0.24, 0.24, -0.19, -0.02)))
        scene.bodies.append(b)
        goals.append(InTray(b.id, "tray_left"))
        ids_a.append(b.id)
    for i in range(n_each):
        b = _cube(rng, f"cube_b{i}", cb, _sample_xy(rng, scene, region=(-0.24, 0.24, -0.19, -0.02)))
        scene.bodies.append(b)
        goals.append(InTray(b.id, "tray_right"))
        ids_b.append(b.id)

    if tier != "clean":
        _fill_distractors(rng, scene, tier, [ca, cb], _n_objects(rng, tier))

    instruction = (
        f"Put all {ca} cubes in the {left.color} tray on the left, "
        f"and all {cb} cubes in the {right.color} tray on the right."
    )
    return (instruction, AllOf(tuple(goals)),
            {"targets_a": ids_a, "targets_b": ids_b, "n_goals": len(goals),
             "goal_spec": [
                 _spec((ca, "cube"), "place_in", (left.color, "tray"), quantifier="all"),
                 _spec((cb, "cube"), "place_in", (right.color, "tray"), quantifier="all"),
             ]})


def _build_occluded_search(rng, scene: Scene, tier: Tier, cfg: RenderConfig):
    """The target begins hidden. The agent must notice it is missing, move the
    occluder, re-perceive, and only then can it plan the pick."""
    colors = _pick_colors(rng, 4, tier)

    # Target first, toward the back, so there is room for an occluder in front.
    target_xy = np.array([rng.uniform(-0.16, 0.16), rng.uniform(0.10, 0.18)])
    target = _cube(rng, "cube_1", colors[0], target_xy, size=0.042)
    scene.bodies.append(target)

    occluder = _place_occluder(rng, target, colors[1], cfg)
    if occluder is None:
        raise RuntimeError("no valid occluder placement")
    scene.bodies.append(occluder)

    # Tray last among the fixtures, so it cannot land under the occluder.
    scene.bodies.append(_tray("tray_1", colors[3],
                              _sample_xy(rng, scene, clearance=0.13,
                                         region=(0.12, 0.24, -0.17, -0.02),
                                         avoid_trays=False)))

    _fill_distractors(rng, scene, tier, [colors[0], colors[1], colors[3]], _n_objects(rng, tier))

    instruction = f"Put the {target.color} cube in the {scene.get('tray_1').color} tray."
    return (instruction, InTray("cube_1", "tray_1"),
            {"target": "cube_1", "receptacle": "tray_1", "occluder": "cyl_occ",
             "requires_occlusion": True,
             "goal_spec": [_spec((target.color, "cube"), "place_in",
                                 (scene.get("tray_1").color, "tray"))]})


def _build_relational(rng, scene: Scene, tier: Tier, cfg: RenderConfig):
    """"The cube to the left of the tall cylinder." Uniqueness is enforced by
    construction and re-checked in `_verify`."""
    colors = _pick_colors(rng, 4, tier)
    scene.bodies.append(_tray("tray_1", colors[3], np.array([rng.uniform(0.16, 0.24), rng.uniform(0.04, 0.15)])))

    anchor_x = float(rng.uniform(-0.06, 0.06))
    anchor = _cylinder(rng, "cyl_anchor", colors[1],
                       np.array([anchor_x, rng.uniform(-0.02, 0.12)]), tall=True)
    scene.bodies.append(anchor)

    target = _cube(rng, "cube_1", colors[0],
                   np.array([rng.uniform(-0.25, anchor_x - 0.09), rng.uniform(-0.16, 0.14)]))
    scene.bodies.append(target)

    # Every other cube must sit to the right of the anchor, or "left of" is
    # ambiguous and the task is unfair rather than hard.
    n_extra = _n_objects(rng, tier) - 2
    extra_colors = _pick_colors(rng, max(1, n_extra), tier)
    for i in range(max(0, n_extra)):
        xy = _sample_xy(rng, scene, region=(anchor_x + 0.09, 0.26, -PLACE_Y, PLACE_Y))
        scene.bodies.append(_cube(rng, f"cube_d{i}", extra_colors[i % len(extra_colors)], xy))

    instruction = (
        f"Pick up the cube to the left of the tall {anchor.color} cylinder "
        f"and put it in the {scene.get('tray_1').color} tray."
    )
    return (instruction, InTray("cube_1", "tray_1"),
            {"target": "cube_1", "receptacle": "tray_1", "anchor": "cyl_anchor",
             "relation": "left_of",
             # The target's colour is deliberately *not* given: resolving
             # "the cube left of the tall cylinder" is the instruction
             # understanding this task exists to test, so the planning ceiling
             # gets the relation and must apply it to the percept itself.
             "goal_spec": [_spec((None, "cube"), "place_in",
                                 (scene.get("tray_1").color, "tray"),
                                 relation={"kind": "left_of",
                                           "anchor": {"shape": "cylinder",
                                                      "tallest": True}})]})


# --------------------------------------------------------------------------
# Verification — a tier must mean what it claims
# --------------------------------------------------------------------------


def _verify(ep: Episode) -> bool:
    """Reject episodes that do not have the properties their tier promises."""
    scene, meta = ep.scene, ep.meta

    if ep.goal.satisfied(scene):
        return False  # already solved: measures nothing

    # No object may start inside a tray. Partially satisfied starts make the
    # success rate depend on the generator's luck rather than the agent.
    for b in scene.objects:
        if any(scene.inside_tray(b.id, t.id) for t in scene.trays):
            return False

    target = meta.get("target")

    if meta.get("requires_occlusion"):
        # The whole point of the task: the target must actually be hidden.
        if visible_fraction(scene, target, ep.render_cfg) > 0.05:
            return False
        # ...and must become visible once the occluder is taken away, or the
        # task is unsolvable rather than hard.
        without = scene.copy()
        without.bodies = [b for b in without.bodies if b.id != meta["occluder"]]
        if visible_fraction(without, target, ep.render_cfg) < 0.5:
            return False
    else:
        # Every object the goal names must be visible enough to be found.
        for gid in _goal_body_ids(ep.goal):
            if visible_fraction(scene, gid, ep.render_cfg) < OCCLUSION_THRESHOLD:
                return False

    if meta.get("relation") == "left_of":
        anchor = scene.get(meta["anchor"])
        left_cubes = [b for b in scene.objects
                      if b.kind == "cube" and b.pos[0] < anchor.pos[0] - 0.02]
        if len(left_cubes) != 1 or left_cubes[0].id != target:
            return False

    # Reachability: everything the goal touches must be inside the workspace.
    for gid in _goal_body_ids(ep.goal):
        b = scene.get(gid)
        if abs(b.pos[0]) > PLACE_X + 0.02 or abs(b.pos[1]) > PLACE_Y + 0.02:
            return False
    return True


def _goal_body_ids(goal: Goal) -> list[str]:
    if isinstance(goal, InTray):
        return [goal.body_id, goal.tray_id]
    if isinstance(goal, StackedOn):
        return [goal.top_id, goal.bottom_id]
    out: list[str] = []
    for g in goal.goals:
        out += _goal_body_ids(g)
    return list(dict.fromkeys(out))


# --------------------------------------------------------------------------
# Splits — fixed in code so they cannot drift
# --------------------------------------------------------------------------

SPLITS = {
    "train": range(0, 1000),
    "val": range(1000, 1200),
    "test": range(2000, 2020),
    "test100": range(2000, 2100),
}


def split_seeds(split: str, n: int | None = None) -> list[int]:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {sorted(SPLITS)}")
    seeds = list(SPLITS[split])
    return seeds[:n] if n else seeds
