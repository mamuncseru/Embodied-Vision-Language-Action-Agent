"""Phase 0 tests: the simulator must be deterministic, honest, and solvable.

The solvability test is the important one. Every number this project will
report is a comparison against what a perfect agent could do, so if a
ground-truth oracle cannot close an episode, a success rate below 100% tells us
nothing about the agent — it might just be measuring a broken environment.
"""

from __future__ import annotations

import numpy as np
import pytest

from evla.sim.render import RenderConfig, render, visible_fraction
from evla.sim.scene import GRASP_TOL, Body, Gripper, Scene
from evla.sim.tabletop import Action, TabletopEnv
from evla.sim.tasks import TASK_NAMES, TIERS, generate_episode, split_seeds


# -- determinism ---------------------------------------------------------


def test_episode_generation_is_deterministic():
    a, b = generate_episode(2000), generate_episode(2000)
    assert a.instruction == b.instruction
    assert a.goal.to_dict() == b.goal.to_dict()
    for x, y in zip(a.scene.bodies, b.scene.bodies):
        assert x.id == y.id and x.color == y.color
        np.testing.assert_allclose(x.pos, y.pos)


def test_rendering_is_deterministic():
    ep = generate_episode(2000)
    f1 = np.asarray(render(ep.scene, ep.render_cfg, np.random.default_rng(0)))
    f2 = np.asarray(render(ep.scene, ep.render_cfg, np.random.default_rng(0)))
    np.testing.assert_array_equal(f1, f2)


def test_all_splits_generate():
    for split in ("test", "val"):
        for seed in split_seeds(split, 40):
            ep = generate_episode(seed)
            assert len(ep.scene) >= 3
            assert not ep.goal.satisfied(ep.scene), f"seed {seed} starts solved"


@pytest.mark.parametrize("task", TASK_NAMES)
@pytest.mark.parametrize("tier", TIERS)
def test_every_task_tier_combination_generates(task, tier):
    ep = generate_episode(3000, task=task, tier=tier)
    assert ep.task == task and ep.tier == tier
    assert ep.instruction.strip()


# -- the tiers must mean what they claim ---------------------------------


def test_occluded_search_target_is_actually_hidden():
    for seed in range(0, 240):
        ep = generate_episode(seed, task="occluded_search")
        vf = visible_fraction(ep.scene, ep.meta["target"], ep.render_cfg)
        assert vf <= 0.05, f"seed {seed}: target {vf:.2f} visible, expected hidden"


def test_removing_the_occluder_reveals_the_target():
    ep = generate_episode(7, task="occluded_search")
    without = ep.scene.copy()
    without.bodies = [b for b in without.bodies if b.id != ep.meta["occluder"]]
    assert visible_fraction(without, ep.meta["target"], ep.render_cfg) >= 0.5


def test_relational_target_is_unique():
    for seed in range(0, 120):
        ep = generate_episode(seed, task="relational")
        anchor = ep.scene.get(ep.meta["anchor"])
        left = [b for b in ep.scene.objects
                if b.kind == "cube" and b.pos[0] < anchor.pos[0] - 0.02]
        assert [b.id for b in left] == [ep.meta["target"]]


def test_no_object_starts_inside_a_tray():
    for seed in split_seeds("test"):
        ep = generate_episode(seed)
        for b in ep.scene.objects:
            for t in ep.scene.trays:
                assert not ep.scene.inside_tray(b.id, t.id)


# -- grasp tolerance is the mechanism that converts error into failure ----


def _one_cube_episode(gripper_x: float):
    """A minimal two-body world, for testing grasp mechanics in isolation."""
    from evla.sim.render import RenderConfig
    from evla.sim.tasks import Episode, InTray

    scene = Scene(seed=0, gripper=Gripper(pos=np.array([gripper_x, 0.0, 0.02])))
    scene.bodies = [
        Body("c", "cube", "red", np.array([0.0, 0.0, 0.0]), np.array([0.04, 0.04, 0.04])),
        Body("t", "tray", "blue", np.array([0.22, 0.0, 0.0]),
             np.array([0.15, 0.11, 0.03]), movable=False),
    ]
    return Episode(seed=0, task="pick_place", tier="clean", instruction="test",
                   goal=InTray("c", "t"), scene=scene,
                   render_cfg=RenderConfig.for_tier("clean"), max_steps=50)


def test_grasp_succeeds_within_tolerance_and_fails_outside():
    """The tolerance is the mechanism that turns a localisation error into a
    task failure, so its boundary behaviour is worth pinning down."""
    def attempt(offset: float) -> str:
        env = TabletopEnv(_one_cube_episode(offset))
        env.reset()
        return env.step(Action.grasp()).event

    assert attempt(GRASP_TOL * 0.5) == "ok", "should grasp well within tolerance"
    assert attempt(GRASP_TOL * 2.0) == "grasp_missed", "should miss well outside tolerance"


def test_grasping_recentres_the_object_in_the_gripper():
    """A grasp inside tolerance absorbs the residual error — which is why only
    errors *larger* than the tolerance turn into failures."""
    env = TabletopEnv(_one_cube_episode(GRASP_TOL * 0.5))
    env.reset()
    env.step(Action.grasp())
    held = env.scene.get("c")
    np.testing.assert_allclose(held.pos[:2], env.scene.gripper.pos[:2], atol=1e-9)


def test_missed_grasp_is_reported_as_such():
    ep = generate_episode(2000)
    env = TabletopEnv(ep)
    env.reset()
    env.scene.gripper.pos = np.array([0.34, -0.24, 0.01])
    assert env.step(Action.grasp()).event == "grasp_missed"


def test_move_is_clamped_to_step_limit():
    ep = generate_episode(2000)
    env = TabletopEnv(ep)
    env.reset()
    start = env.scene.gripper.pos.copy()
    env.step(Action.move_xy(10.0, 0.0))
    assert np.linalg.norm(env.scene.gripper.pos[:2] - start[:2]) <= 0.041


# -- solvability: the environment must admit a winning policy ------------


def _oracle_rollout(ep) -> tuple[bool, int]:
    """Drive the episode using ground truth. Not an agent — a solvability probe."""
    from evla.control.skills import run_subgoal
    from evla.planner.oracle_probe import oracle_subgoals

    env = TabletopEnv(ep)
    env.reset()
    for sub in oracle_subgoals(ep):
        status, _, _ = run_subgoal(env, sub)
        if status == "stalled" or env.terminated:
            break
    return env.success(), env.steps


@pytest.mark.parametrize("seed", list(split_seeds("test")))
def test_oracle_can_solve_every_test_episode(seed):
    ep = generate_episode(seed)
    ok, _ = _oracle_rollout(ep)
    assert ok, f"seed {seed} ({ep.task}/{ep.tier}) is unsolvable"


@pytest.mark.parametrize("seed", list(split_seeds("test")))
def test_step_budget_leaves_room_for_the_agent(seed):
    """The oracle should finish well inside the budget.

    If a perfect agent only just fits, the step limit — not perception or
    planning — becomes the thing the benchmark measures.
    """
    ep = generate_episode(seed)
    ok, used = _oracle_rollout(ep)
    assert ok and used < 0.6 * ep.max_steps, (
        f"seed {seed} ({ep.task}): oracle used {used}/{ep.max_steps} steps"
    )
