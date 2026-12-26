# Adding a perception or planner arm

Because the system is split cleanly at `Percept` and `Subgoal`, adding a new
perception or planner arm requires implementing one small interface and
registering it in `src/evla/cli.py`.

## Adding a perception arm

Implement the `Perception` protocol (`src/evla/perception/base.py`):

```python
from PIL import Image
from evla.perception.base import DetectedObject, Percept

class MyPerception:
    name = "my_perception"

    def perceive(self, frame: Image.Image, instruction: str = "") -> Percept:
        objects: list[DetectedObject] = []
        # ... populate DetectedObject(id, color, shape, xy, top_z, base_z, bbox)
        return Percept(objects=objects, source=self.name, frame_size=frame.size)
```

Then:

1. Place the module under `src/evla/perception/`.
2. Add its relative path (e.g. `"perception/my_perception.py"`) to `RESTRICTED`
   in `tests/test_contracts.py` so the AST check guarantees it never imports
   `evla.sim.scene` or `evla.sim.tasks`.
3. Register a factory branch in `make_perception_factory()` in `src/evla/cli.py`
   and add its key to `PERCEPTIONS`.

If your arm uses `Camera` or `bbox_to_table_xy`, import them from
`evla.sim.render` — camera calibration is public geometry, not ground truth.

## Adding a planner arm

Implement `plan()` returning `(list[Subgoal], raw_transcript: str)`:

```python
from evla.control.skills import Subgoal
from evla.perception.base import Percept
from evla.planner.base import compile_plan

class MyPlanner:
    name = "my_planner"

    def plan(self, percept: Percept, instruction: str,
             proprioception: str = "",
             failure_reason: str | None = None) -> tuple[list[Subgoal], str]:
        steps = [
            # {"action": "pick", "object": "obj_0"},
            # {"action": "place_in", "object": "obj_0", "receptacle": "obj_1", "slot": 0},
        ]
        return compile_plan(steps, percept), "my_planner"
```

Then:

1. Place the module under `src/evla/planner/`.
2. Add its relative path to `RESTRICTED` in `tests/test_contracts.py`.
3. Register a factory branch in `make_planner_factory()` in `src/evla/cli.py`
   and add its key to `PLANNERS`.
4. Run `pytest` to verify the perception contract and all 85+ tests pass.

## Why factories matter

`attribute_episode()` calls your perception and planner factories freshly for
runs A, B, and C. Keep any per-episode state (such as RNGs or memory of
already-moved objects) on the instance created inside the factory, never on
module globals.
