"""The LLM planner: instruction + percept -> a sequence of subgoals.

The model is given the scene as text — the object list the vision system
produced — and asked which objects to move where. It never receives the frame,
and it never receives ground truth. It works entirely from perception's belief,
which is what makes "the plan was right but the world was not as described" a
distinguishable outcome.

Two design decisions worth naming:

**Symbols, not coordinates.** The model refers to objects by their percept ids
and never emits positions (except `place_at`, which names empty table). Asking
a language model to do metric geometry is asking for its weakest skill, and
worse, it would let a lucky planner paper over a perception error, blurring the
attribution the project exists to make.

**Failures are fed back.** A replan whose prompt is identical to the original
produces an identical plan and fails identically, spending tokens for nothing.
The observed failure — "the gripper closed on empty space" — goes into the next
prompt. Whether that actually improves anything is measured in Phase 6 against
a no-replan ablation, not assumed here.
"""

from __future__ import annotations

from evla.control.skills import Subgoal
from evla.perception.base import Percept
from evla.planner.base import (
    PlanError, check_plan_shape, compile_plan, extract_json_object,
)

SYSTEM_PROMPT = (
    "You are the task planner for a robot arm working at a tabletop. "
    "You are given a list of objects that a camera and vision system have "
    "detected, and a task. You output a plan as JSON. You are precise and you "
    "never refer to objects that are not in the detected list."
)

# The occlusion hint. It tells the planner what to *do* about a missing object
# without telling it that anything is missing, or which object to move -- that
# inference is still the planner's job. It is a prompt variant (see
# `LLMPlanner(occlusion_hint=...)`) so Phase 6 can ablate it and report how much
# of the occluded-search performance it is responsible for.
OCCLUSION_HINT = """
- If the task names an object that is NOT in the detected list, it is probably hidden behind a tall object. Move a tall object out of the way with place_at, and the object behind it will become visible. Do not invent an id for something you cannot see."""

PROMPT = """TASK: {instruction}

OBJECTS DETECTED ON THE TABLE:
{scene}

ROBOT: {proprioception}

Coordinates are in centimetres. x is left(-) to right(+), y is near(-) to far(+).
The reachable table area is x from -26 to +26 and y from -19 to +19.
{failure}
Reply with ONLY a JSON object of this form:
{{"plan": [ {{"action": ..., ...}}, ... ]}}

Available actions:
  {{"action": "pick", "object": "<id>"}}
      Pick up a detected object.
  {{"action": "place_in", "object": "<id>", "receptacle": "<tray id>", "slot": 0}}
      Put the held object inside a tray. Use slot 0 for the first object you
      put in that tray and slot 1 for the second, so they do not stack.
  {{"action": "place_on", "object": "<id>", "receptacle": "<id>"}}
      Stack the held object on top of another object.
  {{"action": "place_at", "object": "<id>", "x_cm": <number>, "y_cm": <number>}}
      Put the held object down on an empty patch of table.

Rules:
- Every pick must be followed immediately by one place for that same object.
- The gripper holds one object at a time.
- Only use ids that appear in the detected list above.{hint}

Think about which detected object the task refers to, then output the JSON."""

FAILURE_BLOCK = """
YOUR PREVIOUS ATTEMPT FAILED: {reason}
The scene above is a fresh look after that failure. Plan again, taking the
failure into account -- if an object was not where you expected, consider that
you may have selected the wrong object.
"""


class LLMPlanner:
    """Plans by prompting a text model over the percept."""

    def __init__(self, backend, occlusion_hint: bool = True, max_tokens: int = 640,
                 name: str | None = None, max_parse_retries: int = 1):
        self.backend = backend
        self.occlusion_hint = occlusion_hint
        self.max_tokens = max_tokens
        self.max_parse_retries = max_parse_retries
        self.name = name or "llm"

    def build_prompt(self, percept: Percept, instruction: str,
                     proprioception: str, failure_reason: str | None) -> str:
        failure = FAILURE_BLOCK.format(reason=failure_reason) if failure_reason else ""
        return PROMPT.format(
            instruction=instruction,
            scene=percept.to_prompt(),
            proprioception=proprioception or "gripper empty",
            failure=failure,
            hint=OCCLUSION_HINT if self.occlusion_hint else "",
        )

    def plan(self, percept: Percept, instruction: str, proprioception: str = "",
             failure_reason: str | None = None) -> tuple[list[Subgoal], str]:
        prompt = self.build_prompt(percept, instruction, proprioception, failure_reason)
        purpose = "replan" if failure_reason else "plan"

        transcript: list[str] = []
        error: str | None = None
        for attempt in range(self.max_parse_retries + 1):
            ask = prompt if error is None else (
                f"{prompt}\n\nYour previous reply could not be used: {error}\n"
                "Reply with ONLY the JSON object."
            )
            raw = self.backend.complete(SYSTEM_PROMPT, ask, purpose=purpose,
                                        max_tokens=self.max_tokens)
            transcript.append(raw)

            parsed, _ = extract_json_object(raw)
            steps = parsed.get("plan") if isinstance(parsed, dict) else parsed
            if steps is None:
                error = "no JSON plan found in the reply"
                continue
            try:
                subgoals = compile_plan(steps, percept)
                check_plan_shape(subgoals)
                return subgoals, "\n---\n".join(transcript)
            except PlanError as exc:
                error = str(exc)

        # Out of retries. Returning an empty plan lets the runner record this
        # as a planning failure and move on, rather than crashing the episode.
        return [], "\n---\n".join(transcript + [f"UNUSABLE: {error}"])
