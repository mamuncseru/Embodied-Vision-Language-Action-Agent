"""`CallLedger` — the single source of truth for compute spent.

Every VLM and LLM call in the project is charged here. Nothing else is allowed
to count: a component that reports its own cost will, sooner or later, forget
to count a retry, and the comparison it appears in becomes flattery.

Cost is tracked per *purpose* ("perceive", "plan", "replan") as well as in
total, because the headline question in Phase 6 — is replanning worth what it
costs? — is answerable only if the replanning calls are separable from the
first-pass ones.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class CallRecord:
    purpose: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    images: int = 0
    seconds: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class CallLedger:
    """Accumulates every model call made during a run."""

    records: list[CallRecord] = field(default_factory=list)

    def charge(self, purpose: str, model: str, prompt_tokens: int,
               completion_tokens: int, images: int = 0, seconds: float = 0.0) -> None:
        self.records.append(CallRecord(purpose, model, int(prompt_tokens),
                                       int(completion_tokens), int(images), float(seconds)))

    @property
    def n_calls(self) -> int:
        return len(self.records)

    @property
    def total_tokens(self) -> int:
        return sum(r.total_tokens for r in self.records)

    @property
    def seconds(self) -> float:
        return sum(r.seconds for r in self.records)

    def by_purpose(self) -> dict[str, dict]:
        out: dict[str, dict] = defaultdict(
            lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                     "images": 0, "seconds": 0.0}
        )
        for r in self.records:
            e = out[r.purpose]
            e["calls"] += 1
            e["prompt_tokens"] += r.prompt_tokens
            e["completion_tokens"] += r.completion_tokens
            e["images"] += r.images
            e["seconds"] += r.seconds
        return dict(out)

    def reset(self) -> None:
        self.records.clear()

    def to_dict(self) -> dict:
        return {
            "n_calls": self.n_calls,
            "total_tokens": self.total_tokens,
            "seconds": round(self.seconds, 2),
            "by_purpose": {
                k: {**v, "seconds": round(v["seconds"], 2)}
                for k, v in self.by_purpose().items()
            },
        }
