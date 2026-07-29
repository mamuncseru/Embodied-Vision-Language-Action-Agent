"""A deterministic, offline backend.

Its job is to let the entire test suite — runner, replanning loop, attribution
engine — execute with no GPU, no network, and no model weights, in seconds
rather than hours. Everything structural about the system can then be tested
for correctness separately from whether a particular model is any good at the
task, which are different questions that are easy to accidentally conflate.

The mock does not pretend to see. `complete_vision` returns an empty detection
list, because a backend has no access to the scene and inventing plausible
objects would be fabrication. Tests that need imperfect-but-realistic
perception use `evla.perception.noisy.NoisyPerception`, which degrades ground
truth by a *measured* error model and is honest about being a simulation of a
vision system rather than one.
"""

from __future__ import annotations

import hashlib
import json

from PIL import Image

from evla.ledger import CallLedger


def _tokens(text: str) -> int:
    """Rough token count. Good enough for accounting in offline tests."""
    return max(1, len(text) // 4)


class MockBackend:
    """Canned responses, keyed deterministically by prompt content."""

    name = "mock"

    def __init__(self, ledger: CallLedger | None = None,
                 responses: dict[str, str] | None = None,
                 default_text: str = "[]"):
        self.ledger = ledger if ledger is not None else CallLedger()
        self.responses = responses or {}
        self.default_text = default_text
        self.calls: list[dict] = []

    def _lookup(self, prompt: str, purpose: str) -> str:
        if purpose in self.responses:
            return self.responses[purpose]
        for key, value in self.responses.items():
            if key in prompt:
                return value
        return self.default_text

    def _digest(self, prompt: str) -> str:
        return hashlib.sha256(prompt.encode()).hexdigest()[:8]

    def complete(self, system: str, prompt: str, purpose: str = "",
                 max_tokens: int = 512) -> str:
        reply = self._lookup(prompt, purpose)
        self.calls.append({"purpose": purpose, "digest": self._digest(prompt),
                           "images": 0})
        self.ledger.charge(purpose or "text", self.name,
                           _tokens(system) + _tokens(prompt), _tokens(reply))
        return reply

    def complete_vision(self, system: str, prompt: str, images: list[Image.Image],
                        purpose: str = "", max_tokens: int = 1024) -> str:
        reply = self._lookup(prompt, purpose) if self.responses else json.dumps([])
        self.calls.append({"purpose": purpose, "digest": self._digest(prompt),
                           "images": len(images)})
        self.ledger.charge(purpose or "vision", self.name,
                           _tokens(system) + _tokens(prompt), _tokens(reply),
                           images=len(images))
        return reply
