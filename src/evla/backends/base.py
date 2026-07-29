"""Model backends behind one interface.

Two methods, because the project deliberately keeps the eyes and the brain
separate: `complete_vision` for parsing a frame, `complete` for planning over
the parsed result. A monolithic VLM-as-VLA agent — which uses `complete_vision`
for both — is run as an ablation in Phase 6, not as the headline.

Every implementation charges the shared `CallLedger`. Backends are constructed
lazily by name so that importing this package needs neither torch nor a GPU;
the mock backend and the whole test suite run on a laptop with no network.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from PIL import Image

from evla.ledger import CallLedger


@runtime_checkable
class Backend(Protocol):
    name: str
    ledger: CallLedger

    def complete(self, system: str, prompt: str, purpose: str = "",
                 max_tokens: int = 512) -> str:
        ...

    def complete_vision(self, system: str, prompt: str, images: list[Image.Image],
                        purpose: str = "", max_tokens: int = 1024) -> str:
        ...


def build_backend(kind: str, ledger: CallLedger | None = None, **kwargs) -> Backend:
    """Construct a backend by name.

    Imports are deferred so that `kind="mock"` never pulls in torch.
    """
    ledger = ledger if ledger is not None else CallLedger()
    if kind == "mock":
        from evla.backends.mock import MockBackend
        return MockBackend(ledger=ledger, **kwargs)
    if kind == "hf":
        from evla.backends.hf import HFBackend
        return HFBackend(ledger=ledger, **kwargs)
    if kind == "anthropic":
        from evla.backends.anthropic_backend import AnthropicBackend
        return AnthropicBackend(ledger=ledger, **kwargs)
    raise ValueError(f"unknown backend {kind!r}; expected mock, hf, or anthropic")
