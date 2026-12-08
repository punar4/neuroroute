"""Provider interface: every backend returns a ChatResult."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ChatResult:
    text: str
    model: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    token_logprobs: list[float] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def mean_token_prob(self) -> float | None:
        """Geometric-mean probability of the generated tokens (None if not available)."""
        if not self.token_logprobs:
            return None
        return math.exp(sum(self.token_logprobs) / len(self.token_logprobs))


class ProviderError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class ChatProvider(Protocol):
    async def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 600,
        logprobs: bool = False,
        reasoning_effort: str | None = None,
    ) -> ChatResult: ...

    async def transcribe(self, model: str, audio: bytes, filename: str) -> ChatResult: ...
