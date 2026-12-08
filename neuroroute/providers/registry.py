"""Hands out the right provider client for each model spec (live, mock, or recorded)."""
from __future__ import annotations

import os
from pathlib import Path

from ..config import ModelSpec, Settings
from .mock import MockProvider
from .openai_compat import OpenAICompatProvider
from .recording import RecordingProvider


class ProviderRegistry:
    def __init__(self, settings: Settings, record_path: str | Path | None = None):
        self.settings = settings
        self._clients: dict[str, object] = {}
        record_path = record_path or os.getenv("NEUROROUTE_RECORD")
        self.record_path = Path(record_path) if record_path else None
        self._mock = None
        if settings.mode == "mock":
            tier_of = {s.id: s.tier for s in settings.tiers}
            for spec in settings.roles.values():
                tier_of.setdefault(spec.id, 2)
            self._mock = MockProvider(tier_of)

    def for_spec(self, spec: ModelSpec):
        if self._mock is not None:
            client = self._mock
        else:
            client = self._clients.get(spec.provider)
            if client is None:
                cfg = self.settings.providers[spec.provider]
                client = OpenAICompatProvider(
                    cfg["base_url"], self.settings.api_key(spec.provider),
                    timeout_s=float(self.settings.router.get("provider_timeout_s", 40)),
                )
                self._clients[spec.provider] = client
        if self.record_path is not None:
            key = f"rec::{id(client)}"
            if key not in self._clients:
                self._clients[key] = RecordingProvider(client, self.record_path)
            return self._clients[key]
        return client

    async def aclose(self) -> None:
        for c in self._clients.values():
            close = getattr(c, "aclose", None)
            if close:
                await close()
