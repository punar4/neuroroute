"""Record/replay wrapper: identical calls are answered from disk.

Used by the eval so baselines run once and re-running the router after a code change
costs no new API calls (and no free-tier quota). All wrappers that point at the same file
share one in-memory store and one writer, so concurrent runs never interleave lines.
"""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .base import ChatResult


class _Store:
    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, dict[str, Any]] = {}
        self.lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:   # a half-written last line from a crash
                        continue
                    self.data[rec["key"]] = rec["result"]

    def put(self, key: str, result: dict[str, Any]) -> None:
        with self.lock:
            self.data[key] = result
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "result": result}) + "\n")


_STORES: dict[str, _Store] = {}
_STORES_LOCK = threading.Lock()


def _store_for(path: Path) -> _Store:
    key = str(Path(path).resolve())
    with _STORES_LOCK:
        if key not in _STORES:
            _STORES[key] = _Store(Path(path))
        return _STORES[key]


class RecordingProvider:
    def __init__(self, inner, path: Path):
        self.inner = inner
        self.store = _store_for(Path(path))
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key(payload: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()

    async def _cached(self, payload: dict[str, Any], call) -> ChatResult:
        key = self._key(payload)
        if key in self.store.data:
            self.hits += 1
            return ChatResult(**self.store.data[key])
        self.misses += 1
        result: ChatResult = await call()
        self.store.put(key, asdict(result))
        return result

    async def chat(self, model, messages, **kw) -> ChatResult:
        payload = {"m": model, "msgs": messages, **kw}
        return await self._cached(payload, lambda: self.inner.chat(model, messages, **kw))

    async def transcribe(self, model, audio, filename) -> ChatResult:
        payload = {"m": model, "audio": hashlib.sha256(audio).hexdigest()}
        return await self._cached(payload, lambda: self.inner.transcribe(model, audio, filename))
