"""Stage 2: semantic cache. A near-duplicate of a confidently answered query costs 0 model calls."""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass

import numpy as np

from .embeddings import cosine_top_k


_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def numbers_of(text: str) -> tuple[str, ...]:
    """Embeddings barely notice changed numbers ("12 x 12" vs "13 x 12"), so a cache hit
    also requires the exact same numbers in the same order."""
    return tuple(n.replace(",", "") for n in _NUM.findall(text))


@dataclass
class CacheEntry:
    query: str
    answer: str
    confidence: float
    tier: int | None


class SemanticCache:
    def __init__(self, similarity: float = 0.95, max_entries: int = 5000):
        self.similarity = similarity
        self.max_entries = max_entries
        self._vecs: list[np.ndarray] = []
        self._entries: list[CacheEntry] = []
        self._lock = threading.Lock()

    def lookup(self, vec: np.ndarray, query: str | None = None) -> tuple[CacheEntry, float] | None:
        with self._lock:
            if not self._vecs:
                return None
            hits = cosine_top_k(vec, np.stack(self._vecs), 3)
        for idx, sim in hits:
            if sim < self.similarity:
                break
            entry = self._entries[idx]
            if query is None or numbers_of(query) == numbers_of(entry.query):
                return entry, sim
        return None

    def add(self, vec: np.ndarray, entry: CacheEntry) -> None:
        with self._lock:
            if len(self._entries) >= self.max_entries:
                self._vecs.pop(0)
                self._entries.pop(0)
            self._vecs.append(vec)
            self._entries.append(entry)

    def remove(self, query: str) -> int:
        """Drop cached answers for this exact query (e.g. after a user marks it wrong)."""
        with self._lock:
            keep = [i for i, e in enumerate(self._entries) if e.query != query]
            removed = len(self._entries) - len(keep)
            self._entries = [self._entries[i] for i in keep]
            self._vecs = [self._vecs[i] for i in keep]
            return removed

    def __len__(self) -> int:
        return len(self._entries)
