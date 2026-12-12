"""Text embeddings for the estimator, semantic cache and retrieval.

Default: sentence-transformers all-MiniLM-L6-v2 (fast on CPU). If it isn't installed,
or NEUROROUTE_EMBEDDER=hash, a dependency-free hashing embedder is used instead
(works offline and in tests; weaker on paraphrases).
"""
from __future__ import annotations

import hashlib
import os
import re
from functools import lru_cache

import numpy as np

_WORD = re.compile(r"[a-z0-9]+")
STOP = set("""a an the is are was were be been being am do does did doing have has had i me my we our you your
he she it its they them their this that these those what which who whom whose when where why how and or but if
of to in on at by for with from as about into than then so too very can could would should will shall may might
must there here not no yes any some all each just also only own same other such up down out over under again
further once please hi hello get got""".split())


class HashEmbedder:
    name = "hash-512"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        t = text.lower()
        words = [w for w in _WORD.findall(t) if w not in STOP] or _WORD.findall(t)
        feats = [f"w:{w}" for w in words]
        feats += [f"b:{a}_{b}" for a, b in zip(words, words[1:])]
        for w in words:
            padded = f"#{w}#"
            feats += [f"c:{padded[i:i + 4]}" for i in range(max(len(padded) - 3, 1))]
        return feats

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for f in self._features(text):
                h = int(hashlib.md5(f.encode(), usedforsecurity=False).hexdigest()[:8], 16)  # feature hashing, not security
                weight = 1.0 if f.startswith("c:") else 2.0
                out[row, h % self.dim] += weight if (h >> 31) & 1 else -weight
            norm = np.linalg.norm(out[row])
            if norm > 0:
                out[row] /= norm
        return out


class MiniLMEmbedder:
    name = "all-MiniLM-L6-v2"

    def __init__(self):
        from sentence_transformers import SentenceTransformer  # noqa: WPS433
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


@lru_cache(maxsize=1)
def get_embedder():
    choice = os.getenv("NEUROROUTE_EMBEDDER", "auto").lower()
    if choice in ("auto", "minilm"):
        try:
            return MiniLMEmbedder()
        except Exception:  # not installed / no network for the first download
            if choice == "minilm":
                raise
    return HashEmbedder()


def cosine_top_k(query: np.ndarray, matrix: np.ndarray, k: int) -> list[tuple[int, float]]:
    if matrix.size == 0:
        return []
    sims = matrix @ query
    k = min(k, len(sims))
    idx = np.argpartition(-sims, k - 1)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return [(int(i), float(sims[i])) for i in idx]
