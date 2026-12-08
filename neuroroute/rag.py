"""Knowledge base for retrieval nodes: markdown -> chunks -> embeddings -> top-k search."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import DATA_DIR
from .embeddings import cosine_top_k, get_embedder

# Similarity above which a query is treated as "about the knowledge base".
# The hashing embedder produces lower similarities than MiniLM, so it gets its own bar.
RELEVANCE_BAR = {"hash-512": 0.14, "all-MiniLM-L6-v2": 0.40}


@dataclass
class Chunk:
    id: int
    title: str
    text: str


def chunk_markdown(md: str, max_chars: int = 700) -> list[Chunk]:
    chunks: list[Chunk] = []
    sections = re.split(r"^##\s+", md, flags=re.M)
    for sec in sections:
        sec = sec.strip()
        if not sec or sec.startswith("# "):
            continue
        title, _, body = sec.partition("\n")
        paras = [p.strip() for p in body.split("\n\n") if p.strip()]
        buf = ""
        for p in paras:
            if buf and len(buf) + len(p) > max_chars:
                chunks.append(Chunk(len(chunks), title.strip(), buf.strip()))
                buf = ""
            buf += p + "\n\n"
        if buf.strip():
            chunks.append(Chunk(len(chunks), title.strip(), buf.strip()))
    return chunks


class KnowledgeBase:
    def __init__(self, path: Path | None = None):
        self.path = Path(path or DATA_DIR / "handbook.md")
        self.embedder = get_embedder()
        text = self.path.read_text(encoding="utf-8") if self.path.exists() else ""
        self.chunks = chunk_markdown(text)
        docs = [f"{c.title}. {c.text}" for c in self.chunks]
        self.matrix = self.embedder.encode(docs) if docs else np.zeros((0, 1), dtype=np.float32)
        self.relevance_bar = RELEVANCE_BAR.get(getattr(self.embedder, "name", ""), 0.35)

    def search(self, query_vec: np.ndarray, k: int = 3) -> list[dict]:
        hits = cosine_top_k(query_vec, self.matrix, k)
        return [{"id": self.chunks[i].id, "title": self.chunks[i].title,
                 "text": self.chunks[i].text, "score": round(s, 3)} for i, s in hits]

    def best_similarity(self, query_vec: np.ndarray) -> float:
        hits = cosine_top_k(query_vec, self.matrix, 1)
        return hits[0][1] if hits else 0.0
