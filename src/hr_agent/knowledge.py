"""Policy retrieval over Arabic and English documents, using a multilingual embedder."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PolicyChunk:
    source: str
    section: str
    text: str


def split_policy(text: str, source: str) -> list[PolicyChunk]:
    title = ""
    chunks = []
    for block in re.split(r"(?m)^(?=#{1,2} )", text):
        block = block.strip()
        if not block:
            continue
        heading = block.splitlines()[0].lstrip("#").strip() if block.startswith("#") else ""
        if block.startswith("# "):
            title = heading
            body = "\n".join(block.splitlines()[1:]).strip()
            if not body:
                continue
        chunks.append(PolicyChunk(source, f"{title} > {heading}" if heading != title else title, block))
    return chunks


class PolicyKnowledge:
    """In-memory Qdrant collection. Policies are small, so it is rebuilt at startup."""

    def __init__(self, folder: Path, embed_model: str) -> None:
        from fastembed import TextEmbedding
        from qdrant_client import QdrantClient, models

        self.chunks = [c for p in sorted(folder.glob("*.md")) for c in split_policy(p.read_text("utf-8"), p.name)]
        self.embedder = TextEmbedding(model_name=embed_model)
        self.client = QdrantClient(":memory:")
        vectors = [v.tolist() for v in self.embedder.embed([c.text for c in self.chunks])]
        self.client.create_collection(
            "policies",
            vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE),
        )
        self.client.upsert(
            "policies",
            points=[models.PointStruct(id=i, vector=v) for i, v in enumerate(vectors)],
        )

    def search(self, query: str, k: int = 4) -> list[tuple[PolicyChunk, float]]:
        vec = next(iter(self.embedder.query_embed(query))).tolist()
        points = self.client.query_points("policies", query=vec, limit=k).points
        return [(self.chunks[int(p.id)], float(p.score)) for p in points]
