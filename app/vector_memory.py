"""Long-term semantic memory in ChromaDB.

Embeddings are free: either a built-in hashing embedder (no downloads, no API)
or a local Ollama embedding model if OLLAMA_EMBED_MODEL is set.
"""
from __future__ import annotations

import hashlib
import math
import re
import uuid
from datetime import datetime, timezone
from functools import lru_cache

import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings

from app.config import settings

_TOKEN = re.compile(r"[a-z0-9]+")


class HashEmbedding(EmbeddingFunction[Documents]):
    """Feature-hashing bag of words + bigrams. Free, deterministic, offline."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def __call__(self, input: Documents) -> Embeddings:
        out = []
        for text in input:
            vec = [0.0] * self.dim
            toks = _TOKEN.findall(text.lower())
            feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
            for f in feats:
                h = int(hashlib.md5(f.encode()).hexdigest(), 16)
                vec[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out

    @staticmethod
    def name() -> str:
        return "hash_embedding"

    def get_config(self) -> dict:
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: dict) -> "HashEmbedding":
        return HashEmbedding(**config)


def _embedding_function():
    if settings.ollama_embed_model:
        from chromadb.utils.embedding_functions import OllamaEmbeddingFunction

        return OllamaEmbeddingFunction(url=settings.ollama_base_url, model_name=settings.ollama_embed_model)
    return HashEmbedding()


@lru_cache
def _collection():
    if settings.chroma_host:
        client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
    else:
        client = chromadb.PersistentClient(path=settings.chroma_path)
    return client.get_or_create_collection("agent_memory", embedding_function=_embedding_function(),
                                           metadata={"hnsw:space": "cosine"})


def remember(text: str, kind: str = "fact", run_id: str | None = None) -> str:
    mem_id = uuid.uuid4().hex[:12]
    _collection().add(ids=[mem_id], documents=[text],
                      metadatas=[{"kind": kind, "run_id": run_id or "", "created_at": datetime.now(timezone.utc).isoformat()}])
    return mem_id


def recall(query: str, k: int = 4, max_distance: float = 0.85) -> list[dict]:
    col = _collection()
    if col.count() == 0:
        return []
    res = col.query(query_texts=[query], n_results=min(k, col.count()))
    out = []
    for i, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
        if dist <= max_distance:
            out.append({"id": i, "text": doc, "distance": round(dist, 3), **(meta or {})})
    return out


def forget(mem_id: str) -> None:
    _collection().delete(ids=[mem_id])


def list_memories(limit: int = 100) -> list[dict]:
    res = _collection().get(limit=limit)
    return [{"id": i, "text": d, **(m or {})} for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])]
