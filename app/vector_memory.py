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


def _key(text: str) -> str:
    """Identity of a memory for de-duplication: for run summaries the task line, else the whole text."""
    first = text.split("\n", 1)[0] if text.startswith("Past task:") else text
    return hashlib.md5(" ".join(_TOKEN.findall(first.lower())).encode()).hexdigest()


def remember(text: str, kind: str = "fact", run_id: str | None = None) -> str:
    """Store a memory. The same fact, or a newer summary of the same task, replaces the older copy
    instead of piling up duplicates that crowd out other memories at recall time."""
    col = _collection()
    key = _key(text)
    try:
        old = col.get(where={"$and": [{"key": key}, {"kind": kind}]})
        if old["ids"]:
            col.delete(ids=old["ids"])
    except Exception:  # noqa: BLE001  (best effort)
        pass
    mem_id = uuid.uuid4().hex[:12]
    col.add(ids=[mem_id], documents=[text],
            metadatas=[{"kind": kind, "run_id": run_id or "", "key": key,
                        "created_at": datetime.now(timezone.utc).isoformat()}])
    return mem_id


# Importance prior per memory kind (Generative Agents uses an LLM-rated 1-10 "poignancy";
# we use a free, deterministic prior by kind instead of spending an LLM call per memory).
IMPORTANCE = {"lesson": 0.9, "manual": 0.8, "fact": 0.7, "run_summary": 0.4}
RECENCY_HALF_LIFE_DAYS = 30.0
WEIGHTS = {"relevance": 1.0, "recency": 0.25, "importance": 0.25}


def _age_days(iso: str | None, now: datetime) -> float:
    try:
        t = datetime.fromisoformat(iso) if iso else now
    except ValueError:
        return 365.0
    return max(0.0, (now - t).total_seconds() / 86400)


def score(distance: float, meta: dict, now: datetime | None = None) -> float:
    """Generative-Agents style retrieval score (Park et al., 2023):
    relevance (cosine similarity) + recency (exponential decay since last access) + importance."""
    now = now or datetime.now(timezone.utc)
    relevance = 1.0 - distance
    last = meta.get("last_accessed") or meta.get("created_at")
    recency = 0.5 ** (_age_days(last, now) / RECENCY_HALF_LIFE_DAYS)
    importance = IMPORTANCE.get(meta.get("kind", "fact"), 0.5)
    return (WEIGHTS["relevance"] * relevance + WEIGHTS["recency"] * recency
            + WEIGHTS["importance"] * importance)


def recall(query: str, k: int = 4, max_distance: float = 0.85, kinds: set[str] | None = None,
           exclude_kinds: set[str] | None = None) -> list[dict]:
    """Retrieve memories by semantic similarity, then re-rank by relevance + recency + importance."""
    col = _collection()
    n = col.count()
    if n == 0:
        return []
    where = ({"kind": {"$in": sorted(kinds)}} if kinds
             else {"kind": {"$nin": sorted(exclude_kinds)}} if exclude_kinds else None)
    try:
        res = col.query(query_texts=[query], n_results=min(max(k * 3, 10), n), where=where)
    except Exception:  # noqa: BLE001  (e.g. no document matches the filter)
        return []
    now = datetime.now(timezone.utc)
    cands = []
    for i, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
        meta = meta or {}
        if dist > max_distance:
            continue
        cands.append({"id": i, "text": doc, "distance": round(dist, 3), **meta,
                      "score": round(score(dist, meta, now), 3)})
    cands.sort(key=lambda c: c["score"], reverse=True)
    seen, unique = set(), []
    for c in cands:  # older copies stored before de-duplication existed
        key = c.get("key") or _key(c["text"])
        if key not in seen:
            seen.add(key)
            unique.append(c)
    top = unique[:k]
    if top:  # refresh "last accessed" so frequently useful memories stay fresh
        stamp = now.isoformat()
        try:
            col.update(ids=[c["id"] for c in top],
                       metadatas=[{kk: v for kk, v in c.items() if kk not in ("id", "text", "distance", "score")}
                                  | {"last_accessed": stamp} for c in top])
        except Exception:  # noqa: BLE001  (best effort)
            pass
    return top


def forget(mem_id: str) -> None:
    _collection().delete(ids=[mem_id])


def list_memories(limit: int = 100) -> list[dict]:
    res = _collection().get(limit=limit)
    return [{"id": i, "text": d, **(m or {})} for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])]
