"""Long-term semantic memory: ChromaDB, or the SQL database (Postgres) for hosts with no persistent disk.

Embeddings are free: either a built-in hashing embedder (no downloads, no API)
or a local Ollama embedding model if OLLAMA_EMBED_MODEL is set.
"""
from __future__ import annotations

import hashlib
import math
import re
import uuid
from datetime import datetime, timezone
import threading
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


class ChromaStore:
    """ChromaDB (embedded files under ./data, or a Chroma server via CHROMA_HOST)."""

    def __init__(self):
        if settings.chroma_host:
            client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
        else:
            client = chromadb.PersistentClient(path=settings.chroma_path)
        self.col = client.get_or_create_collection("agent_memory", embedding_function=_embedding_function(),
                                                   metadata={"hnsw:space": "cosine"})

    def count(self) -> int:
        return self.col.count()

    def add(self, mem_id: str, text: str, meta: dict) -> None:
        self.col.add(ids=[mem_id], documents=[text], metadatas=[meta])

    def ids_with(self, key: str, kind: str) -> list[str]:
        return self.col.get(where={"$and": [{"key": key}, {"kind": kind}]})["ids"]

    def delete(self, ids: list[str]) -> None:
        self.col.delete(ids=ids)

    def query(self, text: str, n: int, kinds=None, exclude_kinds=None) -> list[tuple[str, str, dict, float]]:
        where = ({"kind": {"$in": sorted(kinds)}} if kinds
                 else {"kind": {"$nin": sorted(exclude_kinds)}} if exclude_kinds else None)
        res = self.col.query(query_texts=[text], n_results=min(n, self.count()), where=where)
        return list(zip(res["ids"][0], res["documents"][0], [m or {} for m in res["metadatas"][0]], res["distances"][0]))

    def touch(self, items: list[tuple[str, dict]]) -> None:
        self.col.update(ids=[i for i, _ in items], metadatas=[m for _, m in items])

    def all(self, limit: int) -> list[tuple[str, str, dict]]:
        res = self.col.get(limit=limit)
        return list(zip(res["ids"], res["documents"], [m or {} for m in res["metadatas"]]))


class SqlStore:
    """Memories in the app's SQL database (a `memories` table), with embeddings stored as JSON and cosine
    similarity computed in Python. With a free hosted Postgres (Neon, Supabase…) as DATABASE_URL, memory
    survives restarts of hosts that wipe local files, such as Streamlit Community Cloud."""

    def __init__(self):
        from app.db import init_db

        init_db()
        self.embed = _embedding_function()

    def count(self) -> int:
        from sqlalchemy import func, select

        from app.db import Memory, SessionLocal

        with SessionLocal() as s:
            return s.scalar(select(func.count()).select_from(Memory)) or 0

    def add(self, mem_id: str, text: str, meta: dict) -> None:
        from app.db import Memory, SessionLocal

        with SessionLocal.begin() as s:
            s.add(Memory(id=mem_id, text=text, kind=meta.get("kind", "fact"), run_id=meta.get("run_id", ""),
                         key=meta.get("key", ""), created_at=meta.get("created_at", ""),
                         embedding=[round(float(v), 5) for v in self.embed([text])[0]]))

    def ids_with(self, key: str, kind: str) -> list[str]:
        from sqlalchemy import select

        from app.db import Memory, SessionLocal

        with SessionLocal() as s:
            return list(s.scalars(select(Memory.id).where(Memory.key == key, Memory.kind == kind)))

    def delete(self, ids: list[str]) -> None:
        from sqlalchemy import delete

        from app.db import Memory, SessionLocal

        with SessionLocal.begin() as s:
            s.execute(delete(Memory).where(Memory.id.in_(ids)))

    def query(self, text: str, n: int, kinds=None, exclude_kinds=None) -> list[tuple[str, str, dict, float]]:
        from sqlalchemy import select

        from app.db import Memory, SessionLocal

        q = select(Memory)
        if kinds:
            q = q.where(Memory.kind.in_(sorted(kinds)))
        elif exclude_kinds:
            q = q.where(Memory.kind.not_in(sorted(exclude_kinds)))
        qv = [float(v) for v in self.embed([text])[0]]
        qn = math.sqrt(sum(v * v for v in qv)) or 1.0
        out = []
        with SessionLocal() as s:
            for m in s.scalars(q):
                ev = m.embedding or []
                en = math.sqrt(sum(v * v for v in ev)) or 1.0
                sim = sum(a * b for a, b in zip(qv, ev)) / (qn * en)
                out.append((m.id, m.text, m.meta(), 1.0 - sim))
        out.sort(key=lambda r: r[3])
        return out[:n]

    def touch(self, items: list[tuple[str, dict]]) -> None:
        from app.db import Memory, SessionLocal

        with SessionLocal.begin() as s:
            for mem_id, meta in items:
                m = s.get(Memory, mem_id)
                if m is not None:
                    m.last_accessed = meta.get("last_accessed", "")

    def all(self, limit: int) -> list[tuple[str, str, dict]]:
        from sqlalchemy import select

        from app.db import Memory, SessionLocal

        with SessionLocal() as s:
            return [(m.id, m.text, m.meta()) for m in s.scalars(select(Memory).order_by(Memory.created_at.desc()).limit(limit))]


def backend_name() -> str:
    b = settings.memory_backend
    if b == "auto":
        return "sql" if settings.uses_postgres and not settings.chroma_host else "chroma"
    return b


_store_lock = threading.Lock()


@lru_cache
def _open_store():
    return SqlStore() if backend_name() == "sql" else ChromaStore()


def _store():
    with _store_lock:  # ChromaDB fails when two runs open it at the same moment
        return _open_store()


def _key(text: str) -> str:
    """Identity of a memory for de-duplication: for run summaries the task line, else the whole text."""
    first = text.split("\n", 1)[0] if text.startswith("Past task:") else text
    return hashlib.md5(" ".join(_TOKEN.findall(first.lower())).encode()).hexdigest()


def remember(text: str, kind: str = "fact", run_id: str | None = None) -> str:
    """Store a memory. The same fact, or a newer summary of the same task, replaces the older copy
    instead of piling up duplicates that crowd out other memories at recall time."""
    store = _store()
    key = _key(text)
    try:
        old = store.ids_with(key, kind)
        if old:
            store.delete(old)
    except Exception:  # noqa: BLE001  (best effort)
        pass
    mem_id = uuid.uuid4().hex[:12]
    store.add(mem_id, text, {"kind": kind, "run_id": run_id or "", "key": key,
                             "created_at": datetime.now(timezone.utc).isoformat()})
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


_STOP = set("a an and are as at be been by do does did for from had has have how i in is it its me my of on or our s that the their "
            "this to was we were what when where which who whose will with you your".split())


def _words(text: str) -> set[str]:
    """Content words, crudely stemmed ("rates" ~ "rate", "paid" is left alone)."""
    return {re.sub(r"(?:ing|ed|es|s|e)$", "", t) if len(t) > 4 else t for t in _TOKEN.findall(text.lower()) if t not in _STOP}


def recall(query: str, k: int = 4, max_distance: float = 0.85, kinds: set[str] | None = None,
           exclude_kinds: set[str] | None = None, broad: bool = False) -> list[dict]:
    """Retrieve memories by semantic similarity, then re-rank by relevance + recency + importance.

    `broad` is for an explicit search: a memory that shares any content word with the query also counts. The built-in
    embedder only sees exact words, so a longer query could otherwise score every relevant memory below the cut-off."""
    store = _store()
    n = store.count()
    if n == 0:
        return []
    try:
        rows = store.query(query, min(max(k * 3, 60 if broad else 10), n), kinds=kinds, exclude_kinds=exclude_kinds)
    except Exception:  # noqa: BLE001  (e.g. no document matches the filter)
        return []
    now = datetime.now(timezone.utc)
    cands = []
    wanted = _words(query) if broad else set()
    docs = [_words(doc) for _, doc, _, _ in rows] if broad else [set()] * len(rows)
    # Rare words count more: in "total pay of Zara", "Zara" says far more than "total".
    weight = {w: math.log(1 + len(rows) / df) for w in wanted if (df := sum(w in d for d in docs))}
    for (i, doc, meta, dist), words in zip(rows, docs):
        shared = sum(weight[w] for w in weight if w in words)
        if shared:
            dist = min(dist, 1.0 - shared / (sum(weight.values()) + 0.5))
        elif dist > max_distance:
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
            store.touch([(c["id"], {kk: v for kk, v in c.items() if kk not in ("id", "text", "distance", "score")}
                          | {"last_accessed": stamp}) for c in top])
        except Exception:  # noqa: BLE001  (best effort)
            pass
    return top


def recall_linked(query: str, k: int = 8, exclude_kinds: set[str] | None = None) -> list[dict]:
    """Multi-hop recall: "Asha works on Orion" leads to the memories about Orion, which the question never mentions.
    Names found in the first results, but not in the query, are looked up once more (as in IRCoT, Trivedi et al., 2023)."""
    found = recall(query, k=k, exclude_kinds=exclude_kinds, broad=True)
    hits, rest = found[:max(2, k // 2)], found[max(2, k // 2):]  # leave room for the second hop
    known = _words(query)
    names = [n for h in hits for n in re.findall(r"\b[A-Z][a-zA-Z0-9]{2,}\b", h["text"]) if not _words(n) <= known]
    seen = {h["id"] for h in hits}
    linked = [h for n in list(dict.fromkeys(names))[:8] for h in recall(n, k=3, exclude_kinds=exclude_kinds, broad=True)
              if re.search(rf"\b{re.escape(n)}\b", h["text"])]
    for h in linked + rest:
        if h["id"] not in seen and len(hits) < k:
            seen.add(h["id"])
            hits.append(h)
    return hits


def forget(mem_id: str) -> None:
    _store().delete([mem_id])


def list_memories(limit: int = 100) -> list[dict]:
    return [{"id": i, "text": d, **m} for i, d, m in _store().all(limit)]
