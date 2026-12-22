"""The memory center (docs/sentient-design.md, 3 Memory; phase W3).

Every memory gets an activation (ACT-R):

    A = BASE_W * max(-2, ln(sum over past uses of age_hours ^ -0.5))   base level: often and recently used
      + RELEVANCE_W * cos(memory, what is on the stage)                  relevance to the workspace now
      + AFFECT_W * |valence tag| + 0.3 * arousal tag                     emotional weight

A memory must be RELATED to the stage by meaning to be primed at all; activation ranks the related ones (a pure
ACT-R base level would let a month-old memory never come up however well it fits).

What is on the stage is the mean embedding of the focus and working memory. Memories above PRIME_AT are primed: a
short list the chat path may add to its own recall when a primed memory also fits the question by meaning
(engine/recall.py PRIMER, workspace.priming, off until measured). A primed memory with a strong emotional tag is
proposed to the stage ("this went badly last time").

Embeddings come from a small CPU model (bge-small-en-v1.5, 33M parameters), computed once per memory in a background
thread and kept in a Studio side table (<home>/mind/workspace/memory_side.db): the framework's store is never
written. Affect tags are the mood when a memory was used in an emotional moment, moved a little each time
(reconsolidation).
"""
from __future__ import annotations

import json
import logging
import math
import queue
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path

from .core import Broadcast, Center, Proposal

log = logging.getLogger(__name__)

EMBED_MODEL = Path(__file__).resolve().parents[2] / "data" / "models" / "embed" / "bge-small-en-v1.5"
BASE_W = 0.3
RELEVANCE_W = 1.5
AFFECT_W = 0.5
RELATED = 0.66               # cosine to the stage needed to be primed, and within NEAR_BEST of the best match.
NEAR_BEST = 0.04             # Measured on the real home (38 memories, 2026-12-03): short "the user ..." sentences
                             # all score 0.62-0.72 against "the user is ..." stages, so stage priming is noisy with
                             # this small model; matching a question (QUESTION_FIT) picked the right memory each time.
PRIME_MAX = 8
EMOTIONAL_AT = 0.5           # |valence tag| for a memory to be proposed on its own
QUESTION_FIT = 0.65          # cosine between a primed memory and the question for chat to use it (bge scale;
                             # measured: 0.70 for the right memory, at most 0.58 for the others)
INDEX_BATCH = 32
RETAG_STEP = 0.2
MAX_USES = 30


def _cos(a, b) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


class Embedder:
    """bge-small on the CPU, loaded on first use; vectors are unit length (cosine = dot product)."""

    def __init__(self, folder: Path = EMBED_MODEL, threads: int = 2) -> None:
        self.folder, self.threads = Path(folder), threads
        self._model = None
        self._tok = None
        self._lock = threading.Lock()
        self.failed = ""

    @property
    def available(self) -> bool:
        return (self.folder / "model.safetensors").exists() and not self.failed

    def _load(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer
        torch.set_num_threads(self.threads)
        self._tok = AutoTokenizer.from_pretrained(str(self.folder))
        self._model = AutoModel.from_pretrained(str(self.folder)).eval()

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        with self._lock:
            if self._model is None:
                try:
                    self._load()
                except Exception as exc:          # no model or no torch: the center runs without meaning
                    self.failed = str(exc)
                    raise
            import torch
            with torch.inference_mode():
                batch = self._tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
                out = self._model(**batch).last_hidden_state[:, 0]          # CLS pooling, as bge is trained
                out = torch.nn.functional.normalize(out, dim=-1)
            return out.tolist()


_SHARED: Embedder | None = None


def shared_embedder() -> Embedder:
    """One bge-small for the process: the workspace and the mind's goal check use the same copy."""
    global _SHARED
    if _SHARED is None:
        _SHARED = Embedder()
    return _SHARED


class SideStore:
    """Per-memory fields Studio keeps beside the framework's store."""

    SCHEMA = """CREATE TABLE IF NOT EXISTS mem (
        id TEXT PRIMARY KEY, text TEXT NOT NULL DEFAULT '', emb TEXT, uses TEXT NOT NULL DEFAULT '[]',
        valence REAL NOT NULL DEFAULT 0, arousal REAL NOT NULL DEFAULT 0, context TEXT NOT NULL DEFAULT '',
        updated REAL NOT NULL DEFAULT 0)"""

    def __init__(self, path: Path | None) -> None:
        self.path = str(path) if path else ":memory:"
        self._db = None
        self._lock = threading.Lock()

    @property
    def db(self):
        if self._db is None:
            if self.path != ":memory:":
                Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(self.path, check_same_thread=False, timeout=10.0)
            self._db.row_factory = sqlite3.Row
            self._db.execute(self.SCHEMA)
            self._db.commit()
        return self._db

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    def known(self) -> set[str]:
        with self._lock:
            return {r[0] for r in self.db.execute("SELECT id FROM mem WHERE emb IS NOT NULL")}

    def put(self, mid: str, text: str, emb, created: float) -> None:
        with self._lock:
            self.db.execute("INSERT INTO mem (id, text, emb, uses, updated) VALUES (?,?,?,?,?) ON CONFLICT(id) DO "
                            "UPDATE SET text=excluded.text, emb=excluded.emb, updated=excluded.updated",
                            (mid, text[:500], json.dumps([round(x, 5) for x in emb]), json.dumps([created]),
                             time.time()))
            self.db.commit()

    def used(self, mid: str, ts: float) -> None:
        with self._lock:
            row = self.db.execute("SELECT uses FROM mem WHERE id=?", (mid,)).fetchone()
            if row is None:
                return
            uses = (json.loads(row[0]) + [ts])[-MAX_USES:]
            self.db.execute("UPDATE mem SET uses=? WHERE id=?", (json.dumps(uses), mid))
            self.db.commit()

    def tag(self, mid: str, valence: float, arousal: float, context: str = "") -> None:
        """Move a memory's emotional tag toward the mood it was just used in (a small step each time)."""
        with self._lock:
            row = self.db.execute("SELECT valence, arousal FROM mem WHERE id=?", (mid,)).fetchone()
            if row is None:
                return
            v = row[0] + RETAG_STEP * (valence - row[0])
            a = row[1] + RETAG_STEP * (arousal - row[1])
            self.db.execute("UPDATE mem SET valence=?, arousal=?, context=CASE WHEN ?='' THEN context ELSE ? END "
                            "WHERE id=?", (round(v, 4), round(a, 4), context, context[:200], mid))
            self.db.commit()

    def rows(self) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.db.execute("SELECT * FROM mem WHERE emb IS NOT NULL")]


def base_level(uses: list[float], now: float) -> float:
    total = sum(math.pow(max(now - u, 60.0) / 3600.0, -0.5) for u in uses)
    return math.log(total) if total > 0 else -3.0


class MemoryCenter(Center):
    name = "memory"
    INDEX_EVERY_S = 60.0

    def __init__(self, memories: Callable[[], list[tuple[str, str, float]]], side: SideStore, embedder,
                 mood: Callable[[], dict] = lambda: {}, clock=time.time, background: bool = True) -> None:
        """memories(): [(memory id, text, created_at)] of active memories."""
        self.memories, self.side, self.embedder, self.mood, self.clock = memories, side, embedder, mood, clock
        self.primed: list[dict] = []           # [{"id", "text", "activation", "valence"}]
        self._rows: list[dict] = []
        self._rows_at = -1e18
        self._indexed_at = -1e18
        self._jobs: queue.Queue = queue.Queue(maxsize=20)
        self._lock = threading.Lock()
        self._proposed: set[str] = set()
        self.stats = {"indexed": 0, "index_ms": 0.0, "prime_ms": 0.0}
        self.background = background
        self.stage: Callable[[], list[str]] = lambda: []    # working memory's contents (set by the service)
        self.on_primed: Callable[[list[dict]], None] | None = None   # what came to mind (the brain view shows it)
        self._thread = None
        if background:
            self._thread = threading.Thread(target=self._work, name="workspace-memory", daemon=True)
            self._thread.start()

    # ------------------------------------------------------------ work off the tick
    def _work(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            try:
                job()
            except Exception:
                log.exception("memory center job failed")

    def _submit(self, fn) -> None:
        if not self.background:
            fn()
            return
        try:
            self._jobs.put_nowait(fn)
        except queue.Full:
            pass

    def close(self, wait_s: float = 15.0) -> None:
        """Stop the worker (after the job in hand) and close the side store, so its file is free."""
        if self._thread is not None:
            while True:                                   # drop queued work: only the job in hand finishes
                try:
                    self._jobs.get_nowait()
                except queue.Empty:
                    break
            self._jobs.put(None)
            self._thread.join(wait_s)
            if self._thread.is_alive():
                log.warning("the memory center's worker did not stop within %.0f s", wait_s)
                return
            self._thread = None
        self.side.close()

    def index(self) -> int:
        """Embed memories not embedded yet, a batch at a time."""
        if not getattr(self.embedder, "available", True):
            return 0
        known = self.side.known()
        todo = [(i, t, c) for i, t, c in self.memories() if i not in known][:INDEX_BATCH]
        if not todo:
            return 0
        started = time.perf_counter()
        vecs = self.embedder.embed([t for _, t, _ in todo])
        for (mid, text, created), v in zip(todo, vecs):
            self.side.put(mid, text, v, created)
        self.stats["indexed"] += len(todo)
        self.stats["index_ms"] = round((time.perf_counter() - started) * 1000, 1)
        self._rows_at = -1e18
        return len(todo)

    def prime(self, stage_texts: list[str]) -> list[dict]:
        if not stage_texts or not getattr(self.embedder, "available", True):
            return self.primed
        started = time.perf_counter()
        vecs = self.embedder.embed(stage_texts)
        dim = len(vecs[0])
        stage = [sum(v[i] for v in vecs) / len(vecs) for i in range(dim)]
        norm = math.sqrt(sum(x * x for x in stage)) or 1.0
        stage = [x / norm for x in stage]
        now = self.clock()
        if now - self._rows_at > 60:
            self._rows = self.side.rows()
            for r in self._rows:
                r["vec"] = json.loads(r["emb"])
                r["uses_l"] = json.loads(r["uses"])
            self._rows_at = now
        scored = []
        for r in self._rows:
            rel = _cos(r["vec"], stage)
            if rel < RELATED:
                continue
            a = (BASE_W * max(-2.0, base_level(r["uses_l"], now)) + RELEVANCE_W * rel + AFFECT_W * abs(r["valence"])
                 + 0.3 * r["arousal"])
            scored.append((a, rel, r))
        best = max((rel for _, rel, _ in scored), default=0.0)
        scored = [x for x in scored if x[1] >= best - NEAR_BEST]
        scored.sort(key=lambda x: -x[0])
        primed = [{"id": r["id"], "text": r["text"], "activation": round(a, 3), "relevance": round(rel, 3),
                   "valence": r["valence"], "vec": r["vec"]} for a, rel, r in scored[:PRIME_MAX]]
        with self._lock:
            self.primed = primed
        self.stats["prime_ms"] = round((time.perf_counter() - started) * 1000, 1)
        if self.on_primed is not None and primed:
            try:
                self.on_primed([{"id": p["id"], "relevance": p["relevance"]} for p in primed])
            except Exception:
                log.exception("the primed listener failed")
        return primed

    # ------------------------------------------------------------ center
    def update(self, now: float) -> None:
        if now - self._indexed_at >= self.INDEX_EVERY_S:
            self._indexed_at = now
            self._submit(self.index)

    def receive(self, b: Broadcast) -> None:
        if b.item.kind == "memory":
            return                                  # a memory on the stage does not re-prime itself
        texts = [b.item.content] + [t for t in self.stage() if t != b.item.content][:3]
        self._submit(lambda: self.prime(texts))

    def propose(self, now: float) -> list[Proposal]:
        with self._lock:
            primed = list(self.primed)
        out = []
        for p in primed:
            if abs(p["valence"]) >= EMOTIONAL_AT and p["id"] not in self._proposed:
                self._proposed.add(p["id"])
                how = "went well" if p["valence"] > 0 else "went badly"
                out.append(Proposal(self.name, "memory", f"I remember ({how}): {p['text'][:160]}",
                                    min(0.7, 0.3 + 0.4 * abs(p["valence"])), key=f"memory:{p['id']}",
                                    cites=(p["id"],), data={"valence": p["valence"]}))
        return out

    def used(self, memory_ids: list[str]) -> None:
        """Memories an answer used: a use for their base level, and the mood of the moment for their tag."""
        now = self.clock()
        mood = self.mood() or {}
        v, a = float(mood.get("valence", 0.0)), float(mood.get("arousal", 0.0))
        for mid in memory_ids:
            self.side.used(mid, now)
            if abs(v) >= 0.3 or a >= 0.5:
                self.side.tag(mid, v, a)

    def tag_primed(self, valence: float, arousal: float, context: str) -> int:
        """A strong reaction happened: the memories that were on its mind are tagged with how it went."""
        with self._lock:
            ids = [p["id"] for p in self.primed[:3]]
        for mid in ids:
            self.side.tag(mid, valence, arousal, context)
        return len(ids)

    def fitting(self, question: str, limit: int = 2) -> list[str]:
        """Primed memories that also fit this question by meaning (for chat recall)."""
        with self._lock:
            primed = list(self.primed)
        if not primed or not question.strip() or not getattr(self.embedder, "available", True):
            return []
        q = self.embedder.embed([question])[0]
        fits = sorted(((_cos(q, p["vec"]), p["id"]) for p in primed), reverse=True)
        return [mid for s, mid in fits[:limit] if s >= QUESTION_FIT]

    def state(self) -> dict:
        with self._lock:
            primed = [{k: v for k, v in p.items() if k != "vec"} for p in self.primed]
        return {"primed": primed, **self.stats,
                "embedder": "ok" if getattr(self.embedder, "available", True) else
                (getattr(self.embedder, "failed", "") or "no model")}
