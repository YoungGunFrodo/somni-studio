"""workspace W3: memory activation (ACT-R), priming from the stage, emotional tags, and primed memories in recall."""
import hashlib
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from somni_studio.workspace.core import Broadcast, Proposal, Workspace
from somni_studio.workspace.memory import MemoryCenter, SideStore, base_level

from .helpers import _ensure_path


class WordsEmbedder:
    """Meaning by shared words: enough to test the arithmetic without the real model."""

    available = True

    def embed(self, texts):
        out = []
        for t in texts:
            v = [0.0] * 64
            for w in t.lower().replace(".", "").split():
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


MEMS = [("m1", "the user plays chess in the evening", 0.0),
        ("m2", "the office lights are two wiz bulbs", 0.0),
        ("m3", "silver costs thirty dollars an ounce", 0.0)]


class MemoryCenterTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        mems = [(i, t, self.clock.t - 86400) for i, t, _ in MEMS]
        self.mood = {"valence": 0.0, "arousal": 0.0}
        self.side = SideStore(None)
        self.m = MemoryCenter(lambda: mems, self.side, WordsEmbedder(), mood=lambda: self.mood, clock=self.clock,
                              background=False)

    def tearDown(self):
        self.side.close()

    def broadcast(self, text):
        return Broadcast(1, self.clock.t, Proposal("senses", "event", text, 0.8), 0.8, [])

    def test_indexed_once(self):
        self.assertEqual(self.m.index(), 3)
        self.assertEqual(self.m.index(), 0)

    def test_the_stage_primes_related_memories(self):
        self.m.index()
        self.m.receive(self.broadcast("the user started chess in the evening"))
        self.assertEqual(self.m.primed[0]["id"], "m1")
        self.assertNotIn("m3", [p["id"] for p in self.m.primed[:1]])

    def test_what_came_to_mind_is_reported_without_vectors(self):
        found = []
        self.m.on_primed = found.append
        self.m.index()
        self.m.receive(self.broadcast("the user started chess in the evening"))
        self.assertEqual(found[0][0]["id"], "m1")
        self.assertEqual(set(found[0][0]), {"id", "relevance"})

    def test_use_raises_base_level(self):
        self.assertGreater(base_level([self.clock.t - 60, self.clock.t - 3600], self.clock.t),
                           base_level([self.clock.t - 30 * 86400], self.clock.t))

    def test_emotional_memory_reaches_the_stage_once(self):
        self.m.index()
        self.mood.update(valence=-0.9, arousal=0.8)
        for _ in range(5):                                  # used in bad moments, the tag moves toward them
            self.m.used(["m1"])
        self.m.receive(self.broadcast("chess in the evening"))
        ps = self.m.propose(self.clock.t)
        self.assertEqual([p.kind for p in ps], ["memory"])
        self.assertIn("went badly", ps[0].content)
        self.assertEqual(self.m.propose(self.clock.t), [])     # not again and again

    def test_a_strong_reaction_tags_what_was_on_its_mind(self):
        self.m.index()
        self.m.receive(self.broadcast("office lights wiz bulbs"))
        for _ in range(5):
            self.m.tag_primed(-1.0, 0.8, "gaming|evening")
        tags = {r["id"]: r["valence"] for r in self.side.rows()}
        self.assertLess(tags[self.m.primed[0]["id"]], -0.5)

    def test_fitting_needs_meaning_not_just_priming(self):
        self.m.index()
        self.m.receive(self.broadcast("the user plays chess in the evening"))
        self.assertEqual(self.m.fitting("does the user play chess in the evening"), ["m1"])
        self.assertEqual(self.m.fitting("what is the capital of france"), [])

    def test_runs_in_a_workspace(self):
        ws = Workspace([self.m], clock=self.clock)
        self.m.update(self.clock.t)                         # indexes (no thread in tests)
        self.assertEqual(self.side.known(), {"m1", "m2", "m3"})
        self.assertIn("primed", ws.snapshot()["centers"]["memory"])


class PrimedRecallTest(unittest.TestCase):
    def setUp(self):
        _ensure_path()
        from sleepai.memory.store import MemoryStore
        self.dir = tempfile.TemporaryDirectory()
        self.db = Path(self.dir.name) / "memory.db"
        MemoryStore(self.db).db.close()

    def tearDown(self):
        from somni_studio.engine import recall
        recall.PRIMER = None
        self.dir.cleanup()

    def test_primed_memory_joins_recall_only_with_a_primer(self):
        from sleepai.memory.store import Memory, MemoryStore

        from somni_studio.engine import recall
        store = MemoryStore(self.db)
        try:
            m = store.insert(Memory(key="evening/games", type="fact", summary="Evenings are for games.",
                                    value="games", strength="verified", sources=["test"]))
            orch = recall.recording_orchestrator(store, mock.Mock(), use_tags=False, on_recall=lambda _i: None)
            question = "is it a good time to talk"
            plain = [x.id for x in orch.recall(question)]
            recall.PRIMER = lambda q: [m.id]
            orch._reuse = None
            primed = [x.id for x in orch.recall(question)]
            self.assertIn(m.id, primed)
            self.assertEqual([i for i in primed if i != m.id], [i for i in plain if i != m.id])
        finally:
            store.db.close()


if __name__ == "__main__":
    unittest.main()
