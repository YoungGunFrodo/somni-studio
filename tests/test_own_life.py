"""2026-12-08: memories form while awake, and what Somni did becomes memories of its own."""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "framework"))

from sleepai.memory.store import MemoryStore  # noqa: E402

from somni_studio.mind import doings  # noqa: E402
from somni_studio.mind.books import Goal  # noqa: E402
from somni_studio.somni import awake_formation  # noqa: E402


class FakeJournal:
    def __init__(self, thoughts):
        self._t = thoughts

    def kept_since(self, since):
        return sorted([t for t in self._t if t.ts >= since], key=lambda t: -t.ts)


def thought(ts, focus, intent, text, reason=""):
    return SimpleNamespace(ts=ts, focus=focus, intent=intent, text=text, reason=reason)


class DoingsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.folder = self.tmp / "workspace"
        (self.folder / ".runs").mkdir(parents=True)
        now = time.time()
        self.now = now
        self.goals = [Goal("g1", "Make a simple Phaser game", "curiosity", status="done", created=now - 3000,
                           updated=now - 1000),
                      Goal("g2", "Try Narrat for Maple Hollow", "curiosity", status="active", created=now - 900,
                           updated=now - 100, progress=[[0, "a"], [0, "b"]]),
                      Goal("g0", "old goal", "care", status="done", created=now - 30 * 86400,
                           updated=now - 30 * 86400)]
        (self.folder / "simple_game.html").write_text("<html></html>", encoding="utf-8")
        (self.folder / ".runs" / "project.py").write_text("x", encoding="utf-8")
        for f in (self.folder / "simple_game.html", self.folder / ".runs" / "project.py"):
            os.utime(f, (now - 500, now - 500))               # made before the digest's clock, never after
        self.journal = FakeJournal([
            thought(now - 1500, "goal:g1", "make", 'file_write {"path": "simple_game.html", "text": "<html>"}'),
            thought(now - 1200, "goal:g1", "done", "A red square collects green circles with the arrow keys."),
        ])
        self.saved = {}

    def save(self, key, text, sources):
        if self.saved.get(key) == text:
            return False
        self.saved[key] = text
        return True

    def run_digest(self):
        book = SimpleNamespace(all=lambda: self.goals)
        return doings.digest(self.journal, book, self.folder, self.tmp / "doings.json", self.save, now=self.now)

    def test_goals_and_files_become_memories(self):
        n = self.run_digest()
        self.assertEqual(n, 3)                                   # two recent goals, one file (.runs skipped)
        self.assertIn("I finished it", self.saved["somni/did/goal/g1"])
        self.assertIn("red square", self.saved["somni/did/goal/g1"])
        self.assertIn("still working on it (2 steps", self.saved["somni/did/goal/g2"])
        f = self.saved["somni/did/file/simple-game-html"]
        self.assertIn("simple_game.html", f)
        self.assertIn('for my goal "Make a simple Phaser game"', f)
        self.assertNotIn("somni/did/goal/g0", self.saved)        # older than the first week's look-back

    def test_the_next_digest_only_looks_at_what_changed(self):
        self.run_digest()
        self.now += 60
        self.assertEqual(self.run_digest(), 0)


class FakeTeacher:
    def __init__(self):
        self.read = []

    def form_memories(self, ep):
        from sleepai.models.base import ProposedMemory
        self.read.append(ep.id)
        return [ProposedMemory(key=f"user/game-{ep.id}", type="fact", summary="The user's game is Maple Hollow.",
                               value="Maple Hollow", sources=[f"episode:{ep.id}"], strength="user-confirmed")]


class AwakeFormationTest(unittest.TestCase):
    def test_ended_conversations_are_formed_and_the_open_one_is_not(self):
        tmp = Path(tempfile.mkdtemp())
        store = MemoryStore(tmp / "memory.db")
        try:
            ended = store.log_episode("conversation", [{"role": "user", "content": "my game is Maple Hollow"}])
            open_ = store.log_episode("conversation", [{"role": "user", "content": "keep working on it"}])
            teacher = FakeTeacher()
            hooks = SimpleNamespace(after_formation=lambda system, result, day: None)
            out = awake_formation.form_now(store, teacher, str(tmp), open_, day=5, hooks=hooks)
            self.assertEqual(out["episodes"], 1)
            self.assertEqual(teacher.read, [ended])
            self.assertIsNotNone(store.active_by_key(f"user/game-{ended}"))
            self.assertEqual([e.id for e in store.unformed_episodes()], [open_])
            self.assertEqual(awake_formation.form_now(store, teacher, str(tmp), open_, 5, hooks)["episodes"], 0)
        finally:
            store.db.close()


if __name__ == "__main__":
    unittest.main()
