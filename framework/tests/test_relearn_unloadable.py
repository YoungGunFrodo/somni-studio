import unittest
from pathlib import Path

from sleepai.memory.store import MemoryStore
from sleepai.models.llamacpp_student import LlamaCppStudent
from sleepai.sleep.consolidation import relearn_unloadable
from tests.helpers import TempDirCase, fact


class RelearnUnloadableTest(TempDirCase):
    """Memories learned only into a checkpoint the student cannot load count as new again (2026-12-19)."""

    def system(self, student):
        store = MemoryStore(self.tmp / "memory.db")
        root = self.tmp / "checkpoints"
        reg = type("Reg", (), {"path": lambda _self, cid: root / cid})()
        for cid, served in (("ckpt-0001", False), ("ckpt-0004", True)):
            (root / cid / "adapter").mkdir(parents=True)
            if served:
                (root / cid / "adapter" / "lora.gguf").write_text("x")
        return type("Sys", (), {"store": store, "registry": reg, "student_factory": staticmethod(lambda: student)})()

    def add(self, store, key, ckpts):
        m = store.insert(fact(key, "v"))
        store.update_fields(m.id, consolidated_in=ckpts)
        return m.id

    def test_unloadable_checkpoint_is_forgotten(self):
        s = self.system(LlamaCppStudent.__new__(LlamaCppStudent))
        only_old = self.add(s.store, "a/only-old", ["ckpt-0001"])
        both = self.add(s.store, "a/both", ["ckpt-0001", "ckpt-0004"])
        served = self.add(s.store, "a/served", ["ckpt-0004"])
        self.assertEqual(sorted(relearn_unloadable(s)), sorted([only_old, both]))
        self.assertEqual(s.store.get(only_old).consolidated_in, [])          # learned again tonight
        self.assertEqual(s.store.get(both).consolidated_in, ["ckpt-0004"])   # still known
        self.assertEqual(s.store.get(served).consolidated_in, ["ckpt-0004"])
        self.assertEqual(relearn_unloadable(s), [])                          # nothing twice

    def test_student_without_carries_keeps_everything(self):
        s = self.system(object())
        mid = self.add(s.store, "a/x", ["ckpt-0001"])
        self.assertEqual(relearn_unloadable(s), [])
        self.assertEqual(s.store.get(mid).consolidated_in, ["ckpt-0001"])


if __name__ == "__main__":
    unittest.main()
