"""The sleep's memory check: each new memory kept, or retired (reversibly) with a reason."""
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from .helpers import _ensure_path, require_somni


class CheckTest(unittest.TestCase):
    """The 14 memories a real 4B teacher formed from the user's conversations (2026-11-22)."""

    def setUp(self):
        require_somni(self)
        _ensure_path()
        from sleepai.memory.store import Memory, MemoryStore
        self.dir = tempfile.TemporaryDirectory()
        self.home = Path(self.dir.name)
        self.store = MemoryStore(self.home / "memory.db")
        self.Memory = Memory
        self.add("user/preferred-name", "The user's preferred name is sir.", ["episode:1", "user-confirmed"])
        self.add("somni/what-it-is", "Somni is a personal assistant for the user's home.", ["studio:identity"])

    def add(self, key, summary, sources, value=None, strength="user-confirmed"):
        return self.store.insert(self.Memory(key=key, type="fact", summary=summary, value=value or summary,
                                             strength=strength, sources=sources)).id

    def formed(self, key, value, strength="user-confirmed"):
        subject, attribute = key.split("/")
        return self.add(key, f"The {attribute} of {subject} is {value}.", ["episode:7", strength], value, strength)

    def tearDown(self):
        self.store.db.close()
        self.dir.cleanup()

    def test_the_real_nights_memories(self):
        from somni_studio.somni import memory_check
        ids = [self.formed("how-to-address-the-user/preferred-title", "sir"),
               self.formed("the-user/preferred-name", "sir"),
               self.formed("somni/memory-capability", "remembers conversations", "inferred"),
               self.formed("the-user/friend-name", "Sam"),
               self.formed("the-smart-bulb/name-in-home-assistant", "office light 2"),
               self.formed("home-assistant/entity-response-to-bulb-name", "Entity not found", "inferred"),
               self.formed("smart-bulb/name", "office light 2"),
               self.formed("smart-bulb/assigned-room", "office room"),
               self.formed("office-light-2/location", "the office"),
               self.formed("assistant/memory-of-actions", "remembers setting both office lights to teal", "inferred")]
        out = memory_check.check(self.store, ids, self.home, log=lambda *_: None)
        kept = [self.store.get(i).key for i in out["kept"]]
        self.assertEqual(kept, ["the-user/friend-name", "the-smart-bulb/name-in-home-assistant",
                                "smart-bulb/assigned-room", "office-light-2/location"])
        why = {r["key"]: r["why"] for r in out["retired"]}
        self.assertEqual(why["the-user/preferred-name"], "already known: user/preferred-name")
        self.assertEqual(why["how-to-address-the-user/preferred-title"], "already known: user/preferred-name")
        self.assertEqual(why["smart-bulb/name"], "already known: the-smart-bulb/name-in-home-assistant")
        self.assertIn("error", why["home-assistant/entity-response-to-bulb-name"])
        self.assertIn("itself", why["assistant/memory-of-actions"])
        self.assertIn("itself", why["somni/memory-capability"])
        m = self.store.get(ids[1])
        self.assertEqual(m.status, "retired")
        self.assertFalse(m.eligible, "never trained")
        log = json.loads((self.home / memory_check.FILE).read_text(encoding="utf-8"))
        self.assertEqual(len(log[-1]["retired"]), 6)
        memory_check.restore(self.store, ids[2])
        self.assertEqual(self.store.get(ids[2]).status, "active", "nothing is lost")

    def test_what_the_user_said_about_the_assistant_stays(self):
        from somni_studio.somni import memory_check
        mid = self.formed("the-assistant/nickname", "Jeeves")
        self.assertEqual(memory_check.check(self.store, [mid], None, log=lambda *_: None)["kept"], [mid])

    def test_how_things_were_once_is_not_kept_and_the_model_says_which(self):
        from somni_studio.somni import memory_check
        state = self.formed("the-office-lights/scheduled-state", "on for ten minutes")
        fact = self.formed("the-user/friend-name", "Sam")
        how = self.add("how/dim-the-office", "How to dim the office: home_control(...)", ["episode:7"])
        asked = []

        def ask(messages):
            asked.append(messages[0]["content"])
            return "MOMENT" if "scheduled-state" in messages[0]["content"] else "LASTING."
        out = memory_check.check(self.store, [state, fact, how], None, log=lambda *_: None, ask=ask)
        self.assertEqual(out["kept"], [fact, how])
        self.assertIn("one moment", out["retired"][0]["why"])
        self.assertEqual(len(asked), 2, "a how-to is never asked about")
        broken = self.formed("the-user/home", "Springfield")
        self.assertEqual(memory_check.check(self.store, [broken], None, log=lambda *_: None,
                                            ask=lambda m: 1 / 0)["kept"], [broken], "a failed question keeps it")

    def test_lessons_and_studio_memories_are_not_checked(self):
        from somni_studio.somni import memory_check
        lesson = self.add("lesson/x", "When the user says both, use both lights.", ["tool-lesson"])
        self.assertEqual(memory_check.check(self.store, [lesson], None, log=lambda *_: None),
                         {"time": unittest.mock.ANY, "kept": [], "retired": []})


if __name__ == "__main__":
    unittest.main()
