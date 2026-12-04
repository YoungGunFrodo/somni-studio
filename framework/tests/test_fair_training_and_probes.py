"""Training questions that give a sentence answer away are dropped; with ProbeCache(fair=True) every probe is one a
model could pass with the memory in front of it (added in Somni Studio's copy, 2026-12-02; were runtime patches)."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from sleepai.memory.store import Memory
from sleepai.sleep import consolidation
from sleepai.sleep.evaluation import ProbeCache


class GiveawayTest(unittest.TestCase):
    def test_questions_that_name_a_sentence_answer_are_dropped(self):
        value = "The user's friend is named Sam."
        pairs = [["What's the name of the user's friend?", value],
                 ["I know the user has a friend named Sam. What's the name of that friend?", value],
                 ["Can you tell me who the user's friend is called?", value]]

        class Teacher:
            def training_pairs(self, m, n):
                return pairs
        with tempfile.TemporaryDirectory() as d:
            system = SimpleNamespace(home=Path(d), teacher=Teacher(),
                                     config=SimpleNamespace(sleep=SimpleNamespace(paraphrases_per_memory=6)))
            friend = Memory(key="user/friend-name", type="fact", summary=value, value=value,
                            strength="user-confirmed", sources=["t"])
            friend.id = "m1"
            kept = [q for q, _a in consolidation._teacher_pairs(system, friend, 6)]
            self.assertEqual(len(kept), 2)
            self.assertTrue(all("Sam" not in q for q in kept))
            port = Memory(key="server-orion/port", type="fact", summary="8042", value="8042",
                          strength="user-confirmed", sources=["t"])
            port.id = "m2"
            pairs[:] = [["What port does orion use?", "8042"]]
            self.assertEqual(len(consolidation._teacher_pairs(system, port, 6)), 1, "short values: as before")


class FairProbesTest(unittest.TestCase):
    def setUp(self):
        fact = "Somni is connected to Home Assistant."
        self.m = SimpleNamespace(id="m1", key="somni/links", value=fact, summary=fact, status="active",
                                 strength=1.0, type="fact")
        self.cached = [{"memory_id": "m1", "question": "Is there a way for Somni to talk to Home Assistant?",
                        "answer": fact, "kind": "use"}]

        class Teacher:
            def _chat(self, messages, temperature=0.2, max_tokens=512):
                if messages[0]["role"] == "user":            # asked for direct questions
                    return '["What is Somni connected to?", "Which home system is Somni linked with?"]'
                q = messages[-1]["content"]
                return "Yes, it can." if "talk to" in q else "Somni is connected to Home Assistant."
        self.teacher = Teacher()

    def test_off_by_default(self):
        cache = ProbeCache(None)
        cache.data = {"m1": list(self.cached)}
        self.assertEqual(cache.get(self.teacher, self.m), self.cached)

    def test_a_probe_that_fails_with_the_memory_in_front_is_replaced(self):
        heard = []
        cache = ProbeCache(None, fair=True, notify=lambda **d: heard.append(d))
        cache.data = {"m1": list(self.cached)}
        got = cache.get(self.teacher, self.m)
        self.assertEqual([p["question"] for p in got],
                         ["What is Somni connected to?", "Which home system is Somni linked with?"])
        self.assertTrue(all(p["fair"] for p in got))
        self.assertIs(cache.get(self.teacher, self.m), got, "checked once: the next get returns the cache")
        self.assertEqual(heard, [{"memory": "m1", "kept": 2, "of": 1}])


if __name__ == "__main__":
    unittest.main()
