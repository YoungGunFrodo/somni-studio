"""Training questions that give a sentence answer away are dropped; with ProbeCache(fair=True) every probe is one a
model could pass with the memory in front of it (added in Somni Studio's copy, 2026-12-02; were runtime patches)."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from sleepai.memory.store import Memory
from sleepai.sleep import consolidation
from sleepai.sleep.evaluation import PROBE_VERSION, ProbeCache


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


class StalePairsTest(unittest.TestCase):
    """Pairs written by an older teacher prompt are written again when their memory is learned (again), and kept for
    replay (consolidation.PAIRS_VERSION; sleep 13, 2026-12-20)."""

    def test_old_pairs_rewritten_only_when_learned_tonight(self):
        import json
        calls = []

        class Teacher:
            def training_pairs(self, m, n):
                calls.append(m.id)
                return [["Can you tell me the name of my friend?", "The user's friend is named Sam."]]
        with tempfile.TemporaryDirectory() as d:
            key = "m1|The user's friend is named Sam."
            (Path(d) / "training_pairs.json").write_text(json.dumps(
                {key: [["Who is the user's friend?", "The user's friend is named Sam."]]}), encoding="utf-8")
            system = SimpleNamespace(home=Path(d), teacher=Teacher(),
                                     config=SimpleNamespace(sleep=SimpleNamespace(paraphrases_per_memory=6)))
            m = SimpleNamespace(id="m1", value="The user's friend is named Sam.", key="user/friend-name")
            old = consolidation._teacher_pairs(system, m, 6)
            self.assertEqual(old[0][0], "Who is the user's friend?", "replay keeps its pairs")
            self.assertEqual(calls, [])
            new = consolidation._teacher_pairs(system, m, 6, fresh=True)
            self.assertEqual(new[0][0], "Can you tell me the name of my friend?")
            consolidation._teacher_pairs(system, m, 6, fresh=True)
            self.assertEqual(calls, ["m1"], "written once, then cached at the new version")
            saved = json.loads((Path(d) / "training_pairs.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["_v"][key], consolidation.PAIRS_VERSION)


class FitsTest(unittest.TestCase):
    """Generate, then check (llm.FITS_PROMPT): questions the memory does not answer are dropped."""

    def teacher(self, reply):
        from sleepai.models.llm import LLMTeacher
        t = LLMTeacher.__new__(LLMTeacher)
        t._chat = lambda messages, temperature=0.2, max_tokens=512: reply
        return t

    def test_judged_no_is_dropped_and_a_broken_check_keeps_all(self):
        m = SimpleNamespace(summary="The preferred name of the user is sir.")
        qs = ["What should I call you?", "How should you address me?"]
        self.assertEqual(self.teacher('["no", "yes"]')._fits(m, qs), [False, True])
        self.assertEqual(self.teacher('["yes"]')._fits(m, qs), [True, True])        # wrong length: unchecked
        self.assertEqual(self.teacher("not json")._fits(m, qs), [True, True])


class FairProbesTest(unittest.TestCase):
    def setUp(self):
        fact = "Somni is connected to Home Assistant."
        self.m = SimpleNamespace(id="m1", key="somni/links", value=fact, summary=fact, status="active",
                                 strength=1.0, type="fact")
        self.cached = [{"memory_id": "m1", "question": "Is there a way for Somni to talk to Home Assistant?",
                        "answer": fact, "kind": "use", "v": PROBE_VERSION}]       # written by the current prompt

        class Teacher:
            def _chat(self, messages, temperature=0.2, max_tokens=512):
                if messages[0]["role"] == "user":            # asked for direct questions
                    return '["What is Somni connected to?", "Which home system is Somni linked with?"]'
                q = messages[-1]["content"]
                return "Yes, it can." if "talk to" in q else "Somni is connected to Home Assistant."
        self.teacher = Teacher()

    def test_old_prompt_rewritten_until_learned(self):
        """Probes from before llm.SPEAKERS are rewritten while the memory is unlearned, kept once it is learned."""
        old = [{**self.cached[0], "v": 1}]

        class T:
            def probes(self, memory):
                from sleepai.models.base import Probe
                return [Probe("m1", "What is Somni linked to?", memory.value, kind="use")]
        cache = ProbeCache(None)
        cache.data = {"m1": list(old)}
        self.assertEqual([p["question"] for p in cache.get(T(), self.m)], ["What is Somni linked to?"])
        learned = SimpleNamespace(**{**vars(self.m), "consolidated_in": ["ckpt-0004"]})
        cache.data = {"m1": list(old)}
        self.assertEqual(cache.get(T(), learned), old)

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

    def test_wrong_voice_probes_are_dropped_fallbacks_included(self):
        """Every probe passes the teacher's who-speaks check (llm.FITS_PROMPT), the direct fallback ones too
        (PROBE_VERSION 3; sleep 13 graded "How do you prefer to be called?" -> "sir")."""
        base = self.teacher

        class Judging(type(base)):
            def _fits(self, memory, qs):
                return ["Which home system" not in q and "talk to" not in q for q in qs]
        cache = ProbeCache(None, fair=True)
        cache.data = {"m1": list(self.cached)}
        got = cache.get(Judging(), self.m)
        self.assertEqual([p["question"] for p in got], ["What is Somni connected to?"])


if __name__ == "__main__":
    unittest.main()
