"""Look-up memories and plain-English probes (sleepai/lookup.py, user-approved 2026-11-22)."""
import json
import unittest

from sleepai.lookup import answers_cover, gives_away, graded_by_coverage, is_lookup
from sleepai.memory.store import Memory
from sleepai.models.llm import LLMTeacher, fallback_question, leaks_answer
from sleepai.sleep import consolidation as C
from sleepai.sleep.evaluation import ProbeCache, prepared
from tests.helpers import TempDirCase, fact, toy_system

MUSIC = ("How to play music or the radio on a speaker or display: play_music with the genre or station and "
         "the speaker; pause or stop it with home_control.")


def mem(key, value, type_="fact", summary=None):
    return Memory(key=key, type=type_, summary=summary or value, value=value, strength="user-confirmed",
                  sources=["test"])


class Teacher(LLMTeacher):
    """Replies in turn; the last reply repeats."""
    def __init__(self, *replies):
        super().__init__("fake")
        self.replies, self.prompts = list(replies), []

    def _chat(self, messages, temperature=0.2, max_tokens=1024):
        self.prompts.append(messages[-1]["content"])
        return json.dumps(self.replies.pop(0) if len(self.replies) > 1 else self.replies[0])


class KindsTest(unittest.TestCase):
    def test_lists_and_how_tos_are_looked_up_short_facts_are_not(self):
        self.assertTrue(is_lookup(mem("somni/how-to/music", MUSIC)))
        self.assertTrue(is_lookup(mem("user/home-devices", "WiZ 1a2b, WiZ 3c4d, Nest Hub, Roku, Home group")))
        self.assertTrue(is_lookup(mem("how/dim-lights", "home_control(light.x)", type_="skill")))
        self.assertFalse(is_lookup(mem("user/friend-name", "The user's friend is named Sam.")))
        self.assertFalse(is_lookup(mem("server-orion/port", "8042")))
        self.assertTrue(graded_by_coverage(mem("user/friend-name", "The user's friend is named Sam.")))
        self.assertFalse(graded_by_coverage(mem("server-orion/port", "8042")))


class GradingTest(unittest.TestCase):
    def cover(self, q, a, v, key):
        return answers_cover(a, v, q + " " + key.replace("/", " "))

    def test_a_sentence_value_is_graded_by_its_distinctive_words(self):
        v, k = "The user lives in Springfield, Ohio.", "user/home"
        self.assertTrue(self.cover("Where do I live?", "You live in Springfield, Ohio, sir.", v, k))
        self.assertFalse(self.cover("Where do I live?", "You live in Ohio.", v, k))
        self.assertTrue(self.cover("What should you call me?", "Sir.", "The user's preferred name is sir.",
                                   "user/preferred-name"))
        self.assertFalse(self.cover("Who is my friend?", "John.", "The user's friend is named Sam.",
                                    "user/friend-name"))

    def test_a_how_to_needs_its_tools_not_every_word(self):
        q, k = "How do I play the radio on the speaker?", "somni/how-to/music"
        self.assertTrue(self.cover(q, "Use play_music with the station; pause it with home_control.", MUSIC, k))
        self.assertFalse(self.cover(q, "Just ask me to play music.", MUSIC, k))

    def test_short_values_keep_exact_grading(self):
        self.assertTrue(answers_cover("It is 8042.", "8042"))
        self.assertFalse(answers_cover("It is 8043.", "8042"))


class LeakTest(unittest.TestCase):
    def test_sentence_values_leak_only_on_their_distinctive_words(self):
        v, k = "The user's preferred name is sir.", "user/preferred-name"
        self.assertFalse(leaks_answer("What does the user like to be called?", v, k))
        self.assertTrue(leaks_answer("Is my name sir?", v, k))
        self.assertTrue(gives_away("Do I live in Springfield?", "The user lives in Springfield, Ohio.", "user/home"))
        self.assertFalse(leaks_answer("How do I play the radio?", MUSIC, "somni/how-to/music"))

    def test_short_values_keep_the_strict_rule(self):
        self.assertTrue(leaks_answer("The code made of 9779 and nefen?", "9779-nefen"))


class PlainQuestionTest(unittest.TestCase):
    def test_a_filtered_batch_is_rewritten_in_plain_english(self):
        m = mem("user/preferred-name", "The user's preferred name is sir.")
        t = Teacher(["Is the user's name sir?"], ["Is the user's name sir?"], ["What should Somni call the user?"])
        ps = t.probes(m)
        self.assertEqual([p.question for p in ps], ["What should Somni call the user?"])
        self.assertEqual(ps[0].kind, "use")

    def test_the_template_is_the_last_resort_and_marked(self):
        m = mem("user/preferred-name", "The user's preferred name is sir.")
        ps = Teacher(["Is my name sir?"]).probes(m)
        self.assertEqual(ps[0].question, fallback_question(m))
        self.assertEqual(ps[0].kind, "template")


class ProbeCacheTest(TempDirCase):
    def test_old_template_probes_are_written_again_once(self):
        m = mem("user/preferred-name", "The user's preferred name is sir.")
        m.id = "m1"
        path = self.tmp / "probes.json"
        path.write_text(json.dumps({"m1": [{"memory_id": "m1", "question": fallback_question(m),
                                            "answer": m.value, "kind": "use"}]}), encoding="utf-8")
        cache = ProbeCache(path)
        t = Teacher(["What should Somni call the user?"])
        self.assertEqual(cache.get(t, m)[0]["question"], "What should Somni call the user?")
        n = len(t.prompts)
        cache.get(t, m)
        self.assertEqual(len(t.prompts), n, "rewritten once, then cached")

    def test_a_rewrite_that_stays_a_template_is_not_retried(self):
        m = mem("user/preferred-name", "The user's preferred name is sir.")
        m.id = "m1"
        cache = ProbeCache(self.tmp / "probes.json")
        t = Teacher(["Is my name sir?"])
        cache.get(t, m)
        n = len(t.prompts)
        cache.get(t, m)
        self.assertEqual(len(t.prompts), n)


class LookupFlowTest(TempDirCase):
    def setUp(self):
        super().setUp()
        self.system, _ = toy_system(self.tmp, lookup_practice=2)
        self.howto = self.system.store.insert(mem("somni/how-to/music", MUSIC))
        self.short = self.system.store.insert(fact("server-orion/port", "8042"))

    def test_lookup_probes_carry_wake_context_and_coverage_grading(self):
        p = {"memory_id": self.howto.id, "question": "How do I play the radio?", "answer": MUSIC}
        out = prepared(self.system.store, self.howto, [p])[0]
        self.assertEqual(out["match"], "covers")
        self.assertTrue(out["long"])
        self.assertIn(self.howto.id, [c["id"] for c in out["context"]])
        self.assertEqual(prepared(self.system.store, self.short, [p]), [p])

    def test_lookup_memories_train_only_with_their_memory_in_context(self):
        class Rich:
            def training_pairs(self, m, n):
                return [(f"q{i} {m.key}?", m.value) for i in range(n)]

            def training_questions(self, m, n):
                return [f"How do I play the radio, take {i}?" for i in range(n)]

        self.system.teacher = Rich()
        ex = C.build_examples(self.system, [self.howto, self.short], 3, "new")
        howto = [e for e in ex if e.memory_id == self.howto.id]
        self.assertEqual(len(howto), 4)                         # 2 x lookup_practice
        self.assertTrue(all(e.context for e in howto), "no bare recall of a how-to")
        self.assertTrue(any(not e.context for e in ex if e.memory_id == self.short.id))


if __name__ == "__main__":
    unittest.main()


class SelfSubjectTest(unittest.TestCase):
    def test_questions_about_the_assistant_or_the_user_need_not_name_them(self):
        from sleepai.models.llm import about_subject
        howto = mem("somni/how-to/routine", "How to make a routine: home_routine with what to do and when.")
        self.assertTrue(about_subject("How do I set up a routine for sunset?", howto))
        cafe = mem("cafe-rugorlo/access-code", "9779-nefen", summary="The access code of cafe rugorlo is 9779-nefen.")
        self.assertFalse(about_subject("What is the code of the old mill?", cafe), "other subjects still must be named")


class LookOnlyTest(TempDirCase):
    def test_lists_and_how_tos_are_never_trained_by_default(self):
        import numpy as np
        system, _ = toy_system(self.tmp)
        howto = system.store.insert(mem("somni/how-to/music", MUSIC))
        short = system.store.insert(fact("server-orion/port", "8042"))
        res = C.run_consolidation(system, 1, np.random.default_rng(0))[1]
        self.assertIn(short.id, res.new_memories)
        self.assertNotIn(howto.id, res.new_memories, "a how-to is read from memory, not trained")
