"""Abstain questions are built in code (2026-12-07): never cut off, never about the user's real kind of facts."""
import re
import unittest
from types import SimpleNamespace

from sleepai.models.llm import LLMTeacher


class AbstainQuestionsTest(unittest.TestCase):
    def test_as_many_as_asked_without_the_teacher(self):
        t = LLMTeacher(url="x")
        t._chat = lambda *a, **k: self.fail("the teacher is not asked")
        mems = [SimpleNamespace(summary=f"The door code of the user's gym is {i}.") for i in range(5)]
        got = t.abstain_questions(mems, 120)
        self.assertEqual(len(got), 120)
        self.assertEqual(len(set(got)), 120)
        # every subject has an invented name with a number
        self.assertTrue(all(re.search(r"[A-Z][a-z]+-\d\d", q) for q in got))
        self.assertTrue(any("door code" in q for q in got))          # the kinds of details the user's memories hold

    def test_stable_for_the_same_night(self):
        t = LLMTeacher(url="x")
        mems = [SimpleNamespace(summary="The port of server a is 1.")]
        self.assertEqual(t.abstain_questions(mems, 10), t.abstain_questions(mems, 10))


if __name__ == "__main__":
    unittest.main()
