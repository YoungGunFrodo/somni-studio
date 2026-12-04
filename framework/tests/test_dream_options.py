"""Dreaming options (SleepConfig dream_grading, dream_answers, dream_keep_rounds, dream_mixed): added in Somni
Studio's copy, 2026-12-02 (were runtime patches there). Defaults keep the framework as it was."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from sleepai.config import SleepConfig
from sleepai.models.base import Answer, TrainingExample
from sleepai.sleep import dreaming


class GradingTest(unittest.TestCase):
    def test_a_sentence_memory_by_coverage_a_short_value_exactly(self):
        friend = SimpleNamespace(id="f", key="user/friend", value="The user's friend is named Sam.", type="fact")
        room = SimpleNamespace(id="r", key="light/room", value="office room", type="fact")
        self.assertFalse(dreaming.dream_right(friend, "q", "Your friend is named Sam, sir."), "exact by default")
        self.assertTrue(dreaming.dream_right(friend, "q about user friend", "Your friend is named Sam, sir.",
                                             "coverage"), "right, in other words")
        self.assertFalse(dreaming.dream_right(room, "q", "It is in the office.", "coverage"), "a short value: exact")
        self.assertFalse(dreaming.dream_right(friend, "q", "Your friend is Sam.", "coverage"))


class SentencesTest(unittest.TestCase):
    def test_a_miss_trains_the_teachers_full_answer_in_turn(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "training_pairs.json").write_text(json.dumps({
                "m1|in ten minutes": [["When is the pizza coming?", "The pizza is coming in ten minutes."],
                                      ["What did I say about dinner?", "in ten minutes"],
                                      ["Is it in ten minutes?", "in ten minutes"]],        # an echo: left out
                "m2|bad": ["not a pair"]}), encoding="utf-8")
            pick = dreaming._sentence_pairs(SimpleNamespace(home=Path(d)))
            self.assertEqual(pick("m1", "in ten minutes"),
                             ("When is the pizza coming?", "The pizza is coming in ten minutes."))
            self.assertEqual(pick("m1", "in ten minutes")[0], "What did I say about dinner?", "the next pair")
            self.assertEqual(pick("m1", "in ten minutes")[0], "When is the pizza coming?", "the echo is never used")
            self.assertIsNone(pick("m2", "bad"), "no usable pair: the framework's example stays")


class KeptRoundsTest(unittest.TestCase):
    def test_a_round_that_makes_answers_worse_is_undone(self):
        mem = SimpleNamespace(id="m1", key="user/friend", value="The user's friend is named Sam.", type="fact")
        good = {"experts-1": True, "experts-2": False}           # round 1 helped, round 2 broke recall

        class Student:
            adapter_dir = "experts-0"

            def answer_many(self, qs):
                said = "Your friend is named Sam." if good.get(self.adapter_dir) else "I don't know."
                return [Answer(said, said, 1.0) for _ in qs]

        class Trainer:
            n = 0

            def train(self, student, data, epochs=1):
                Trainer.n += 1
                student.adapter_dir = f"experts-{Trainer.n}"
                return {"steps": 1}
        heard = []
        system = SimpleNamespace(trainer=Trainer(), teacher=None, store=SimpleNamespace(get=lambda i: mem))
        cfg = SleepConfig(dream_keep_rounds=True)
        data = [TrainingExample("q", "Sam", 1.5, "dream", "m1")]
        student = Student()
        with mock.patch.object(dreaming, "_dream_questions", lambda t, ms, n: [(m, "Who is my friend?") for m in ms]):
            first = dreaming._train_round(system, student, data, cfg, "coverage", lambda s, **d: heard.append(s))
            self.assertEqual(student.adapter_dir, "experts-1", "round 1 answered better: kept")
            second = dreaming._train_round(system, student, data, cfg, "coverage", lambda s, **d: heard.append(s))
        self.assertNotIn("undone", first)
        self.assertTrue(second["undone"])
        self.assertEqual(student.adapter_dir, "experts-1", "round 2 answered worse: back to round 1's adapter")
        self.assertEqual(heard, ["round-kept", "round-undone"])

    def test_off_by_default(self):
        calls = []
        system = SimpleNamespace(trainer=SimpleNamespace(train=lambda s, d, epochs=1: calls.append(epochs) or "t"))
        self.assertEqual(dreaming._train_round(system, None, [], SleepConfig(), "exact", None), "t")
        self.assertEqual(len(calls), 1)


class MixedTest(unittest.TestCase):
    def test_each_memory_gets_a_question_that_needs_another_one_too(self):
        def mem(key, value):
            return SimpleNamespace(id=key, key=key, value=value, summary=value)
        a, b = mem("sam/dog", "Rex"), mem("user/home", "Springfield")
        replies = iter(['["What is the dog called of the man whose friend lives in Springfield?"]',
                        '["Where does the user live, who is friends with Rex\'s owner? Springfield"]'])
        teacher = SimpleNamespace(_chat=lambda msgs, temperature=0.0: next(replies))
        got = dreaming._mixed_questions(teacher, [a, b], np.random.default_rng(1))
        self.assertEqual(len(got), 1, "the one naming its own answer is dropped")
        self.assertIs(got[0][0], a)
        self.assertEqual(dreaming._mixed_questions(teacher, [a], np.random.default_rng(1)), [], "needs two")


if __name__ == "__main__":
    unittest.main()
