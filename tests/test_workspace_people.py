"""workspace W5: a model of everyone Somni knows, calibrated confidence, and the life story chapter."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from somni_studio.mind.journal import Event, Journal
from somni_studio.workspace.core import Broadcast, Proposal
from somni_studio.workspace.people import USER, PeopleCenter
from somni_studio.workspace.selfmodel import Calibration, chapter


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def person(pid, number, name="", last_seen=0.0, visits=()):
    return SimpleNamespace(id=pid, number=number, name=name, label=name or f"unnamed person {number}",
                           confirmed=bool(name), last_seen=last_seen, visits=[list(v) for v in visits],
                           merged_into="")


class PeopleTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.people = [person("p1", 1, "Sam", last_seen=self.clock.t - 60,
                              visits=[(self.clock.t - d * 86400, self.clock.t - d * 86400 + 600) for d in range(5)]),
                       person("p2", 2)]
        self.mems = {"sam": [("m9", "Sam is the user's brother."), ("m8", "Sam likes the Chiefs.")],
                     USER: [("u1", "The user wants to be called sir.")]}
        self.primed = []
        self.mood = {"valence": 0.6}
        self.c = PeopleCenter(lambda: self.people, lambda label: self.mems.get(label.lower(), []),
                              mood=lambda: self.mood, user_mood=lambda: {"reading": "pleased"},
                              prime=self.primed.append, clock=self.clock)
        self.c.update(self.clock.t)

    def test_a_model_per_person_and_the_user(self):
        models = {m["id"]: m for m in self.c.state()["people"]}
        sam = models["p1"]
        self.assertTrue(sam["present"])
        self.assertEqual(sam["memory_count"], 2)
        self.assertEqual(sam["visits"], 5)
        self.assertTrue(sam["usual_hours"])
        self.assertEqual(models["p2"]["memory_count"], 0)            # unnamed: nothing tied to them yet
        self.assertEqual(models[USER]["mood"]["reading"], "pleased")
        self.assertEqual(models[USER]["memories"][0]["text"], "The user wants to be called sir.")

    def test_the_users_own_face_is_the_user_not_a_second_person(self):
        self.people.append(person("p3", 3, "the user", last_seen=self.clock.t - 30, visits=[(self.clock.t - 600, self.clock.t)]))
        self.clock.t += 120
        self.c.update(self.clock.t)
        models = {m["id"]: m for m in self.c.state()["people"]}
        self.assertNotIn("p3", models)
        self.assertTrue(models[USER]["present"])
        self.assertEqual(models[USER]["visits"], 1)
        self.assertEqual(models[USER]["mood"]["reading"], "pleased")

    def test_recognised_primes_their_memories_and_proposes_what_is_known(self):
        b = Broadcast(1, self.clock.t, Proposal("senses", "event", "sense: Sam arrived at the camera", 0.8), 0.8, [])
        self.c.receive(b)
        self.assertIn("Sam is the user's brother.", self.primed[0])
        [p] = self.c.propose(self.clock.t)
        self.assertIn("about Sam", p.content)
        self.assertGreater(self.c.relations["p1"], 0)                 # a good moment with them

    def test_a_deleted_person_is_forgotten(self):
        self.c.relations["p2"] = 0.4
        self.people = [p for p in self.people if p.id != "p2"]
        self.c._read_at = -1e18
        self.c.update(self.clock.t)
        self.assertNotIn("p2", self.c.relations)
        self.assertNotIn("p2", {m["id"] for m in self.c.state()["people"]})


class CalibrationTest(unittest.TestCase):
    def test_brier_by_kind(self):
        c = Calibration(None, clock=Clock())
        for i in range(10):
            c.predict(f"t{i}", "tool:weather", 0.9)
            c.outcome(f"t{i}", True)
        c.predict("a", "answer", 0.9)
        c.outcome("a", False)
        snap = c.snapshot()
        self.assertAlmostEqual(snap["by_kind"]["tool:weather"]["brier"], 0.01, places=3)
        self.assertAlmostEqual(snap["by_kind"]["answer"]["brier"], 0.81, places=3)
        self.assertEqual(snap["n"], 11)
        self.assertIsNone(c.outcome("never-predicted", True))


class ChapterTest(unittest.TestCase):
    def test_written_from_what_happened(self):
        clock = Clock()
        with tempfile.TemporaryDirectory() as d:
            j = Journal(Path(d) / "j.db", clock=clock)
            try:
                since = clock.t - 3600
                for i in range(3):
                    j.add_event(Event("request", "", f"q{i}", "user", ts=clock.t - 100 + i))
                j.add_event(Event("tool-failed", "web", "timeout", "tool", failure=True, ts=clock.t - 50))
                marks = [{"ts": clock.t - 10, "valence": -0.9, "strength": 0.8, "text": "The news is in.",
                          "context": "gaming|evening"}]
                text = chapter(j, {"by_signal": {"remark_disliked": {"count": 1}}}, marks, since, clock.t)
            finally:
                j.close()
        self.assertIn("3 conversation turns", text)
        self.assertIn("1 tool use (1 failed)", text)
        self.assertIn("gaming|evening", text)


if __name__ == "__main__":
    unittest.main()
