"""workspace W2: affect by appraisal, the dials, reactions with prediction error and credit by trace."""
import tempfile
import unittest
from pathlib import Path

from somni_studio.workspace.affect import Affect, dials
from somni_studio.workspace.core import Broadcast, Proposal, Workspace
from somni_studio.workspace.feelings import AffectCenter
from somni_studio.workspace.reactions import Reactions, words_reaction


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


class AffectTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.a = Affect(None, clock=self.clock)

    def test_failures_lower_mood_and_confidence_then_relax(self):
        rest = dict(self.a.levels)
        for _ in range(3):
            self.a.appraise("blocked", 1.0, "the weather tool failed")
        self.assertLess(self.a.levels["valence"], rest["valence"] - 0.5)
        self.assertLess(self.a.levels["confidence"], rest["confidence"])
        self.clock.t += 12 * 3600                      # valence half-life 2 h
        self.a.relax()
        self.assertAlmostEqual(self.a.levels["valence"], rest["valence"], delta=0.02)
        self.assertEqual(self.a.snapshot()["recent"][0]["cause"], "the weather tool failed")

    def test_levels_stay_in_bounds(self):
        for _ in range(50):
            self.a.appraise("surprise", 1.0)
            self.a.appraise("welcome", 1.0)
        self.assertLessEqual(self.a.levels["arousal"], 1.0)
        self.assertLessEqual(self.a.levels["valence"], 1.0)

    def test_sensitivity_learns_within_bounds(self):
        for _ in range(200):
            self.a.learn("surprise", False)
        self.assertEqual(self.a.sensitivity["surprise"], 0.3)

    def test_saved_and_read_back(self):
        with tempfile.TemporaryDirectory() as d:
            a = Affect(Path(d) / "a.json", clock=self.clock)
            a.appraise("unwelcome", 1.0, kind="remark:tell")
            a.save()
            b = Affect(Path(d) / "a.json", clock=self.clock)
            self.assertAlmostEqual(b.levels["valence"], a.levels["valence"])
            self.assertIn("remark:tell", b.kind_confidence)

    def test_dials(self):
        calm = dials({"valence": 0.3, "arousal": 0.1, "confidence": 0.9})
        shaken = dials({"valence": -0.6, "arousal": 0.8, "confidence": 0.2})
        self.assertGreater(shaken["patience"], calm["patience"])        # unsure: waits longer before speaking
        self.assertGreater(shaken["learning_rate"], calm["learning_rate"])
        still = {"valence": 0.0, "arousal": 0.0, "confidence": 0.5}
        self.assertGreater(dials(still, user_present=True)["alertness"], dials(still)["alertness"])


class ReactionsTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.affect = Affect(None, clock=self.clock)
        self.r = Reactions(self.affect, None, clock=self.clock, learning_rate=lambda: 1.0)

    def test_the_worked_example_talking_while_gaming(self):
        """Somni speaks while the user is gaming, expecting it to be fine; the user says "not now, shut up"."""
        self.r.acted("q1", "remark:tell", 2 * 0.8 - 1, "gaming|evening", text="Your package arrived, sir.")
        before = (self.affect.levels["valence"], self.affect.confidence_for("remark:tell"))
        self.clock.t += 20
        reaction = self.r.from_words("not now, shut up")
        self.assertEqual(reaction.target, "timing")
        self.assertLess(self.affect.levels["valence"], before[0])
        self.assertLess(self.affect.confidence_for("remark:tell"), before[1])
        seen = self.r.similar_moments("gaming|evening", "remark")
        self.assertEqual(seen["n"], 1)
        self.assertLess(seen["mean"], 0)
        self.assertIn("gaming", self.r.pending_notes[0])          # it reaches the stage as a lesson of the moment

    def test_an_expected_thanks_teaches_less_than_a_surprising_one(self):
        a1, a2 = Affect(None, clock=self.clock), Affect(None, clock=self.clock)
        r1 = Reactions(a1, None, clock=self.clock, learning_rate=lambda: 1.0)
        r2 = Reactions(a2, None, clock=self.clock, learning_rate=lambda: 1.0)
        r1.acted("x", "answer", 0.6, "using the PC|morning", ("content",))
        r2.acted("x", "answer", -0.6, "using the PC|morning", ("content",))
        r1.from_words("thanks")
        r2.from_words("thanks")
        self.assertGreater(a2.levels["valence"], a1.levels["valence"])     # bigger prediction error, bigger step

    def test_blame_goes_to_the_matching_and_recent_act(self):
        self.r.acted("old", "remark:tell", 0.0, "away|morning", ("timing",))
        self.clock.t += 1800
        self.r.acted("new", "remark:tell", 0.0, "using the PC|morning", ("timing",))
        self.r.acted("ans", "answer", 0.0, "using the PC|morning", ("content",))
        self.r.from_words("not now")
        credited = self.r.history[-1][1]
        shares = {a: s for a, _, s in credited}
        self.assertNotIn("ans", shares)                                    # "not now" is about timing, not content
        self.assertGreater(shares["new"], shares["old"] * 5)

    def test_words_count_only_after_somni_acted(self):
        self.assertIsNone(self.r.from_words("thanks"))

    def test_ledger_signals(self):
        self.r.acted("q", "remark:ask", 0.0, "seen|evening")
        self.assertEqual(self.r.from_ledger("remark_disliked").target, "timing")
        self.assertIsNone(self.r.from_ledger("prediction_hit"))

    def test_word_reading(self):
        self.assertIsNone(words_reaction("what's the weather"))
        self.assertEqual(words_reaction("That's wrong")[2], "content")
        self.assertGreater(words_reaction("perfect, thank you")[0], 0)
        self.assertLess(words_reaction("please be quiet")[0], 0)


class AffectCenterTest(unittest.TestCase):
    def test_broadcasts_are_appraised_and_strong_reactions_reach_the_stage(self):
        clock = Clock()
        affect = Affect(None, clock=clock)
        reactions = Reactions(affect, None, clock=clock, learning_rate=lambda: 1.0)
        c = AffectCenter(affect, reactions)
        v0 = affect.levels["valence"]
        b = Broadcast(1, clock.t, Proposal("senses", "event", "tool-failed weather: timeout", 0.9,
                                            data={"event_kind": "tool-failed", "surprise": 0.9}), 0.9, [])
        c.receive(b)
        self.assertLess(affect.levels["valence"], v0)
        self.assertGreater(affect.levels["arousal"], 0.2)
        reactions.acted("q", "remark:tell", 0.6, "gaming|evening")
        reactions.from_words("shut up")
        ws = Workspace([c], clock=clock)
        self.assertEqual(ws.tick().item.kind, "reaction")
        self.assertIn("dials", c.state())


if __name__ == "__main__":
    unittest.main()
