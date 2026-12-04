"""speech/voices.py: telling people by their voice, learning voices only from someone the camera sees."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from somni_studio.mind.speakers import Speakers
from somni_studio.speech import voices as V

RNG = np.random.default_rng(3)


def voice():
    v = RNG.normal(size=512)
    return v / np.linalg.norm(v)


def near(base, sim):
    o = RNG.normal(size=512)
    o -= o.dot(base) * base
    o /= np.linalg.norm(o)
    return sim * base + np.sqrt(1 - sim * sim) * o


class Printer:
    """Hands out (whole, windows) for each utterance."""
    def __init__(self):
        self.queue = []

    def available(self):
        return True

    def utterance(self, audio):
        whole, windows = self.queue.pop(0)
        return whole, windows


class Clock:
    t = 1000.0

    def __call__(self):
        return self.t


class VoiceWatchTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.clock = Clock()
        self.printer = Printer()
        self.seen = []
        self.voices = V.Voices(Path(self.dir.name) / "voices.json", self.clock)
        self.watch = V.VoiceWatch(self.printer, self.voices, seen=lambda: list(self.seen), clock=self.clock)
        self.me = voice()

    def tearDown(self):
        self.dir.cleanup()

    def hear(self, vec, windows=None):
        self.printer.queue.append((vec, windows or [vec, vec]))
        self.clock.t += 5
        return self.watch.hear(np.zeros(16000))

    def test_learned_from_the_camera_then_known_without_it(self):
        self.seen = [("the user", True)]
        for sim in (0.95, 0.9, 0.93):
            self.hear(near(self.me, sim))
        self.assertGreaterEqual(len(self.voices.people["the user"]), 2)
        self.seen = []
        r = self.hear(near(self.me, 0.92))
        self.assertEqual(r["who"], "the user")
        self.assertEqual(V.Voices(Path(self.dir.name) / "voices.json").known(), ["the user"], "kept on disk")

    def test_a_different_voice_while_the_user_is_seen_is_not_learned_as_them(self):
        self.seen = [("the user", True)]
        for sim in (0.95, 0.9, 0.93, 0.94):
            self.hear(near(self.me, sim))
        before = len(self.voices.people["the user"])
        r = self.hear(voice())                    # a video on the phone, someone off camera
        self.assertIsNone(r["who"])
        self.assertEqual(len(self.voices.people["the user"]), before)

    def test_two_voices_in_one_utterance_are_noticed_and_not_learned(self):
        self.seen = [("the user", True)]
        other = voice()
        r = self.hear(self.me, windows=[self.me, self.me, other, other])
        self.assertEqual(r["voices"], 2)
        self.assertNotIn("the user", self.voices.people)
        self.assertIn("more than one voice", V.voice_note(r))

    def test_scores_are_kept_for_setting_the_threshold(self):
        self.seen = [("the user", True)]
        self.hear(self.me)
        self.hear(near(self.me, 0.9))
        self.assertEqual(self.voices.scores[-1]["known"], "the user")
        self.assertGreater(self.voices.scores[-1]["score"], 0.85)

    def test_a_result_belongs_only_to_the_request_that_follows_it(self):
        self.seen = [("Sam", False)]
        self.hear(self.me)
        self.assertIsNotNone(self.watch.latest())
        self.clock.t += V.FRESH_S + 1
        self.assertIsNone(self.watch.latest())


class SpeakersByVoiceTest(unittest.TestCase):
    def test_a_known_voice_names_the_speaker_and_the_users_voice_takes_the_conversation_back(self):
        heard = {"r": {"who": "Sam"}}
        clock = Clock()
        sp = Speakers(None, clock, voice=lambda: heard["r"])
        self.assertEqual(sp.resolve("what time is it"), ("Sam", "recognised by voice"))
        heard["r"] = {"who": "the user"}
        self.assertIsNone(sp.resolve("and tomorrow?"))
        heard["r"] = {"who": None}
        self.assertIsNone(sp.resolve("hmm"), "no known voice: the old order decides")
        self.assertEqual(sp.resolve("this is Alex here"), ("Alex", "they said so"), "their own words come first")


class WindowsTest(unittest.TestCase):
    def test_voices_in(self):
        a, b = voice(), voice()
        self.assertEqual(V.voices_in([a, near(a, 0.95), near(a, 0.93)]), 1)
        self.assertEqual(V.voices_in([a, a, b]), 2)


if __name__ == "__main__":
    unittest.main()
