"""W8 (docs/sentient-design.md): learned emotion concepts, tone of voice, camera reflexes."""
from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from somni_studio.mind.camera import EVERY_S, WebcamPresence
from somni_studio.workspace.concepts import MIN_SAMPLES, Concepts, kmeans
from somni_studio.workspace.tone import MIN_UTTERANCES, SR, Tone, features

from .fakes import factory
from .helpers import HomeTestCase


class ConceptsTest(unittest.TestCase):
    def test_too_few_moments_keep_nothing(self):
        c = Concepts()
        for _ in range(MIN_SAMPLES - 1):
            c.record({"valence": 0.1, "arousal": 0.2, "confidence": 0.6}, 1.0)
        out = c.fit()
        self.assertFalse(out["kept"])
        self.assertEqual(c.concepts, [])

    def test_states_that_predict_reactions_become_concepts(self):
        rng = random.Random(1)
        c = Concepts()
        for i in range(120):
            if i % 2:       # tense: low valence, high alertness -> acts land badly
                mood = {"valence": -0.5 + rng.uniform(-0.1, 0.1), "arousal": 0.8 + rng.uniform(-0.1, 0.1),
                        "confidence": 0.4}
                c.record(mood, -1.0 if rng.random() < 0.9 else 1.0, "a tool failed")
            else:           # easy: good valence, calm -> acts land well
                mood = {"valence": 0.5 + rng.uniform(-0.1, 0.1), "arousal": 0.2 + rng.uniform(-0.1, 0.1),
                        "confidence": 0.7}
                c.record(mood, 1.0 if rng.random() < 0.9 else -1.0, "thanked")
        out = c.fit()
        self.assertTrue(out["kept"], out)
        self.assertGreater(out["accuracy"], out["base"])
        now = c.current({"valence": -0.5, "arousal": 0.8, "confidence": 0.4})
        self.assertIn("low valence", now["name"])
        self.assertIn("a tool failed", now["name"])
        self.assertLess(now["good_share"], 0.3)

    def test_states_that_predict_nothing_are_not_kept(self):
        rng = random.Random(2)
        c = Concepts()
        for _ in range(200):
            mood = {"valence": rng.uniform(-1, 1), "arousal": rng.uniform(0, 1), "confidence": rng.uniform(0, 1)}
            c.record(mood, rng.choice([-1.0, 1.0]))
        self.assertFalse(c.fit()["kept"])
        self.assertEqual(c.concepts, [])

    def test_it_survives_a_restart(self):
        with tempfile.TemporaryDirectory() as d:
            c = Concepts(Path(d) / "c.json")
            c.record({"valence": 0.1, "arousal": 0.2, "confidence": 0.6}, 1.0)
            c.save()
            self.assertEqual(len(Concepts(Path(d) / "c.json").log), 1)

    def test_kmeans_finds_two_blobs(self):
        pts = [(0.0, 0.0, 0.0)] * 10 + [(1.0, 1.0, 1.0)] * 10
        centres = sorted(kmeans(pts, 2))
        self.assertEqual(centres, [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)])


def voice(seconds=2.0, f0=150.0, amp=0.1, wobble=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(SR * seconds)) / SR
    pitch = f0 * (1 + wobble * np.sin(2 * np.pi * 1.5 * t))
    phase = 2 * np.pi * np.cumsum(pitch) / SR
    return (amp * np.sin(phase) + 0.002 * rng.standard_normal(len(t))).astype(np.float32)


class ToneTest(unittest.TestCase):
    def test_features_read_loudness_pace_and_pitch(self):
        quiet = features(voice(amp=0.02), 4)
        loud = features(voice(amp=0.3), 4)
        self.assertGreater(loud["loudness"], quiet["loudness"] + 15)
        self.assertAlmostEqual(features(voice(), 8)["pace"], 4.0, delta=0.5)
        self.assertGreater(features(voice(wobble=0.2), 4)["pitch_spread"], features(voice(), 4)["pitch_spread"] + 1)

    def test_silence_is_no_reading(self):
        self.assertIsNone(features(np.zeros(SR, dtype=np.float32), 0))

    def test_no_reading_until_it_knows_the_usual_voice(self):
        tone = Tone()
        for i in range(MIN_UTTERANCES):
            self.assertIsNone(tone.hear(voice(seed=i), "turn the lights on please"))
        self.assertIsNotNone(tone.hear(voice(seed=9), "turn the lights on please"))

    def test_louder_and_faster_than_usual_reads_as_animated(self):
        tone = Tone()
        for i in range(30):
            tone.hear(voice(amp=0.05 + 0.005 * (i % 3), seed=i), "turn the lights on please")
        usual = tone.hear(voice(amp=0.055, seed=99), "turn the lights on please")
        self.assertEqual(usual["words"], "as usual")
        loud = tone.hear(voice(amp=0.4, wobble=0.15, seed=100), "turn the lights on please right now come on now")
        self.assertGreater(loud["energy"], usual["energy"])
        self.assertIn("animated", loud["words"])


class CameraPaceTest(unittest.TestCase):
    def test_pace_shortens_the_wait_within_bounds(self):
        cam = WebcamPresence(lambda: "")
        self.assertEqual(cam.next_in(), EVERY_S)
        cam.pace = lambda: 0.5
        self.assertEqual(cam.next_in(), max(10.0, EVERY_S * 0.5))
        cam.pace = lambda: 0.01
        self.assertEqual(cam.next_in(), 10.0)
        cam.pace = lambda: 1 / 0
        self.assertEqual(cam.next_in(), EVERY_S)


class WiringTest(HomeTestCase):
    """The workspace service with W8 on: a camera sense reaches the stage at once; tone moves arousal, not valence."""

    def setUp(self):
        super().setUp()
        from fastapi.testclient import TestClient

        from somni_studio.api.app import create_app
        self.client = TestClient(create_app(self.settings, self.root / "studio.json", provider_factory=factory(),
                                            data_dir=self.root / "data"))
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        super().tearDown()

    def test_reflex_and_tone(self):
        from somni_studio.mind.journal import Event
        r = self.client.put("/api/settings", json={"workspace": {"enabled": True, "reflexes": True, "tone": True,
                                                                 "tick_s": 60}})
        self.assertEqual(r.status_code, 200, r.text)
        ws = self.client.app.state.studio.workspace
        ws.reflex(Event("sense", "pc.camera.onn", "movement seen by the camera", "tool"))
        ws.reflex(Event("sense", "pc.mic.x", "a sound", "tool"))
        with ws._lock:
            keys = list(ws.pending)
        reflexes = [k for k in keys if k.startswith("reflex:")]
        self.assertEqual(len(reflexes), 1, keys)
        valence = ws.affect.levels["valence"]
        for i in range(MIN_UTTERANCES + 10):
            ws.heard(voice(amp=0.05, seed=i), "turn the lights on")
        reading = ws.heard(voice(amp=0.5, wobble=0.2, seed=50), "turn the lights on right now come on quick")
        self.assertIsNotNone(reading)
        self.assertAlmostEqual(ws.affect.levels["valence"], valence, places=2)
        state = self.client.get("/api/workspace").json()
        self.assertTrue(state["tone"]["ready"])
        self.assertIn("concepts", state)


if __name__ == "__main__":
    unittest.main()
