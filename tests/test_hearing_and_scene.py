"""mind/hearing.py and mind/scene.py: the kind of sound around and what is going on at the camera, as percepts."""
import unittest
from pathlib import Path
from unittest import mock

from somni_studio.mind import camera, hearing, scene


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class HearingTest(unittest.TestCase):
    def setUp(self):
        self.clock, self.said, self.sounds = Clock(), [], []
        self.ear = hearing.HearingWatch(lambda: "Mic", classify=lambda audio: self.sounds.pop(0), clock=self.clock,
                                        listen=lambda device: [0.0] * 48000,
                                        on_percept=lambda text, state: self.said.append(text))

    def hear(self, *labels):
        self.sounds.append([(x, 1.0) for x in labels])
        self.clock.t += hearing.EVERY_S
        return self.ear.check()

    def test_a_new_sound_at_once_quiet_only_once_it_lasts(self):
        self.hear("Silence")
        self.assertEqual(self.said, [], "quiet to begin with is not news")
        self.assertEqual(self.hear("Music", "Guitar"), "Music")
        self.assertEqual(self.said, ['heard near the PC: music (guitar) (the microphone "Mic")'])
        self.hear("Music")
        self.hear("Silence")
        self.assertEqual(len(self.said), 1, "one quiet check is a pause, not quiet")
        self.hear("Silence")
        self.assertIn("went quiet", self.said[-1])

    def test_the_same_sound_back_soon_is_not_news_again(self):
        self.hear("Speech")
        self.hear("Music")
        self.hear("Speech")
        self.assertEqual([s.split(":")[1].split("(")[0].strip() for s in self.said], ["speech", "music"])
        self.clock.t += hearing.SOUND_MEMORY_S
        self.hear("Music")
        self.hear("Speech")
        self.assertIn("speech", self.said[-1])

    def test_the_picture_follows_every_change_even_when_it_is_not_news(self):
        changes = []
        self.ear.on_change = changes.append
        for label in ("Speech", "Music", "Speech"):
            self.hear(label)
        self.assertEqual(changes, ["Speech", "Music", "Speech"])
        self.assertEqual(len(self.said), 2, "speech back within five minutes is not a percept")

    def test_no_microphone_or_a_busy_one(self):
        off = hearing.HearingWatch(lambda: "", classify=lambda a: [], clock=self.clock)
        self.assertEqual(off.check(), "off")
        busy = hearing.HearingWatch(lambda: "Mic", classify=lambda a: [], clock=self.clock, listen=lambda d: None)
        self.assertEqual(busy.check(), "busy")

    def test_the_model_s_labels_on_a_tone(self):
        labels = hearing.SoundLabels()
        if not labels.available():
            self.skipTest("YAMNet is not downloaded")
        import numpy as np
        t = np.arange(48000) / 16000
        heard = labels((0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32))
        self.assertEqual(heard[0][0], "Beep, bleep")


class SceneTest(unittest.TestCase):
    def setUp(self):
        self.clock, self.said, self.seen = Clock(), [], []
        self.watch = scene.SceneWatch(lambda frame: self.seen.pop(0), lambda: True, self.clock,
                                      on_percept=self.said.append)

    def test_said_when_it_changes(self):
        self.seen += ["The person is looking at a phone.", "The person is looking at a phone while sitting.",
                      "The person is eating a sandwich at the desk."]
        self.assertEqual(self.watch.look(object()), "at the camera: the person is looking at a phone.")
        self.assertEqual(self.watch.look(object()), "", "the same scene, said differently")
        self.assertIn("eating a sandwich", self.watch.look(object()))
        self.assertEqual(len(self.said), 2)

    def test_the_same_scene_again_after_a_while(self):
        self.seen += ["The person is reading a book.", "The person is reading a book."]
        self.watch.look(object())
        self.clock.t += scene.REPEAT_S + 1
        self.assertTrue(self.watch.look(object()))

    def test_only_while_someone_is_there_and_not_too_often(self):
        self.assertFalse(self.watch.due(present=False))
        self.assertTrue(self.watch.due(present=True))
        self.seen.append("A chair.")
        self.watch.look(object())
        self.assertFalse(self.watch.due(present=True))
        self.clock.t += scene.EVERY_S
        self.assertTrue(self.watch.due(present=True))

    def test_a_failing_model_says_nothing(self):
        def broken(frame):
            raise OSError("no server")
        watch = scene.SceneWatch(broken, lambda: True, self.clock, on_percept=self.said.append)
        self.assertEqual(watch.look(object()), "")
        self.assertEqual(self.said, [])

    def test_the_camera_feeds_it_while_someone_moved_lately(self):
        import numpy as np
        clock = Clock()
        frames = iter([[np.zeros((72, 96), np.int16), np.full((72, 96), 200, np.int16)]] * 3)
        self.seen += ["The person is typing."]
        watch = scene.SceneWatch(lambda frame: self.seen.pop(0), lambda: True, clock, on_percept=self.said.append)
        cam = camera.WebcamPresence(lambda: "Cam", clock, grab=lambda d: next(frames),
                                    look_grab=lambda d: np.zeros((480, 640, 3), np.uint8), scene=watch)
        cam.check()
        self.assertEqual(self.said, ["at the camera: the person is typing."])


class SceneIdentityTest(unittest.TestCase):
    """Who face recognition sees is named to the vision model; its server is let go when nobody is there."""

    def test_the_prompt_names_who_is_recognised_and_asks_for_what_they_do(self):
        self.assertNotIn("recognised", scene.prompt_for([]))
        one = scene.prompt_for(["the user"])
        self.assertIn('call them "the user"', one)
        self.assertIn("Do not describe their body", one)
        self.assertIn("Sam and the user", scene.prompt_for(["Sam", "the user"]))

    def test_the_watch_passes_the_names_on(self):
        got = []
        watch = scene.SceneWatch(lambda frame, who=(): got.append(list(who)) or "the user is eating at the desk",
                                 lambda: True, on_percept=lambda p: None, who=lambda frame: ["the user"])
        self.assertEqual(watch.look(object()), "at the camera: the user is eating at the desk")
        self.assertEqual(got, [["the user"]])

    def test_an_idle_model_is_stopped_and_a_busy_one_is_not(self):
        class Proc:
            killed = False
            def poll(self):
                return None
            def terminate(self):
                Proc.killed = True
        t = {"now": 1000.0}
        model = scene.SceneModel(None, clock=lambda: t["now"])
        model._proc, model.used_at = Proc(), 900.0
        self.assertFalse(model.stop_if_idle())
        t["now"] = 900.0 + scene.IDLE_STOP_S
        self.assertTrue(model.stop_if_idle())
        self.assertTrue(Proc.killed)
        self.assertIsNone(model._proc)



class SceneModelRefusesWhenLentTest(unittest.TestCase):
    """2026-12-23: the server came back during training by a path past the camera loop's check; the rule now sits
    where the server starts, so no path can start it while a sleep or training has the machine."""

    def test_no_start_while_not_allowed(self):
        from somni_studio.mind.scene import SceneModel
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            m = SceneModel(Path(d) / "llama-server.exe", folder=Path(d), allowed=lambda: False)
            with mock.patch("subprocess.Popen") as popen:
                self.assertFalse(m._start())
                popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()


class SceneStopsWhenOffTest(unittest.TestCase):
    """2026-12-23: switched off, a game, or a sleep/training -> the model's server stops at once, not after 10 min."""

    def test_stops_now_when_off(self):
        calls = []

        class Model:
            def __call__(self, frame):
                return ""

            def stop_if_idle(self, idle_s=scene.IDLE_STOP_S):
                calls.append(idle_s)

        on = [True]
        watch = scene.SceneWatch(Model(), lambda: on[0], Clock())
        watch.due(True)
        self.assertEqual(calls, [])
        watch.due(False)
        self.assertEqual(calls, [scene.IDLE_STOP_S])         # nobody there: the usual idle wait
        on[0] = False
        watch.due(True)
        self.assertEqual(calls[-1], 0.0)                      # off: now

    def test_card_lent(self):
        from types import SimpleNamespace
        from somni_studio.mind.service import card_lent
        mk = lambda running, st: SimpleNamespace(sleep=SimpleNamespace(running=running),
                                                 engine=SimpleNamespace(status=lambda: st))
        self.assertTrue(card_lent(mk(True, {"state": "ready"})))
        self.assertTrue(card_lent(mk(False, {"held": True, "state": "unloaded"})))
        self.assertFalse(card_lent(mk(False, {"held": False, "state": "unloaded"})))
        self.assertFalse(card_lent(mk(False, {"state": "ready"})))
