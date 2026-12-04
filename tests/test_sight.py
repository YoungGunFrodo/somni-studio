"""mind/sight.py: a steady set of things from a fast detector, and the scene model woken by its changes."""
import unittest

import numpy as np

from somni_studio.mind import camera, scene, sight
from somni_studio.mind.vision import thing_word


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class SteadyTest(unittest.TestCase):
    def test_a_flicker_near_the_line_is_not_news(self):
        s = sight.Steady()
        for score in (0.55, 0.62, 0.48, 0.61, 0.52, 0.58):        # in and out around 0.5-0.6
            s.feed({"laptop": 0.95, "bed": score})
        self.assertIn("laptop", s.things)
        self.assertEqual(s.feed({"laptop": 0.95, "bed": 0.5}), ([], []), "once there, a dip is not leaving")

    def test_a_thing_comes_and_goes(self):
        s = sight.Steady()
        s.feed({"laptop": 0.9})
        self.assertEqual(s.feed({"laptop": 0.9, "cup": 0.8}), (["laptop"], []), "a cup seen once is not there yet")
        self.assertEqual(s.feed({"laptop": 0.9, "cup": 0.8}), (["cup"], []))
        self.assertEqual(s.feed({"laptop": 0.9, "cup": 0.4}), ([], []), "seen faintly: still there")
        for _ in range(sight.LEAVE_LOOKS - 1):
            self.assertEqual(s.feed({"laptop": 0.9}), ([], []))
        self.assertEqual(s.feed({"laptop": 0.9}), ([], ["cup"]))

    def test_label_words(self):
        self.assertEqual(thing_word("Monitor/TV"), "monitor")
        self.assertEqual(thing_word("Head Phone"), "headphones")
        self.assertEqual(thing_word("Cell Phone"), "phone")


class Vision:
    def __init__(self):
        self.looks = []

    def things_available(self):
        return True

    def things(self, frame):
        return [(k, c, [0, 0, 1, 1]) for k, c in self.looks.pop(0).items()]


class WatchTest(unittest.TestCase):
    def setUp(self):
        self.clock, self.vision = Clock(), Vision()
        self.watch = sight.SightWatch(self.vision, lambda: True, self.clock)

    def look(self, scores):
        self.vision.looks.append(scores)
        self.clock.t += 30
        return self.watch.look(object())

    def test_the_first_set_is_the_room_not_a_change(self):
        self.look({"laptop": 0.9})
        self.assertEqual(self.look({"laptop": 0.9}), ([], []))
        self.assertTrue(self.watch.formed)
        self.assertLess(self.watch.changed_at, 0)
        self.look({"laptop": 0.9, "bowl": 0.8})
        self.assertEqual(self.look({"laptop": 0.9, "bowl": 0.8}), (["bowl"], []))
        self.assertEqual(self.watch.changed_at, self.clock.t)
        self.assertEqual(self.watch.in_view(), ["bowl", "laptop"])

    def test_reset_starts_a_new_visit(self):
        self.look({"laptop": 0.9})
        self.look({"laptop": 0.9})
        self.watch.reset()
        self.assertFalse(self.watch.formed)
        self.assertEqual(self.watch.in_view(), [])


class SceneWokenBySightTest(unittest.TestCase):
    def test_the_scene_model_looks_on_a_change_or_a_heartbeat_not_a_timer(self):
        clock = Clock()

        class Sight:
            formed, changed_at = True, -1e12

            def active(self):
                return True
        s = Sight()
        watch = scene.SceneWatch(lambda frame: "the user is at the desk.", lambda: True, clock, sight=s)
        self.assertTrue(watch.due(True), "the first look")
        watch.look(object())
        clock.t += scene.EVERY_S
        self.assertFalse(watch.due(True), "nothing changed: no look on the old timer")
        s.changed_at = clock.t
        self.assertTrue(watch.due(True), "something changed")
        watch.look(object())
        s.changed_at = clock.t + 1
        clock.t += 5
        self.assertFalse(watch.due(True), "not more often than MIN_GAP_S")
        clock.t += scene.HEARTBEAT_S
        self.assertTrue(watch.due(True), "now and then even when nothing changed")
        self.assertFalse(watch.due(False), "nobody there")

    def test_without_sight_it_keeps_the_timer(self):
        clock = Clock()
        watch = scene.SceneWatch(lambda frame: "x.", lambda: True, clock)
        watch.look(object())
        clock.t += scene.EVERY_S
        self.assertTrue(watch.due(True))


class OneFramePerCheckTest(unittest.TestCase):
    def test_sight_and_scene_share_one_colour_grab(self):
        clock = Clock()
        grabs = []
        vision = Vision()
        vision.looks += [{"laptop": 0.9}] * 3
        watch = sight.SightWatch(vision, lambda: True, clock)
        said = []
        sc = scene.SceneWatch(lambda frame: "the user is at the desk.", lambda: True, clock,
                              on_percept=said.append, sight=watch)
        frames = [np.zeros((72, 96), np.int16), np.full((72, 96), 200, np.int16)]

        def look_grab(d):
            grabs.append(d)
            return np.zeros((480, 640, 3), np.uint8)
        cam = camera.WebcamPresence(lambda: "cam", clock, grab=lambda d: list(frames), look_grab=look_grab,
                                    scene=sc, sight=watch)
        cam.check()
        self.assertEqual(len(grabs), 1, "one webcam open for sight and scene together")
        self.assertEqual(len(said), 1)


if __name__ == "__main__":
    unittest.main()
