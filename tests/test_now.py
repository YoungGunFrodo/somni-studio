"""mind/now.py: one running picture of what is going on; a percept that fits it only refreshes it, one that breaks it
closes an episode and is one thought about the whole picture."""
import unittest

from somni_studio.mind.now import Now


class Clock:
    def __init__(self):
        self.t = 1_800_000_000.0

    def __call__(self):
        return self.t


class NowTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.now = Now(self.clock)

    def see(self, text, after=60):
        self.clock.t += after
        return self.now.observe("camera", "Cam", "movement", f"at the camera: {text}")

    def test_the_same_activity_again_is_not_news(self):
        first = self.see("The person is looking at a phone.")
        self.assertIsNotNone(first)
        self.assertIsNone(self.see("The person is sitting at a desk and looking at a phone."))
        self.assertIsNone(self.see("The person is looking at a phone."))
        self.assertIn("for 2 min", self.now.line())

    def test_where_the_user_is_from_the_moment_itself(self):
        from somni_studio.mind.presence import Moment
        cases = [(Moment(idle_s=5, talked_s=30), "the user is using the PC"),       # just talked, and at the PC
                 (Moment(idle_s=5000, seen_s=20), "the user is in view of the camera"),
                 (Moment(idle_s=5000, seen_s=300), "the user was seen by the camera 5 min ago"),
                 (Moment(idle_s=5000), "nobody is at the PC"),
                 (Moment(idle_s=5, gaming=True), "the user is playing a game")]
        for moment, said in cases:
            self.assertEqual(Now(self.clock, moment=lambda m=moment: m).line(), f"Right now: {said}.")

    def test_a_new_activity_is_a_boundary_that_closes_an_episode(self):
        self.see("The person is reading a book.")
        b = self.see("The person is eating a sandwich at the desk.", after=600)
        self.assertIn("it was \"The person is reading a book\"", b.change)
        self.assertTrue(b.episode.startswith("Episode "))
        self.assertIn("reading a book", b.episode)

    def test_media_titles_are_what_is_going_on(self):
        b = self.now.observe("media", "Living room display", "buffering, playing Oven Igniter Replacement",
                             "Living room display: buffering, playing Oven Igniter Replacement (was off)")
        self.assertEqual(b.change, "Living room display started playing: Oven Igniter Replacement")
        self.assertIsNone(self.now.observe("media", "Living room display", "playing, playing Oven Igniter Replacement",
                                           "x"))
        self.assertIn("Living room display is playing Oven Igniter Replacement", self.now.line())
        self.clock.t += 60
        stop = self.now.observe("media", "Living room display", "off", "Living room display: off")
        self.assertIn("stopped playing Oven Igniter Replacement", stop.change)
        self.assertIsNone(self.now.observe("media", "Kitchen display", "idle", "x"), "nothing played: not news")

    def test_sound_colours_the_picture_but_is_not_a_new_situation(self):
        self.assertIsNone(self.now.observe("microphone", "Mic", "Music", "heard near the PC: music"))
        self.assertIn("sound near the PC: music", self.now.line())

    def test_thoughts_are_rate_limited(self):
        thinks = []
        scenes = ["reading a book", "typing on a keyboard", "eating a sandwich", "drinking coffee", "talking on a phone",
                  "stretching arms", "watching television", "writing notes", "playing guitar", "folding laundry",
                  "brushing hair", "petting a dog"]
        for text in scenes:
            b = self.see(f"The person is {text}.", after=120)
            thinks.append(b.think)
        self.assertLessEqual(sum(thinks), 6)
        self.assertTrue(thinks[0])
        self.assertFalse(thinks[1], "not again within five minutes")

    def test_nothing_known_says_nothing(self):
        self.assertEqual(self.now.line(), "")


class WiringTest(unittest.TestCase):
    def test_percepts_are_background_and_the_change_is_one_thought(self):
        from types import SimpleNamespace

        from somni_studio.mind.journal import Journal
        from somni_studio.mind.senses import Sense
        from somni_studio.mind.service import PresenceWatch
        import tempfile
        from pathlib import Path
        clock = Clock()
        settings = SimpleNamespace(mind=SimpleNamespace(webcam="Cam", faces=False), somni=None)
        studio = SimpleNamespace(settings=settings, paths=SimpleNamespace(home=Path(tempfile.mkdtemp())))
        watch = PresenceWatch(studio, clock=clock, people_dir=Path(tempfile.mkdtemp()),
                              engine=SimpleNamespace(available=lambda: False))
        journal = Journal(Path(tempfile.mkdtemp()) / "j.db", clock=clock)
        watch.mind = SimpleNamespace(journal=journal)
        cam = Sense("pc.camera.cam", "camera", "Cam", "this PC")
        watch._perceive([(cam, "at the camera: the person is looking at a phone")])
        events = journal.recent_events(limit=10)
        now = [e for e in events if e.subject == "now"]
        raw = [e for e in events if e.subject == "pc.camera.cam"]
        self.assertEqual(len(now), 1)
        self.assertGreaterEqual(now[0].attention, 0.5)
        self.assertLess(raw[0].attention, 0.35, "the percept itself is the record, not a thought")
        clock.t += 60
        watch._perceive([(cam, "at the camera: the person is sitting and looking at a phone")])
        self.assertEqual(len([e for e in journal.recent_events(limit=10) if e.subject == "now"]), 1)
        # A scene that comes back within the journal's 10 minutes (a repeat there) still closes the stretch before
        # it as an episode (until 2026-11-30 the repeat dropped it).
        clock.t += 190
        watch._perceive([(cam, "at the camera: a cat walks across an empty kitchen")])
        clock.t += 200
        watch._perceive([(cam, "at the camera: the person is looking at a phone")])
        self.assertEqual(len([e for e in journal.recent_events(limit=20) if e.subject == "now.episode"]), 2)


if __name__ == "__main__":
    unittest.main()
