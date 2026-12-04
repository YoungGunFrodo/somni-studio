"""Faces (somni_studio/mind/faces.py, docs/senses-design.md §6): grouping strangers, several fingerprints per
person, a name only after several matches, and the silent baseline after a confirmation."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from somni_studio.mind import faces as F


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


RNG = np.random.default_rng(7)


def face() -> np.ndarray:
    v = RNG.normal(size=128)
    return v / np.linalg.norm(v)


def like(base: np.ndarray, sim: float) -> list[float]:
    """A fingerprint with exactly this similarity to `base` (another angle of the same face)."""
    o = RNG.normal(size=128)
    o -= o.dot(base) * base
    o /= np.linalg.norm(o)
    return list(sim * base + np.sqrt(1 - sim * sim) * o)


class Engine:
    """Hands out the fingerprints queued for each look."""
    def __init__(self):
        self.queue: list[list] = []

    def fingerprints(self, frame):
        return self.queue.pop(0) if self.queue else []


class Case(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.clock = Clock()
        self.people = F.People(Path(self.dir.name), self.clock)
        self.engine = Engine()
        self.on = True
        self.said = []
        self.watch = F.FaceWatch(self.engine, self.people, lambda: self.on, self.clock, self.said.append)

    def tearDown(self):
        self.dir.cleanup()

    def look(self, *prints):
        self.engine.queue.append([list(p) for p in prints])
        self.clock.t += 5
        return self.watch.look("frame")


class StrangerTest(Case):
    def test_a_face_seen_in_several_looks_becomes_an_unnamed_person(self):
        a = face()
        self.assertEqual(self.look(like(a, 0.7)), [])
        self.assertEqual(self.look(like(a, 0.7)), [])
        said = self.look(like(a, 0.7))
        self.assertEqual(said, ["a face not seen before is at the camera, seen in 3 looks; kept as unnamed person 1"])
        p = self.people.all()[0]
        self.assertEqual((p.name, p.confirmed), ("", False))
        self.assertGreaterEqual(len(p.prints), 2, "the looks are its first references")
        self.assertEqual(self.look(like(a, 0.7)), [], "said once per visit")

    def test_a_face_passing_once_gets_no_identity(self):
        self.look(like(face(), 0.7))
        self.clock.t += F.VISIT_GAP_S + 1
        self.look(like(face(), 0.7))
        self.assertEqual(self.people.all(), [])

    def test_off_means_nothing_is_looked_at_or_kept(self):
        self.on = False
        a = face()
        for _ in range(4):
            self.assertEqual(self.look(like(a, 0.7)), [])
        self.assertEqual(self.people.all(), [])
        self.assertFalse(self.watch.wants_looks())


class KnownTest(Case):
    def setUp(self):
        super().setUp()
        self.sam = face()
        p = self.people.new([list(self.sam)])
        self.people.name(p.id, "Sam")
        self.id = p.id

    def test_a_name_is_used_only_after_several_matching_looks(self):
        self.clock.t += F.GREET_AWAY_S + 60                # away a while: coming back is an arrival
        self.assertEqual(self.look(like(self.sam, 0.5)), [])
        self.assertEqual(self.look(like(self.sam, 0.5)), [])
        said = self.look(like(self.sam, 0.5))
        self.assertEqual(len(said), 1)
        self.assertTrue(said[0].startswith("Sam arrived at the camera ("), said)
        self.clock.t += F.VISIT_GAP_S + 1                  # a new visit soon after: not news again
        for _ in range(3):
            self.assertEqual(self.look(like(self.sam, 0.5)), [])

    def test_fingerprints_are_added_never_replaced(self):
        before = [list(p) for p in self.people.get(self.id).prints]
        self.look(like(self.sam, 0.6))                 # very close, and he is confirmed: a new reference
        after = self.people.get(self.id).prints
        self.assertEqual(after[:1], before)
        self.assertEqual(len(after), 2)
        self.look(like(self.sam, 0.45))                # a match, but not close enough to add without asking
        self.assertEqual(len(self.people.get(self.id).prints), 2)

    def test_the_set_is_capped_by_dropping_the_most_redundant(self):
        p = self.people.get(self.id)
        for _ in range(F.MAX_PRINTS + 5):
            self.people.add_print(self.id, like(self.sam, 0.6))
        self.assertEqual(len(self.people.get(p.id).prints), F.MAX_PRINTS)


class BaselineTest(Case):
    def test_after_a_confirmation_a_baseline_is_gathered_silently(self):
        a = face()
        for _ in range(3):
            self.look(like(a, 0.7))
        stranger = self.people.all()[0]
        self.said.clear()
        self.watch.confirm(stranger.id, "Sam")
        self.assertTrue(self.watch.wants_looks(), "looks more often while gathering")
        start = len(self.people.get(stranger.id).prints)
        v = like(a, 0.7)
        for _ in range(F.BASELINE_PRINTS + 4):
            v = like(np.asarray(v), 0.8)                # moving around: each look a little different
            self.look(v)
        p = self.people.get(stranger.id)
        self.assertGreaterEqual(len(p.prints), start + F.BASELINE_PRINTS, "a baseline, then very close matches")
        self.assertEqual((p.name, p.confirmed), ("Sam", True))
        self.assertEqual(self.said, [], "silent")
        self.assertFalse(self.watch.wants_looks(), "done")

    def test_someone_else_sitting_down_is_not_taken_for_them(self):
        a = face()
        p = self.people.new([list(a)])
        self.watch.confirm(p.id, "Sam")
        self.look(like(a, 0.6))                           # Sam: taken
        other = like(a, 0.4)                              # loosely like Sam's first print only
        self.look(other)
        self.assertEqual(len(self.people.get(p.id).prints), 2)

    def test_no_baseline_print_while_someone_else_is_in_view(self):
        a = face()
        p = self.people.new([list(a)])
        self.watch.confirm(p.id, "Sam")
        self.look(like(a, 0.5), like(face(), 0.5))
        self.assertEqual(len(self.people.get(p.id).prints), 1)

    def test_the_baseline_ends_after_its_time(self):
        p = self.people.new([list(face())])
        self.watch.confirm(p.id, "Sam")
        self.clock.t += F.BASELINE_S + 1
        self.assertFalse(self.watch.wants_looks())


class StoreTest(Case):
    def test_merge_rename_delete_and_reload(self):
        a, b = self.people.new([list(face())]), self.people.new([list(face())])
        self.people.name(a.id, "Sam")
        self.assertEqual(self.people.find("unnamed person 2").id, b.id)
        self.assertEqual(self.people.merge(a.id, b.id).id, a.id)
        self.assertEqual(len(self.people.get(a.id).prints), 2)
        self.assertEqual(self.people.get(b.id).id, a.id, "the merged entry points to the person")
        again = F.People(Path(self.dir.name), self.clock)
        self.assertEqual([p.label for p in again.all()], ["Sam"])
        self.assertTrue(again.delete(a.id))
        self.assertEqual(F.People(Path(self.dir.name), self.clock).all(), [])

    def test_only_fingerprints_are_written(self):
        self.people.new([list(face())])
        rows = json.loads((Path(self.dir.name) / "people.json").read_text(encoding="utf-8"))
        self.assertEqual(set(rows[0]), {"id", "number", "name", "prints", "confirmed", "created", "last_seen",
                                        "merged_into", "visits", "looks"}, "numbers, times and words, never pictures")
        self.assertEqual(len(rows[0]["prints"][0]), 128)


class CameraTest(unittest.TestCase):
    def test_the_camera_hands_frames_to_the_face_processor_and_looks_sooner(self):
        from somni_studio.mind import camera as C
        frames = [np.zeros((C.HEIGHT, C.WIDTH), np.int16), np.full((C.HEIGHT, C.WIDTH), 100, np.int16)]
        looked = []
        looker = SimpleNamespace(enabled=lambda: True, wants_looks=lambda: bool(looked), look=looked.append)
        cam = C.WebcamPresence(lambda: "cam", grab=lambda d: [f + 30 for f in frames], looker=looker,
                               look_grab=lambda d: "colour frame")
        self.assertEqual(cam.check(), "movement")
        self.assertEqual(looked, ["colour frame"])
        self.assertEqual(cam.next_in(), C.LOOK_EVERY_S)


class EngineTest(unittest.TestCase):
    def test_the_real_models_load_and_find_no_face_in_a_blank_frame(self):
        from somni_studio.settings import STUDIO_ROOT
        engine = F.FaceEngine(STUDIO_ROOT / "data" / "models" / "faces")
        if not engine.available():
            self.skipTest("face models or OpenCV not installed")
        self.assertEqual(engine.fingerprints(np.zeros((480, 640, 3), np.uint8)), [])


class NamesInFrameTest(Case):
    """The scene model's sentence names who is in that same picture: only people it knows by name."""

    def test_a_named_face_is_named_and_a_stranger_or_unnamed_one_is_not(self):
        sam, other = face(), face()
        p = self.people.new([list(sam)])
        self.engine.queue.append([like(sam, 0.9)])
        self.assertEqual(self.watch.names_in("frame"), [], "known but not named yet")
        self.watch.confirm(p.id, "Sam")
        self.engine.queue.append([like(sam, 0.9), list(other)])
        self.assertEqual(self.watch.names_in("frame"), ["Sam"])
        self.on = False
        self.assertEqual(self.watch.names_in("frame"), [], "faces off: nobody is looked for")



if __name__ == "__main__":
    unittest.main()


class NameActionTest(unittest.TestCase):
    """The mind may name someone only with the user's own words (loop.Mind._name_check)."""

    def setUp(self):
        from tests.test_mind_full import Case as MindCase
        self.case = MindCase("run")
        self.case.setUp()
        self.mind = self.case.mind
        self.named = []
        self.mind.env.name_person = lambda person, name: self.named.append((person, name)) or "named"

    def tearDown(self):
        self.case.tearDown()

    def reply(self, name):
        return json.dumps({"do": "name", "text": f"unnamed person 3 is {name}", "person": "unnamed person 3",
                           "name": name, "cites": ["E5"]})

    def test_a_name_the_user_did_not_say_is_refused(self):
        from somni_studio.mind.journal import Event
        self.mind.journal.add_event(Event("request", "", "who was that at the desk?", "user"))
        t, _ = self.mind.check(self.reply("Sam"), {"E5"}, "consider")
        self.assertEqual((t.status, t.reason), ("invalid", "the name is not in what the user said"))

    def test_the_users_own_words_name_someone(self):
        from somni_studio.mind.journal import Event
        self.mind.journal.add_event(Event("request", "", "oh that was my friend Sam", "user"))
        t, _ = self.mind.check(self.reply("Sam"), {"E5"}, "consider")
        self.assertEqual(t.status, "kept")
        self.mind.journal.add_event(Event("request", "", "that was me", "user"))
        self.assertNotEqual(self.mind.check(self.reply("the user"), {"E5"}, "consider")[0].status, "kept",
                            "only a reply read as 'that's me' names the user")
        self.mind._its_me_at = self.mind.clock()          # what _typed_answer notes when it reads one
        self.assertEqual(self.mind.check(self.reply("the user"), {"E5"}, "consider")[0].status, "kept")


class NamePersonTest(unittest.TestCase):
    def test_a_known_name_merges_the_groups_and_starts_a_baseline(self):
        from somni_studio.mind.service import name_person
        with tempfile.TemporaryDirectory() as d:
            clock = Clock()
            people = F.People(Path(d), clock)
            sam = people.new([list(face())])
            people.name(sam.id, "Sam")
            stranger = people.new([list(face())])
            watch = F.FaceWatch(Engine(), people, lambda: True, clock)
            presence = SimpleNamespace(people=people, faces=watch)
            result = name_person(presence, stranger.label, "sam")
            self.assertIn("merged", result)
            self.assertEqual([p.label for p in people.all()], ["Sam"])
            self.assertEqual(len(people.get(sam.id).prints), 2)
            self.assertTrue(watch.wants_looks(), "gathering a baseline")
            self.assertIn("no one", name_person(presence, "unnamed person 9", "Ann"))


class GlanceTest(Case):
    def test_a_closer_look_says_who_is_in_view_and_changes_nothing(self):
        sam = face()
        p = self.people.new([list(sam)])
        self.people.name(p.id, "Sam")
        self.engine.queue.append([like(sam, 0.5), like(face(), 0.5)])
        text = self.watch.glance("frame")
        self.assertTrue(text.startswith("2 faces in view: Sam (closest 0.50, a match); someone not known"), text)
        self.assertEqual(len(self.people.all()), 1, "nobody created")
        self.assertEqual(len(self.people.get(p.id).prints), 1, "no fingerprint added")
        self.assertEqual(self.watch.glance(None), "the camera gave no picture (busy or unplugged)")


class BusyCameraTest(unittest.TestCase):
    def test_a_busy_webcam_is_tried_again_and_a_failed_grab_is_not_a_look(self):
        from somni_studio.mind import camera as C
        frames = [np.zeros((C.HEIGHT, C.WIDTH), np.int16), np.full((C.HEIGHT, C.WIDTH), 100, np.int16)]
        tries, looked = [], []
        def grab(_d):
            tries.append(1)
            return None if len(tries) < 3 else "colour frame"
        looker = SimpleNamespace(enabled=lambda: True, wants_looks=lambda: False, look=looked.append)
        cam = C.WebcamPresence(lambda: "cam", grab=lambda d: [f + 30 for f in frames], looker=looker,
                               look_grab=grab)
        cam._stop.wait = lambda s: None                      # no real waiting in a test
        cam.check()
        self.assertEqual((len(tries), looked), (3, ["colour frame"]))
        tries.clear()
        cam2 = C.WebcamPresence(lambda: "cam", grab=lambda d: [f + 30 for f in frames], looker=looker,
                                look_grab=lambda d: None)
        cam2._stop.wait = lambda s: None
        cam2.check()
        self.assertLess(cam2._looked_at, 0, "no frame: it will look again at the next check")


class InViewTest(Case):
    def test_only_named_people_count_as_someone_else_talking(self):
        a = face()
        for _ in range(3):
            self.look(like(a, 0.7))
        self.assertEqual(self.watch.in_view(120), [], "an unnamed face at the PC: most likely the user")
        p = self.people.all()[0]
        self.people.name(p.id, "Sam")
        self.assertEqual(self.watch.in_view(120), [("Sam", False)])


class WhoIsMeantTest(Case):
    """A question about someone says when and where they were seen (the user, 2026-11-23)."""

    def test_visits_and_a_description_the_user_can_place(self):
        a = face()
        for _ in range(3):
            self.look(like(a, 0.7))
        p = self.people.all()[0]
        self.assertEqual(self.people.describe(p.id), "at the camera right now")
        self.clock.t += F.VISIT_GAP_S + 600
        for _ in range(3):
            self.look(like(a, 0.7))
        self.clock.t += 3600
        text = self.people.describe(p.id)
        self.assertTrue(text.startswith("seen at the camera: first "), text)
        self.assertTrue(text.endswith("2 visits"), text)

    def test_the_minds_question_carries_it(self):
        from tests.test_mind_full import Case as MindCase
        mc = MindCase("run")
        mc.setUp()
        try:
            mc.mind.env.describe_person = lambda label: "at the camera right now" if label == "unnamed person 5" else ""
            self.assertEqual(mc.mind._who_is_meant("Who is unnamed person 5?"),
                             "Who is unnamed person 5 (at the camera right now)?")
            self.assertEqual(mc.mind._who_is_meant("Who is unnamed person 9?"), "Who is unnamed person 9?")
        finally:
            mc.tearDown()


class LooksTest(unittest.TestCase):
    """A bit of description, as words: the colour of what someone wears (the user: describe them, compliment)."""

    def test_colours_are_named(self):
        def patch(bgr):
            return np.full((30, 30, 3), bgr, np.uint8)
        self.assertEqual(F.colour_word(patch((200, 60, 20))), "blue")
        self.assertEqual(F.colour_word(patch((30, 30, 200))), "red")
        self.assertEqual(F.colour_word(patch((240, 240, 240))), "white")
        self.assertEqual(F.colour_word(patch((10, 10, 10))), "black")
        self.assertIsNone(F.colour_word(patch((1, 2, 3))[:5, :5]), "too small to tell")

    def test_the_area_under_the_face_is_measured(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        frame[300:480, 200:440] = (200, 60, 20)            # a blue top under a face at (260, 150, 100x100)
        self.assertEqual(F.top_colour(frame, (260, 150, 100, 100)), "blue")
        self.assertIsNone(F.top_colour(frame, (0, 0, 640, 470)), "the face fills the picture")


class WhoQuestionTest(unittest.TestCase):
    def setUp(self):
        from tests.test_mind_full import Case as MindCase
        self.mc = MindCase("run")
        self.mc.setUp()

    def tearDown(self):
        self.mc.tearDown()

    def test_someone_at_the_desk_now_is_asked_directly_with_a_compliment(self):
        self.mc.mind.env.describe_person = lambda label: 'at the camera "cam" right now, in a blue top'
        q = self.mc.mind._who_question("unnamed person 1")
        self.assertTrue(q.startswith("I don't believe we've had the pleasure. You at the desk, in the blue top — "), q)
        self.assertIn("blue", q.split("—")[1])
        self.assertTrue(q.endswith("May I ask who you are?"))

    def test_someone_seen_earlier_is_described_by_when_and_where(self):
        self.mc.mind.env.describe_person = lambda label: "seen at the camera: first today at 11:49, last today at 12:08"
        self.assertEqual(self.mc.mind._who_question("unnamed person 2"), "Who is unnamed person 2?")
        item_text = self.mc.mind._who_is_meant("Who is unnamed person 2?")
        self.assertIn("first today at 11:49", item_text)


class SeeingTest(unittest.TestCase):
    """The small models on a real photo (matplotlib's public-domain portrait of Grace Hopper, in uniform)."""

    def test_a_real_portrait_is_described_in_words(self):
        import glob

        import cv2

        from somni_studio.settings import STUDIO_ROOT
        found = glob.glob(r"C:\Users\*\sleep-learning-ai\.venv*\Lib\site-packages\matplotlib\mpl-data\\"
                          r"sample_data\grace_hopper.jpg")
        engine = F.FaceEngine(STUDIO_ROOT / "data" / "models" / "faces")
        if not found or not engine.available() or not engine.vision.available():
            self.skipTest("sample photo or models not here")
        img = cv2.imread(found[0])
        img = cv2.resize(img, (640, int(img.shape[0] * 640 / img.shape[1])))
        self.assertEqual(len(engine.fingerprints(img)), 1)
        d = engine.details(img)[0]
        self.assertEqual(d.get("wearing"), ["a tie"])
        self.assertIn(d.get("top"), ("black", "dark blue", "grey"))
        self.assertIn("wearing a tie", F.looks_phrase(d))


class ComplimentTest(unittest.TestCase):
    def test_compliments_are_about_what_was_seen(self):
        from somni_studio.mind.loop import compliment
        self.assertEqual(compliment({"expression": "happy", "top": "blue"}), "it's good to see you smiling")
        self.assertEqual(compliment({"with": ["a cup"]}), "I hope that cup is something good")
        self.assertIn("blue", compliment({"top": "blue"}))
        self.assertEqual(compliment({}), "", "nothing seen, nothing said")


class GreetTest(Case):
    def setUp(self):
        super().setUp()
        self.greeted = []
        self.watch.on_greet = lambda person, seen, reason: self.greeted.append((person.label, reason))
        self.me = face()
        p = self.people.new([list(self.me)])
        self.people.name(p.id, "the user")
        self.people.seen(p.id)

    def visit(self):
        for _ in range(3):
            self.look(like(self.me, 0.6))

    def test_a_restart_is_not_an_arrival_but_a_real_absence_is(self):
        # 2026-11-30: "good morning and welcome back to the desk" after a restart, the user there all along
        self.visit()
        self.assertEqual(self.greeted, [], "seen a moment ago (kept across restarts): no greeting")
        self.clock.t += F.VISIT_GAP_S + 60
        self.visit()
        self.assertEqual(self.greeted, [], "a short absence: no greeting")
        self.clock.t += F.GREET_AWAY_S + 60
        self.visit()
        self.assertEqual(self.greeted[-1][1][:10], "back after")

    def test_no_coded_greeting_words(self):
        from somni_studio.mind import service
        self.assertFalse(hasattr(service, "greeting"), "the mind greets in its own words or not at all")


class SceneTest(Case):
    def test_changes_in_view_are_reported_once_in_a_while(self):
        me = face()
        p = self.people.new([list(me)])
        self.people.name(p.id, "the user")
        self.engine.details = lambda frame: [{"expression": "happy", "with": ["a cup"]}]
        said = []
        for _ in range(3):
            said += self.look(like(me, 0.6))
        self.assertIn("the user is smiling", said)
        self.assertIn("a cup came into view at the camera, with the user", said)
        again = self.look(like(me, 0.6))
        self.assertNotIn("the user is smiling", again, "still smiling is not news")


class ToldWinsTest(Case):
    def test_what_the_user_said_about_their_looks_beats_a_new_measurement(self):
        me = face()
        p = self.people.new([list(me)])
        self.people.name(p.id, "the user")
        self.people.set_looks(p.id, {"hair": "brown"}, by_user=True)
        self.engine.details = lambda frame: [{"hair": "grey", "top": "blue"}]
        self.clock.t += F.GREET_AWAY_S + 60                # away a while: coming back is an arrival
        said = []
        for _ in range(3):
            said += self.look(like(me, 0.6))
        arrived = [s for s in said if "arrived" in s][0]
        self.assertNotIn("hair", arrived, "a known person's looks are not news to them (2026-11-25)")
        self.assertIn("brown hair", self.people.describe(p.id), "what they said still wins when asked")
        self.assertNotIn("grey", self.people.describe(p.id))


class SightDoubtTest(unittest.TestCase):
    def test_a_kind_the_user_said_was_misread_needs_the_detector_to_be_very_sure(self):
        import tempfile
        from pathlib import Path

        from somni_studio.mind.vision import OBJECT_SURE, UNLIKELY_SURE, Vision
        with tempfile.TemporaryDirectory() as d:
            v = Vision(Path(d), Path(d) / "people" / "sight_doubts.json")
            mid = (OBJECT_SURE + UNLIKELY_SURE) / 2
            self.assertFalse(v._unsure("cup", mid))
            self.assertEqual(v.doubt(["cup", "phone"]), ["cup", "cell phone"])
            self.assertTrue(v._unsure("cup", mid), "after 'no I don't have a cup', a so-so cup is not reported")
            self.assertFalse(v._unsure("cup", UNLIKELY_SURE + 0.01))
            self.assertFalse(v._unsure("dog", mid))
            self.assertTrue(Vision(Path(d), Path(d) / "people" / "sight_doubts.json")._unsure("cell phone", mid),
                            "remembered across restarts")
