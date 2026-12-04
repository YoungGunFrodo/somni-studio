"""Who is talking, and memories about the right person (mind/speakers.py; the framework teacher's speaker_of)."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from somni_studio.events import EventType
from somni_studio.mind.speakers import STICKY_S, Speakers, speaking_note


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


class ResolveTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.seen = []
        self.dir = tempfile.TemporaryDirectory()
        self.s = Speakers(Path(self.dir.name) / "speakers.json", self.clock, in_view=lambda _w: list(self.seen))

    def tearDown(self):
        self.dir.cleanup()

    def chat(self, question, episode_id=1):
        self.s.on_bus(EventType.CHAT_START, {"question": question})
        self.s.on_bus(EventType.CHAT_DONE, {"episode_id": episode_id})

    def test_their_own_words_say_who_it_is(self):
        self.assertEqual(self.s.resolve("Hi, this is Sam. Can you play some jazz?"), ("Sam", "they said so"))
        self.assertEqual(self.s.resolve("I'm Sarah Jones"), ("Sarah Jones", "they said so"))
        self.assertIsNone(self.s.resolve("I'm going to bed"))
        self.assertIsNone(self.s.resolve("it's me, turn the lights on"))

    def test_the_camera_tells_when_one_person_is_in_view(self):
        self.seen = [("Sam", False)]
        self.assertEqual(self.s.resolve("what's the weather?"), ("Sam", "seen at the camera"))
        self.seen = [("the user", True)]
        self.assertIsNone(self.s.resolve("what's the weather?"))
        self.seen = [("Sam", False), ("unnamed person 2", False)]
        self.assertIsNone(self.s.resolve("what's the weather?"), "two people: not sure who is talking")

    def test_a_conversation_keeps_its_speaker_and_is_written_down(self):
        self.chat("this is Sam, my dog is called Rex", episode_id=7)
        self.chat("he is a beagle", episode_id=8)
        self.assertEqual((self.s.of(7), self.s.of(8)), ("Sam", "Sam"))
        self.assertIn("Speaking now: Sam", speaking_note(self.s.current()))
        self.clock.t += STICKY_S + 1
        self.chat("turn off the lights", episode_id=9)
        self.assertIsNone(self.s.of(9), "the user again: nothing written")
        again = Speakers(Path(self.dir.name) / "speakers.json", self.clock)
        self.assertEqual(again.of(7), "Sam")


class NameCheckTest(unittest.TestCase):
    """The model checks a name from their own words; a "no" takes it back."""
    def setUp(self):
        from concurrent.futures import Future
        self.Future = Future
        self.clock = Clock()
        self.dir = tempfile.TemporaryDirectory()
        self.asked = []
        self.later = {}

        def check(name, words):
            self.asked.append(name)
            f = self.later[name] = Future()
            return f
        self.s = Speakers(Path(self.dir.name) / "speakers.json", self.clock, check_name=check)

    def tearDown(self):
        self.dir.cleanup()

    def chat(self, question, episode_id):
        self.s.on_bus(EventType.CHAT_START, {"question": question})
        self.s.on_bus(EventType.CHAT_DONE, {"episode_id": episode_id})

    def test_a_no_after_the_answer_takes_the_name_back(self):
        self.chat("It's Monday, what's on today?", 3)
        self.assertEqual(self.s.of(3), "Monday", "until the model answers")
        self.chat("and tomorrow?", 4)
        self.later["Monday"].set_result(False)
        self.assertIsNone(self.s.of(3))
        self.assertIsNone(self.s.of(4))
        self.assertIsNone(self.s.current(), "the user's conversation again")
        self.chat("It's Monday again, anything new?", 5)
        self.assertIsNone(self.s.of(5))
        self.assertEqual(self.asked, ["Monday"], "asked once")
        again = Speakers(Path(self.dir.name) / "speakers.json", self.clock, check_name=lambda n, w: None)
        self.assertIsNone(again.resolve("It's Monday, hi"), "the verdict is kept")

    def test_a_yes_keeps_it_and_no_answer_asks_again(self):
        self.chat("Hi, this is Sam. Is the door locked?", 7)
        self.later["Sam"].set_result(None)                 # a question came first: no verdict
        self.clock.t += STICKY_S + 1
        self.chat("this is Sam again", 8)
        self.later["Sam"].set_result(True)
        self.assertEqual((self.s.of(7), self.s.of(8)), ("Sam", "Sam"))
        self.assertEqual(self.asked, ["Sam", "Sam"])

    def test_a_word_from_the_old_list_is_still_up_to_the_model(self):
        self.assertEqual(self.s.resolve("I'm Sorry, can you repeat that"), ("Sorry", "they said so"))
        self.later["Sorry"].set_result(False)
        self.assertIsNone(self.s.resolve("I'm Sorry, again"))


class SleepTest(unittest.TestCase):
    def test_the_framework_teacher_is_told_who_was_speaking(self):
        # The re-filing itself is the framework teacher's (framework/tests/test_teacher_options.py); Studio gives it
        # speaker_of from speakers.json, with the second look and styled questions (sleep_entry.studio_settings).
        from somni_studio.somni import sleep_entry
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "speakers.json").write_text(json.dumps({"episodes": {"7": "Sam"}}), encoding="utf-8")
            teacher = SimpleNamespace(second_look=False, pair_styles=False, speaker_of=None)
            sleep_entry.studio_settings(SimpleNamespace(trainer=None, teacher=teacher), d)
            self.assertTrue(teacher.second_look and teacher.pair_styles)
            self.assertEqual(teacher.speaker_of(SimpleNamespace(id=7)), "Sam")
            self.assertIsNone(teacher.speaker_of(SimpleNamespace(id=8)), "the user's own conversation")
        self.assertIsNone(sleep_entry.speakers_of("no-such-home")(SimpleNamespace(id=7)))

if __name__ == "__main__":
    unittest.main()


class RetagTest(unittest.TestCase):
    def test_the_users_memories_join_about_user_and_read_right(self):
        from somni_studio.mind.service import person_tags, renamed
        self.assertEqual(person_tags(["people", "unnamed person 1", "observed"], "unnamed person 1", "the user"),
                         ["people", "the user", "observed"])
        self.assertEqual(person_tags(["people", "unnamed person 2", "observed"], "unnamed person 2", "Sam"),
                         ["people", "sam", "observed"])
        self.assertEqual(renamed("unnamed person 1 was first seen at 11:49.", "unnamed person 1", "the user"),
                         "The user was first seen at 11:49.")
