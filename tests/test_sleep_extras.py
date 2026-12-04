"""Sleep improvements built in Studio (somni/sleep_entry.py): a second look at conversations, training
questions in more styles, mixed dreams, and a diary of what the senses noticed."""
import json
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from somni_studio.somni import practice_night, sense_digest


def mem(key, value, mid):
    return SimpleNamespace(key=key, value=value, summary=f"The {key} is {value}.", id=mid)


class DigestTest(unittest.TestCase):
    def test_notable_percepts_become_a_dated_diary_episode(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            (home / "mind").mkdir()
            con = sqlite3.connect(home / "mind" / "journal.db")
            con.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, ts REAL, kind TEXT, subject TEXT, text TEXT, "
                        "provenance TEXT, failure INT, attention REAL, thought_id INT)")
            now = time.time()
            rows = [(now - 50, "sense", "Sam is at the camera (3 looks matched, closest 0.61)", 0.4),
                    (now - 40, "sense", "Office light turned off", 0.5),
                    (now - 30, "sense", "Office light turned off (after Somni's own command)", 0.1),
                    (now - 20, "sense", "Front door opened at night (23:40)", 0.9),
                    (now - 15, "sense", "the user arrived at the camera, with brown hair, in a grey top (back after "
                                        "146 minutes)", 1.0),
                    (now - 12, "sense", "Sam arrived at the camera, in a blue top", 0.9),
                    (now - 10, "request", "hello", 1.0)]
            con.executemany("INSERT INTO events (ts, kind, text, attention) VALUES (?,?,?,?)", rows)
            con.commit()
            con.close()
            logged, formed = [], []
            store = SimpleNamespace(log_episode=lambda kind, transcript, **kw: logged.append((kind, transcript, kw))
                                    or len(logged), mark_formed=lambda eid, ids: formed.append(eid))
            self.assertEqual(sense_digest.sense_digest(store, home), 1)
            log = logged.pop(0)[1][0]["content"]
            self.assertIn("[document: senses log", log)
            self.assertIn("the user arrived at the camera, with brown hair, in a grey top", log,
                          "the log keeps everything it saw, to be looked up")
            self.assertNotIn("Somni's own command", log)
            self.assertEqual(formed, [1], "the log is a memory file, never formed into memories")
            kind, transcript, kw = logged[0]
            text = transcript[0]["content"]
            self.assertEqual((kind, transcript[0]["role"], kw["outcome"]), ("tool_call", "tool", "unknown"))
            self.assertIn("Sam is at the camera", text)
            self.assertIn("Front door opened at night", text)
            self.assertNotIn("Office light", text, "routine changes and Somni's own doing stay out")
            self.assertNotIn("the user arrived", text, "the user at their own PC is not news")
            self.assertNotIn("top", text, "what anyone wore is not a lasting fact")
            logged.clear()
            self.assertEqual(sense_digest.sense_digest(store, home), 0, "each percept goes in once")
            self.assertEqual(logged, [])
            self.assertTrue(json.loads((home / "senses_digest.json").read_text())["until"] > 0)


if __name__ == "__main__":
    unittest.main()


class PracticeTest(unittest.TestCase):
    """The day's requests, practised before the sleep, join the night's training (docs/adaptive-tool-use.md)."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.home = Path(self.dir.name)
        (self.home / "practice").mkdir()
        for day, n in (("2026-11-25", 2), ("2026-11-26", 3)):
            rows = [{"q": f"<|im_start|>system\n{day} {i}<|im_end|>", "a": f"answer {i}", "origin": "practice"}
                    for i in range(n)]
            (self.home / "practice" / f"night-{day}.json").write_text(json.dumps({"examples": rows}),
                                                                      encoding="utf-8")

    def tearDown(self):
        self.dir.cleanup()

    def test_off_unless_switched_on(self):
        from somni_studio.settings import SomniSettings
        self.assertFalse(SomniSettings().practice_nights)

    def test_newest_nights_first(self):
        got = practice_night.practice_examples(str(self.home))
        self.assertEqual(len(got), 5)
        self.assertIn("2026-11-26", got[0].question, "tonight's first")
        self.assertTrue(all(e.origin == "practice" and e.formatted for e in got))
        old = practice_night.PRACTICE_MAX
        practice_night.PRACTICE_MAX = 4
        try:
            self.assertEqual(len(practice_night.practice_examples(str(self.home))), 4)
        finally:
            practice_night.PRACTICE_MAX = old

    def test_they_join_the_training_as_they_are(self):
        # A practice prompt is already in the chat template's words: the framework's trainers use a formatted
        # example as it is (no second template around it, no context fitting).
        from sleepai.models.peft_trainer import fit_context
        extra = practice_night.practice_examples(str(self.home))

        class Tok:
            def apply_chat_template(self, *a, **k):
                raise AssertionError("a formatted prompt is not templated again")
        self.assertEqual(fit_context(Tok(), extra[0], 10), extra[0].question)

    def test_nothing_to_add_when_off(self):
        from unittest import mock

        from somni_studio.somni.hooks import StudioHooks
        with mock.patch.object(practice_night, "practice_on", lambda: False),                 mock.patch.object(practice_night, "skills_on", lambda: False):
            self.assertEqual(StudioHooks(str(self.home)).extra_examples(SimpleNamespace(), 1), [])
        with mock.patch.object(practice_night, "practice_on", lambda: True),                 mock.patch.object(practice_night, "skills_on", lambda: False):
            self.assertEqual(len(StudioHooks(str(self.home)).extra_examples(SimpleNamespace(), 1)), 5)

    def test_a_failed_practice_never_stops_the_sleep(self):
        def boom(*a, **k):
            raise TimeoutError("took too long")
        self.assertFalse(practice_night.practice_tonight(str(self.home), run=boom))
        ok = SimpleNamespace(returncode=0, stdout="[practice] 3 requests\nnoise\n[practice] 12 examples")
        self.assertTrue(practice_night.practice_tonight(str(self.home), run=lambda *a, **k: ok))
