"""scripts/mind_stayout.py and scripts/own_words.py: the base model's own outputs as stay-out data (2026-12-02)."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import mind_stayout
import own_words


class OwnWordsTest(unittest.TestCase):
    def test_a_rewrite_must_say_the_same_thing(self):
        original = "The stairwell light is on at 40 percent, sir."
        self.assertTrue(own_words.keeps(original, "Sir, the stairwell light is now on, at 40 percent."))
        self.assertFalse(own_words.keeps(original, "The stairwell light is on, sir."), "the number is lost")
        self.assertFalse(own_words.keeps(original, "Done, sir."), "the content is lost")
        self.assertFalse(own_words.keeps("Which lamp, sir: the Reading lamp or the other?",
                                         "I turned on the Reading lamp, sir."), "an answer for a question")
        self.assertFalse(own_words.keeps(original, "The stairwell light is on at 40 percent."), "sir dropped")

    def test_only_the_last_plain_reply(self):
        lesson = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "", "tool_calls": [{}]},
                  {"role": "tool", "content": "{}"}, {"role": "assistant", "content": "Done, sir."}]
        self.assertEqual(own_words.last_reply(lesson), 3)
        self.assertIsNone(own_words.last_reply(lesson[:2]))


class MomentsTest(unittest.TestCase):
    def test_moments_from_the_journal_leave_the_test_cases_out(self):
        db = Path(tempfile.mkdtemp()) / "journal.db"
        c = sqlite3.connect(db)
        c.execute("create table events (id integer primary key, ts real, kind text, subject text, text text, "
                  "provenance text, failure integer, attention real)")
        rows = [(1, 1000.0, "sense", "cam", "the user arrived at the camera", "tool", 0, 0.9),
                (2, 1100.0, "sense", "cam", "a cup came into view at the camera", "tool", 0, 0.5),
                (3, 1200.0, "request", "", "what's the weather", "user", 0, 0.3),
                (4, 1300.0, "gpu", "", "a game started", "tool", 0, 0.0)]
        c.executemany("insert into events values (?,?,?,?,?,?,?,?)", rows)
        c.commit()
        c.close()
        saved, mind_stayout.JOURNAL = mind_stayout.JOURNAL, db
        try:
            cases = mind_stayout.moments(10, ["a cup came into view at the camera, with the user"])
        finally:
            mind_stayout.JOURNAL = saved
        self.assertEqual([c["event"] for c in cases], [1, 3], "the cup is like a test case; no attention: no moment")
        self.assertEqual(len(cases[1]["steps"]), 3, "the happenings of the 20 minutes before come with it")
        self.assertTrue(all(s["thought"] for s in cases[1]["steps"][:-1]))
        json.dumps(cases)


if __name__ == "__main__":
    unittest.main()
