"""scripts/answer_inbox.py: the teacher decides per inbox item; code writes the lessons and marks the items."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import answer_inbox


class AnswerInboxTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        (self.dir / "inbox").mkdir()
        (self.dir / "skills").mkdir()
        lesson = {"id": "L-dining-on", "asks": ["dining room lights on please"], "house": "teach",
                  "steps": [{"call": "find_tools", "args": {"need": "turn on a light"}}, "Done, sir."],
                  "goal": {"states": {"light.dining_1": "on"}}}
        (self.dir / "skills" / "lights.json").write_text(json.dumps([lesson]), encoding="utf-8")
        items = [{"skill": "lights", "lesson": "L-dining-on", "ask": "dining room lighting, turn it on",
                  "original": "dining room lights on please", "tried": [{"reply": "x", "calls": []}], "status": "open"},
                 {"skill": "lights", "lesson": "L-dining-on", "ask": "is the dining light on?",
                  "original": "dining room lights on please", "tried": [], "status": "open"},
                 {"skill": "lights", "lesson": "L-dining-on", "ask": "old", "status": "answered"}]
        self.inbox = self.dir / "inbox" / "2026-12-02-lights.json"
        self.inbox.write_text(json.dumps(items), encoding="utf-8")

    def test_taught_variations_become_a_lesson_and_every_item_is_marked(self):
        asked, ran = [], []

        def ask(text):
            asked.append(text)
            return 'Here: [{"item": 1, "teach": true, "why": "same"}, {"item": 2, "teach": false, "why": "a question"}]'
        with mock.patch.object(answer_inbox, "INBOX", self.dir / "inbox"), \
                mock.patch.object(answer_inbox, "SKILLS", self.dir / "skills"), \
                mock.patch.object(answer_inbox, "OUT", self.dir / "out"), \
                mock.patch.object(answer_inbox, "STUDIO", self.dir):
            answer_inbox.main([], ask=ask, teach_run=lambda name, f: ran.append((name, f)))
        self.assertEqual(len(asked), 1, "one call for the skill")
        self.assertIn("reworded request: is the dining light on?", asked[0])
        self.assertNotIn("old", asked[0], "answered items are not asked again")
        lesson = json.loads(ran[0][1].read_text(encoding="utf-8"))[0]
        self.assertEqual(lesson["id"], "L-dining-on-again")
        self.assertEqual(lesson["asks"], ["dining room lighting, turn it on", "dining room lights on please"])
        self.assertEqual(lesson["goal"], {"states": {"light.dining_1": "on"}}, "same steps and goal")
        marked = json.loads(self.inbox.read_text(encoding="utf-8"))
        self.assertEqual([m["status"] for m in marked], ["answered", "not taught: a question", "answered"])

    def test_no_decision_is_not_taught(self):
        with mock.patch.object(answer_inbox, "INBOX", self.dir / "inbox"), \
                mock.patch.object(answer_inbox, "SKILLS", self.dir / "skills"), \
                mock.patch.object(answer_inbox, "OUT", self.dir / "out"), \
                mock.patch.object(answer_inbox, "STUDIO", self.dir):
            answer_inbox.main([], ask=lambda text: "I could not decide.", teach_run=lambda n, f: None)
        marked = json.loads(self.inbox.read_text(encoding="utf-8"))
        self.assertTrue(all(m["status"].startswith("not taught") for m in marked[:2]))


if __name__ == "__main__":
    unittest.main()
