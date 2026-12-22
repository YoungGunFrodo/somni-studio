"""somni/wishes.py and the practice_later tool: what Somni chose to try is kept for the night's practice in a copy
of the house, within limits, and how it went comes back as an experience in its journal."""
import tempfile
import unittest
from pathlib import Path

from somni_studio.mind.journal import Journal
from somni_studio.somni import wishes


class WishesTest(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp())
        self.t = [1_000_000.0]

    def clock(self):
        return self.t[0]

    def test_kept_once_and_within_limits(self):
        w = wishes.add(self.home, "  make the office lights   fade to blue ", "curious", clock=self.clock)
        self.assertEqual(w["request"], "make the office lights fade to blue")
        with self.assertRaises(ValueError):
            wishes.add(self.home, "Make the office lights fade to blue", clock=self.clock)       # already waiting
        wishes.add(self.home, "turn on a device that is not there", clock=self.clock)
        wishes.add(self.home, "set a reminder for the moon landing", clock=self.clock)
        with self.assertRaises(ValueError):
            wishes.add(self.home, "a fourth thing today", clock=self.clock)                     # a day's limit
        self.t[0] += 86400 + 1
        wishes.add(self.home, "the next day, another", clock=self.clock)
        self.assertEqual(len(wishes.pending(self.home)), 4)
        with self.assertRaises(ValueError):
            wishes.add(self.home, "no", clock=self.clock)

    def test_how_it_went_is_its_own_experience(self):
        w = wishes.add(self.home, "dim the bedroom lamp to 10 percent", clock=self.clock)
        journal = Journal(self.home / "mind" / "journal.db", clock=self.clock)
        wishes.record(self.home, {w["id"]: {"passed": 3, "tries": 4, "said": "Dimmed it."}}, journal,
                      clock=self.clock)
        self.assertEqual(wishes.pending(self.home), [])
        events = journal.recent_events(limit=5)
        self.assertEqual(events[0].kind, "practice")
        self.assertIn("3 of 4", events[0].text)
        self.assertIn("dim the bedroom lamp", events[0].text)

    def test_the_tool_keeps_it_and_says_nothing_real_changes(self):
        from somni_studio.tools.base import ToolFailed
        from somni_studio.tools.workspace import _practice_later

        class Ctx:
            workspace = self.home / "workspace"
        out = _practice_later({"request": "turn the porch light red", "why": "to see if it can"}, Ctx())
        self.assertEqual(out["kept"], "turn the porch light red")
        self.assertIn("copy of the house", out["when"])
        with self.assertRaises(ToolFailed):
            _practice_later({"request": "turn the porch light red"}, Ctx())

    def test_the_mind_may_use_it(self):
        from somni_studio.mind.rules import MAKE_TOOLS
        from somni_studio.tools.catalog import TOOLS
        self.assertIn("practice_later", MAKE_TOOLS)
        self.assertIn("practice_later", {t.name for t in TOOLS})


if __name__ == "__main__":
    unittest.main()
