"""engine/agent._unfinished: a failed tool is tried again only when a later tool could have supplied what it lacked,
not after looking into why it failed (2026-12-04: the camera tried five times after it was found unplugged)."""
import unittest

from somni_studio.engine.agent import _unfinished
from somni_studio.tools.catalog import CallRecord


class UnfinishedTest(unittest.TestCase):
    def test_after_finding_what_it_lacked_try_again(self):
        notes = _unfinished([CallRecord("home_control", {"entity_id": "light.x"}, False, error="no light.x"),
                             CallRecord("home_states", {"search": "office"}, True, {"states": []})])
        self.assertIn("Call home_control again", notes)

    def test_after_looking_into_the_failure_no_retry(self):
        notes = _unfinished([CallRecord("find_tools", {"need": "camera"}, True, {"tools": ["camera_look"]}),
                             CallRecord("camera_look", {}, False, error="the camera did not answer"),
                             CallRecord("find_tools", {"need": "troubleshoot"}, True, {"tools": ["diagnose"]}),
                             CallRecord("diagnose", {"part": "camera"}, True, {"camera": "not plugged in"})])
        self.assertIsNone(notes)


class InnerNoteTest(unittest.TestCase):
    def test_a_check_is_its_own_thought_not_the_user(self):
        from somni_studio.engine.agent import inner
        note = inner("I have not said anything yet.")
        self.assertEqual(note["role"], "system")
        self.assertIn("not something the user said", note["content"])


if __name__ == "__main__":
    unittest.main()
