"""Learning from the user's corrections: what follows a tool turn is linked at wake; the teacher decides at sleep
whether it was a correction, and writes the lesson."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from somni_studio.engine import lessons

ACTS = {"home_control", "home_assist"}


def agent_result(calls, text):
    steps = [{"role": "user", "content": "x"}]
    for name, args in calls:
        steps.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": name, "arguments": args}}]})
    records = [SimpleNamespace(name=n, ok=True, arguments=a, result={"now": {"state": "on"}}) for n, a in calls]
    return SimpleNamespace(messages=steps + [{"role": "assistant", "content": text}], text=text, calls=records,
                           corrections=[])


class NoticeTest(unittest.TestCase):
    def test_a_correction_links_the_wrong_turn_and_the_fix(self):
        with tempfile.TemporaryDirectory() as home:
            home = Path(home)
            wrong = lessons.record(home, "turn the office lights on", [],
                                   agent_result([("home_control", {"entity_id": "light.office_1",
                                                                   "action": "turn_on"})],
                                                "The office lights are on."), ACTS, day=1)
            lessons.record(home, "only one turned on, i want both", [],
                           agent_result([("home_assist", {"request": "turn on the office lights"})], "Both on."),
                           ACTS, day=1, follows=wrong["id"])
            [c] = lessons.corrections(home)
            self.assertEqual(c["wrong"]["request"], "turn the office lights on")
            self.assertEqual(c["said"], "only one turned on, i want both")
            self.assertIn("home_assist", lessons._calls(c["fixed"]))
            lessons.record_followup(home, wrong["id"], "they are still off", day=1)
            self.assertEqual([x["fixed"] for x in lessons.corrections(home)][1], None, "nothing fixed it")


class SleepTest(unittest.TestCase):
    def setUp(self):
        from sleepai.memory.store import MemoryStore
        self.dir = tempfile.TemporaryDirectory()
        self.home = Path(self.dir.name)
        self.store = MemoryStore(self.home / "memory.db")
        wrong = lessons.record(self.home, "turn the office lights on", [],
                               agent_result([("home_control", {"entity_id": "light.office_1", "action": "turn_on"})],
                                            "Done."), ACTS, day=1)
        lessons.record(self.home, "only one turned on", [], agent_result([], "Sorry."), ACTS, day=1,
                       follows=wrong["id"])

    def tearDown(self):
        self.store.db.close()
        self.dir.cleanup()

    def test_a_correction_becomes_a_lesson_memory_once(self):
        asked = []

        def chat(messages):
            asked.append(messages[0]["content"])
            return ("TOPIC: office lights\nLESSON: When the user says 'the office lights' they mean every light "
                    "in the Office (Office light and Office light 2), not just one.")
        made = lessons.form(self.home, self.store, chat, day=2)
        self.assertEqual(len(made), 1)
        memory = self.store.active_by_key("lesson/office-lights")
        self.assertEqual((memory.strength, memory.tags), ("user-confirmed", ["lesson"]))
        self.assertTrue(memory.eligible, "sleep trains it in like any confirmed memory")
        self.assertIn("only one turned on", asked[0])
        self.assertIn("home_control(entity_id=light.office_1", asked[0])
        self.assertEqual(lessons.form(self.home, self.store, chat, day=3), [], "each correction is learned once")

    def test_the_teacher_decides_what_was_a_correction(self):
        """No word list: a message after a tool turn that does not say it was wrong makes no lesson."""
        self.assertEqual(lessons.form(self.home, self.store, lambda m: "NONE", day=2), [])
        self.assertIn("NONE", lessons.LESSON_PROMPT)
        self.assertEqual(lessons.form(self.home, self.store, lambda m: "TOPIC: x\nLESSON: never mind", day=3), [],
                         "read once, even when it was not one")

    def test_rows_from_before_still_read(self):
        """Rows written before 2026-11-26 say "corrects"."""
        old = {"id": "old1", "corrects": lessons._rows(self.home)[0]["id"], "request": "still off", "steps": []}
        with (self.home / lessons.FILE).open("a", encoding="utf-8") as f:
            f.write(json.dumps(old) + "\n")
        self.assertIn("old1", [c["id"] for c in lessons.corrections(self.home)])

    def test_an_echoed_template_is_not_saved(self):
        made = lessons.form(self.home, self.store, lambda m: "TOPIC: two to four words naming what the lesson "
                            "is about\nLESSON: one sentence in the third person about it", day=2)
        self.assertEqual(made, [])

    def test_sleep_runs_it_after_memory_formation(self):
        from unittest import mock

        from somni_studio.somni import memory_check
        from somni_studio.somni.hooks import StudioHooks
        created = []
        teacher = SimpleNamespace(_chat=lambda messages, temperature, max_tokens:
                                  "<think>hm</think>TOPIC: office lights\nLESSON: When the user says 'the office "
                                  "lights' they mean both Office lights.")
        system = SimpleNamespace(store=self.store, teacher=teacher)
        with mock.patch.object(memory_check, "check", lambda store, ids, home, ask=None:
                               {"kept": list(ids), "retired": []}):
            StudioHooks(str(self.home)).after_formation(system, SimpleNamespace(created=created), 2)
        self.assertEqual(len(created), 1, "the lesson joins this sleep's new memories, so it is trained tonight")
        self.assertTrue(json.loads((self.home / lessons.FORMED).read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
