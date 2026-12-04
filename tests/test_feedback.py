"""engine/feedback.py: what the house showed after a tool turn, kept as evidence for the sleep's teacher."""
import json
import tempfile
import time
import unittest
from pathlib import Path

from somni_studio.engine import feedback, lessons

SOMNI = "somni-user"
STAMP = "2026-11-25 17:23"
AT = time.mktime(time.strptime(STAMP, "%Y-%m-%d %H:%M"))


def turn(tid="t1", entity="light.office_1", action="turn_on", stamp=STAMP, error=False):
    return {"id": tid, "time": stamp, "request": "office light on", "answer": "Done, sir.",
            "steps": [{"role": "user", "content": "office light on"},
                      {"role": "assistant", "content": "", "tool_calls": [
                          {"id": "c0", "function": {"name": "home_control",
                                                    "arguments": {"entity_id": entity, "action": action}}}]},
                      {"role": "tool", "tool_call_id": "c0", "name": "home_control",
                       "content": '{"error": "no such device"}' if error else '{"result": {"now": {"state": "on"}}}'}]}


def entry(after_s, state, user=None, service=None, event="call_service"):
    when = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(AT + after_s))
    return {"when": when, "state": state, "context_user_id": user, "context_service": service,
            "context_event_type": event if user or service else None}


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp())

    def write(self, *rows):
        with (self.home / lessons.FILE).open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    def test_switched_back_by_someone_else_is_evidence(self):
        self.write(turn())
        book = [entry(5, "on", SOMNI, "turn_on"), entry(70, "off")]
        rows = feedback.check(self.home, lambda s, e, ent: book, now=AT + 3600)
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["of"], rows[0]["state"], rows[0]["after_s"]), ("t1", "off", 65))
        self.assertIn("wall switch", rows[0]["by"])
        said = [c for c in lessons.corrections(self.home) if c["id"] == rows[0]["id"]]
        self.assertEqual(len(said), 1, "the teacher reads it with the turn")
        self.assertEqual(said[0]["wrong"]["id"], "t1")

    def test_somni_s_own_changes_and_late_ones_are_not(self):
        later = time.strftime("%Y-%m-%d %H:%M", time.localtime(AT + 300))
        self.write(turn(), turn("t2", action="turn_off", stamp=later))
        book = [entry(5, "on", SOMNI, "turn_on"), entry(305, "off", SOMNI, "turn_off"),
                entry(feedback.WINDOW_S + 400, "on", SOMNI, "turn_on")]
        self.assertEqual(feedback.check(self.home, lambda s, e, ent: book, now=AT + 7200), [])

    def test_the_user_s_app_on_the_same_account_still_counts(self):
        # 2026-11-30: Somni signs in to Home Assistant as the user, so the logbook's user cannot tell them apart
        self.write(turn())
        book = [entry(5, "on", SOMNI, "turn_on"), entry(240, "off", SOMNI, "turn_off")]
        rows = feedback.check(self.home, lambda s, e, ent: book, now=AT + 3600)
        self.assertEqual([r["after_s"] for r in rows], [235])
        self.assertIn("app", rows[0]["by"])

    def test_checked_once_and_not_before_its_window_has_passed(self):
        self.write(turn())
        book = [entry(5, "on", SOMNI, "turn_on"), entry(70, "off")]
        read = lambda s, e, ent: book  # noqa: E731
        self.assertEqual(feedback.check(self.home, read, now=AT + 120), [], "still inside its window")
        self.assertEqual(len(feedback.check(self.home, read, now=AT + 3600)), 1)
        self.assertEqual(feedback.check(self.home, read, now=AT + 3600), [], "already checked")

    def test_no_home_assistant_waits(self):
        self.write(turn())

        def away(*_):
            raise OSError("down")
        self.assertEqual(feedback.check(self.home, away, now=AT + 3600), [])
        book = [entry(5, "on", SOMNI, "turn_on"), entry(70, "off")]
        self.assertEqual(len(feedback.check(self.home, lambda s, e, ent: book, now=AT + 3600)), 1, "tried again")

    def test_set_is_a_turn_on(self):
        self.write(turn(action="set"))
        self.assertEqual(feedback.check(self.home, lambda s, e, ent: [entry(5, "on", SOMNI, "turn_on")],
                                        now=AT + 3600), [])

    def test_a_change_before_the_turn_is_not_about_it(self):
        # 2026-11-30 dry run on the real log: a light switched off 13 s before the turn, in its minute, was counted
        self.write(turn())
        book = [entry(-13, "off", SOMNI, "turn_off"), entry(20, "on", SOMNI, "turn_on"), entry(56, "off", SOMNI, "turn_off")]
        rows = feedback.check(self.home, lambda s, e, ent: book, now=AT + 3600)
        self.assertEqual([r["after_s"] for r in rows], [36])

    def test_a_failed_call_is_not_checked(self):
        self.assertEqual(feedback.acted(turn(error=True)), [])
        self.assertEqual(feedback.acted(turn()), [("light.office_1", "turn_on")])

    def test_what_follows_a_reminder_is_linked_to_the_turn_that_set_it(self):
        describe = "washing: remind: check the washing (once at 18:00)"
        setter = {"id": "r1", "time": "2026-11-25 17:00", "request": "remind me at 6 to check the washing",
                  "steps": [{"role": "tool", "content": json.dumps({"result": {"scheduled": describe}})}]}
        self.write(setter)
        row = feedback.reminder_went_off(self.home, describe, "check the washing", 1)
        self.assertEqual(row["of"], "r1")
        self.write({"id": "n1", "time": row["time"], "request": "remind me again in 10 minutes", "steps": []})
        linked = [c for c in lessons.corrections(self.home) if c["id"] == row["id"]]
        self.assertEqual(len(linked), 1)
        self.assertEqual(linked[0]["fixed"]["id"], "n1")
        self.assertIn("remind me again", linked[0]["said"])
        self.assertIsNone(feedback.reminder_went_off(self.home, "not made here", "x", 1))



class TeacherSeesTheHouseTest(unittest.TestCase):
    def test_the_day_s_review_shows_what_the_house_did_after(self):
        from somni_studio.lab import teacher as teach_night
        home = Path(tempfile.mkdtemp())
        with (home / lessons.FILE).open("w", encoding="utf-8") as f:
            f.write(json.dumps(turn()) + "\n")
            f.write(json.dumps({"id": "w1", "kind": "world", "signal": "override", "of": "t1",
                                "detail": "light.office_1 was set to off again about 36 seconds after this"}) + "\n")
        day = teach_night.day_turns(home, "")
        self.assertEqual(len(day), 1, "a world row is not a request")
        self.assertIn("36 seconds", day[0]["house_after"][0])


if __name__ == "__main__":
    unittest.main()
