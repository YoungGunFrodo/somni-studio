import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import day_cases as dc  # noqa: E402


def turn(corrected=(), outcome="looked", calls=()):
    steps = [{"role": "user", "content": "q"}]
    for name, args in calls:
        steps.append({"role": "assistant", "tool_calls": [{"function": {"name": name, "arguments": args}}]})
    return {"id": "t1", "request": "turn off the office light", "steps": steps, "before": [],
            "outcome": outcome, "corrected": [{"kind": k, "wrong": "x"} for k in corrected], "time": "2026-12-01"}


class DayCases(unittest.TestCase):
    def test_a_turn_that_went_fine_is_not_a_case(self):
        self.assertIsNone(dc.case_of(turn(outcome="done (checked)"), []))

    def test_a_failed_house_action_is_checked_by_what_reads_back(self):
        c = dc.case_of(turn(outcome="failed", calls=[("home_control", '{"entity_id": "light.office", '
                                                                       '"action": "turn_off"}')]), [])
        self.assertEqual((c["check"], c["goal"]), ("evidence", {"states": {"light.office": "off"}}))

    def test_answering_without_a_tool_needs_a_tool_that_worked(self):
        c = dc.case_of(turn(corrected=["answered without using a tool"]), [])
        self.assertEqual((c["check"], c["goal"]), ("evidence", {"tool_used": True}))

    def test_stopping_short_is_judged_by_the_checker(self):
        self.assertEqual(dc.case_of(turn(corrected=["stopped before finishing"]), [])["check"], "checker")

    def test_the_users_own_correction_goes_to_the_teacher(self):
        c = dc.case_of(turn(), [{"said": "no, the other light"}])
        self.assertEqual(c["check"], "teacher")
        self.assertNotIn("goal", c)


if __name__ == "__main__":
    unittest.main()
