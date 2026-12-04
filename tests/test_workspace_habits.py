"""workspace W6: habits become routines only when earned, one correction demotes them, and a routine runs its calls."""
import unittest
from unittest import mock

from somni_studio.engine import routines
from somni_studio.tools.catalog import CallRecord
from somni_studio.workspace.habits import MIN_SUCCESSES, Habits


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def turn(h, question, calls, ok=True):
    h.started(question)
    for name, args in calls:
        h.called(name, args)
        h.result(ok)
    return h.finished()


LIGHTS = [("home_control", {"entity": "light.office", "action": "turn_off"})]


class HabitsTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.h = Habits(None, clock=self.clock, read_only_tools={"weather", "home_states"})

    def repeat(self, n, question="turn off the office lights", calls=LIGHTS, every=86400 / 2):
        promoted = None
        for _ in range(n):
            self.clock.t += every
            promoted = turn(self.h, question, calls) or promoted
        return promoted

    def test_earned_after_enough_good_turns_on_different_days(self):
        self.assertIsNone(self.repeat(MIN_SUCCESSES - 1))
        self.assertIsNotNone(self.repeat(1))
        self.assertIsNotNone(self.h.routine_for("please turn off the office lights"))
        self.assertIsNone(self.h.routine_for("turn on the kitchen lights"))

    def test_not_from_one_busy_afternoon(self):
        self.assertIsNone(self.repeat(MIN_SUCCESSES + 3, every=60))

    def test_a_correction_demotes_it(self):
        self.repeat(MIN_SUCCESSES)
        self.assertIsNotNone(self.h.routine_for("turn off the office lights"))
        self.clock.t += 3600
        turn(self.h, "turn off the office lights", LIGHTS)
        self.clock.t += 30
        self.assertEqual(self.h.corrected(), 1)
        self.assertIsNone(self.h.routine_for("turn off the office lights"))

    def test_look_ups_and_some_actions_never_become_routines(self):
        self.repeat(MIN_SUCCESSES + 2, "what's the weather", [("weather", {"place": "here"})])
        self.repeat(MIN_SUCCESSES + 2, "remind me at 6", [("schedule", {"when": "6pm"})])
        self.assertEqual(self.h.snapshot()["routines"], [])

    def test_a_failed_turn_does_not_count(self):
        for _ in range(MIN_SUCCESSES + 2):
            self.clock.t += 43200
            self.h.started("turn off the office lights")
            self.h.called(*LIGHTS[0])
            self.h.result(False)
            self.h.finished()
        self.assertIsNone(self.h.routine_for("turn off the office lights"))


class RoutineRunTest(unittest.TestCase):
    def tearDown(self):
        routines.ROUTINES = None

    def test_runs_its_calls_without_the_model(self):
        routines.ROUTINES = lambda q: {"request": q, "calls": [["home_control", {"entity": "light.office"}]]}
        events = []
        with mock.patch.object(routines, "run_tool",
                               return_value=CallRecord("home_control", {}, True, {"changed": ["Office light"]})):
            out = routines.try_routine("turn off the office lights", [], mock.Mock(), lambda k, **p: events.append(k))
        self.assertTrue(out.text.startswith("Done, sir"))
        self.assertEqual(len(out.calls), 1)

    def test_a_failure_is_said_plainly(self):
        routines.ROUTINES = lambda q: {"request": q, "calls": [["home_control", {}], ["home_control", {}]]}
        with mock.patch.object(routines, "run_tool",
                               return_value=CallRecord("home_control", {}, False, error="unavailable")):
            out = routines.try_routine("turn off the office lights", [], mock.Mock(), lambda k, **p: None)
        self.assertIn("failed: unavailable", out.text)
        self.assertEqual(len(out.calls), 1)                    # it stops at the first failure

    def test_never_for_later_risky_or_lesson_requests(self):
        routines.ROUTINES = lambda q: {"request": q, "calls": [["home_control", {}]]}
        lesson = [mock.Mock(key="lesson/office-lights")]
        self.assertIsNone(routines.try_routine("turn off the office lights at 6pm", [], mock.Mock(), None))
        self.assertIsNone(routines.try_routine("unlock the front door", [], mock.Mock(), None))
        self.assertIsNone(routines.try_routine("turn off the office lights", lesson, mock.Mock(), None))

    def test_off_means_off(self):
        self.assertIsNone(routines.try_routine("turn off the office lights", [], mock.Mock(), None))


if __name__ == "__main__":
    unittest.main()
