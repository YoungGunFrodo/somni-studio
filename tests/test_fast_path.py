"""The fast path: plain device commands go to Home Assistant alone; anything else to the model."""
import unittest
from types import SimpleNamespace
from unittest import mock

from somni_studio.engine import fast_path
from somni_studio.integrations import ha_features
from somni_studio.integrations.base import CheckFailed
from somni_studio.tools.catalog import ToolContext, ToolFailed, run_tool


def ctx(ready=True, question=""):
    return ToolContext(integration_config=lambda _id: {"url": "http://ha.test", "token": "t"},
                       integration_ready=lambda _id: ready, allowed_domains=frozenset({"light"}),
                       question=question)


DONE = {"asked": "", "home_assistant_said": "Turned off the lights", "result": "action_done",
        "changed": ["Office", "Office light", "Office light 2"]}


class SimpleTest(unittest.TestCase):
    def test_plain_commands_are_simple(self):
        for q in ("turn off the office lights", "Turn the office lights on", "set the office light to 40%",
                  "make the office lights blue", "office lights off", "switch on the kitchen fan"):
            self.assertTrue(fast_path.simple_command(q), q)

    def test_anything_needing_thought_is_not(self):
        for q in ("is the office light on?", "what's the weather", "turn on the lights at 6pm",
                  "turn off the office lights and play some music", "make them purple",
                  "make the office cozy", "turn the lights on then tell me the news", "unlock the front door",
                  "open the garage", "turn the lights back on", "remember that I like the lights dim",
                  "turn on the lights in the office every morning"):
            self.assertFalse(fast_path.simple_command(q), q)

    def test_a_time_said_any_way_is_for_later(self):
        # 2026-11-30 R-snug-later-2: "in a quarter of an hour" went to the fast path; the lamp went off at once
        for q in ("switch the snug lamp off in a quarter of an hour", "turn the office light off in ten minutes",
                  "turn off the office light in a few minutes", "turn the office light off in an hour and a half",
                  "turn on the office light in a bit", "turn the fan off in 2 hrs", "switch the office light on soon",
                  "turn the office light on this evening", "turn on the office light on Friday",
                  "turn off the office light in 30 more minutes", "turn the heater off in five"):
            self.assertFalse(fast_path.simple_command(q), q)


class TryFastTest(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.emit = lambda kind, **kw: self.events.append((kind, kw))

    def test_home_assistant_does_it_without_the_model(self):
        with mock.patch.object(ha_features, "assist", return_value=DONE) as assist:
            result = fast_path.try_fast("turn off the office lights", [], ctx(), self.emit)
        assist.assert_called_once()
        self.assertEqual(result.text, "Turned off the lights, sir.")
        self.assertEqual([r.name for r in result.calls], ["home_assist"])
        self.assertTrue(result.calls[0].ok)
        self.assertEqual(result.messages[1]["tool_calls"][0]["function"]["name"], "home_assist",
                         "kept like a tool turn, so a correction links to it")

    def test_not_understood_goes_to_the_model(self):
        out = {"result": "error", "home_assistant_said": "Sorry, I couldn't understand that"}
        with mock.patch.object(ha_features, "assist", return_value=out):
            self.assertIsNone(fast_path.try_fast("turn on the dining lights", [], ctx(), self.emit))
        self.assertEqual(self.events, [], "nothing shown when it falls through")

    def test_unreachable_or_not_connected_goes_to_the_model(self):
        with mock.patch.object(ha_features, "assist", side_effect=CheckFailed("down")):
            self.assertIsNone(fast_path.try_fast("turn off the office lights", [], ctx(), self.emit))
        with mock.patch.object(ha_features, "assist") as assist:
            self.assertIsNone(fast_path.try_fast("turn off the office lights", [], ctx(ready=False), self.emit))
            assist.assert_not_called()

    def test_a_lesson_on_the_topic_sends_it_to_the_model(self):
        lesson = SimpleNamespace(key="lesson/office-lights", summary="both office lights")
        with mock.patch.object(ha_features, "assist") as assist:
            self.assertIsNone(fast_path.try_fast("turn on the office lights", [lesson], ctx(), self.emit))
            assist.assert_not_called()

    def test_a_partial_failure_is_said_plainly(self):
        out = {**DONE, "changed": ["Office light"], "failed": ["Office light 2"], "result": "partly done"}
        with mock.patch.object(ha_features, "assist", return_value=out):
            result = fast_path.try_fast("turn off the office lights", [], ctx(), self.emit)
        self.assertIn("Office light 2 didn't respond", result.text)
        self.assertNotIn("Turned off", result.text)


class ConfirmTest(unittest.TestCase):
    """Home Assistant's "Turned on the light" is checked against the device (2026-11-29)."""

    def run_fast(self, states, ask="turn on the utility light"):
        out = {"asked": ask, "home_assistant_said": "Turned on the lights", "result": "action_done",
               "changed": ["Utility light"], "_targets": {"light.utility": "Utility light"}}
        reads = iter(states)
        with mock.patch.object(ha_features, "assist", return_value=out), \
                mock.patch.object(ha_features, "_call", side_effect=lambda *a, **k: {"state": next(reads)}), \
                mock.patch.object(ha_features, "CONFIRM_GAP_S", 0):
            return fast_path.try_fast(ask, [], ctx(), lambda *a, **k: None)

    def test_a_light_that_came_on_is_done(self):
        result = self.run_fast(["off", "on"])
        self.assertEqual(result.text, "Turned on the lights, sir.")
        self.assertTrue(result.calls[0].ok)

    def test_an_unavailable_light_is_not_done(self):
        result = self.run_fast(["unavailable"])
        self.assertIn("Utility light didn't respond", result.text)
        self.assertIn("unavailable", result.text)
        self.assertFalse(result.calls[0].ok)

    def test_a_light_that_stays_off_is_not_done(self):
        result = self.run_fast(["off"] * ha_features.CONFIRM_READS)
        self.assertIn("still off", result.text)
        self.assertNotIn("Turned on", result.text)

    def test_nothing_to_check_without_ids(self):
        with mock.patch.object(ha_features, "_call") as call:
            out = ha_features.confirm({}, {"result": "action_done", "changed": ["x"]}, "turn on x")
        call.assert_not_called()
        self.assertEqual(out["changed"], ["x"])


class RiskyTest(unittest.TestCase):
    def test_home_assist_will_not_unlock_doors(self):
        with mock.patch.object(ha_features, "assist") as assist:
            q = "unlock the front door"
            record = run_tool("home_assist", {"request": q}, ctx(question=q))
        self.assertFalse(record.ok)
        assist.assert_not_called()
        self.assertIsNotNone(ToolFailed)


if __name__ == "__main__":
    unittest.main()
