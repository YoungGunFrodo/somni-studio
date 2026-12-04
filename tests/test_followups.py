"""Doing what was asked: no claims without a tool, scenes, exact names."""
import unittest
from unittest import mock

from somni_studio.engine.agent import Step, ToolAgent
from somni_studio.tools import catalog
from somni_studio.tools.catalog import BY_NAME, ToolContext, run_tool
from tests.fakes import check_answers

CONFIG = {"url": "http://ha.test", "token": "t"}


def context(question):
    return ToolContext(integration_config=lambda _id: CONFIG, integration_ready=lambda i: i == "home_assistant",
                       allowed_domains=frozenset({"light"}), question=question)


class NoClaimWithoutAToolTest(unittest.TestCase):
    def agent(self, question, steps, checks=("DONE",)):
        """`checks`: the model's answers to the goal check, which every reply goes through."""
        steps, checks = iter(steps), list(checks)
        backend = mock.Mock(step=mock.Mock(side_effect=lambda *a, **k: next(steps)),
                            complete=mock.Mock(side_effect=check_answers(checks)))
        ctx = context(question)
        ctx.device_names = lambda: ["Office light (light.office_1)"]
        tools = [BY_NAME[n] for n in ("home_states", "home_control", "memory_remember")]
        return ToolAgent(backend, ctx, mock.Mock()), tools

    def test_it_is_sent_back_to_use_a_tool(self):
        agent, tools = self.agent("put the lights on the cozy setting", [
            None,                                                              # decided: no tool
            Step(calls=[{"name": "home_control", "arguments": {"entity_id": "light.office_1", "action": "set",
                                                               "scene": "Cozy"}}]),
            Step(text="The office light is on Cozy, sir.")],
            checks=["NEXT: put the office light on the Cozy scene", "DONE"])
        with mock.patch("somni_studio.engine.agent.run_tool", side_effect=lambda n, a, c: catalog.CallRecord(
                n, a, True, {"done": "turn_on light.office_1", "now": {"name": "Office light", "state": "on"}})):
            result = agent.run("put the lights on the cozy setting", [], tools)
        self.assertEqual([r.name for r in result.calls], ["home_control"])

    def test_a_server_reply_without_a_tool_is_sent_back_too(self):
        """A server answers in the same call: no tool comes back as text, not None (2026-11-25 on llama.cpp:
        "I'll turn off the office lights. Let me set that up." and nothing done)."""
        agent, tools = self.agent("turn the office lights off", [
            Step(text="I'll turn off the office lights. Let me set that up."),
            Step(calls=[{"name": "home_control", "arguments": {"entity_id": "light.office_1", "action": "turn_off"}}]),
            Step(text="The office light is off.")],
            checks=["UNTRUE: says it will turn them off, but nothing was done", "DONE"])
        with mock.patch("somni_studio.engine.agent.run_tool", side_effect=lambda n, a, c: catalog.CallRecord(
                n, a, True, {"done": "turn_off light.office_1", "now": {"name": "Office light", "state": "off"}})):
            result = agent.run("turn the office lights off", [], tools)
        self.assertEqual([r.name for r in result.calls], ["home_control"])
        self.assertEqual(result.text, "The office light is off.")

    def test_still_no_tool_means_saying_so(self):
        agent, tools = self.agent("make them purple", [None, Step(text="They are purple now."),
                                                       Step(text="I couldn't change them, sir.")],
                                  checks=["NEXT: make the lights purple", "STUCK: no tool changed them"])
        result = agent.run("make them purple", [], tools)
        self.assertIn("couldn't", result.text)

    def test_other_requests_are_left_alone(self):
        agent, tools = self.agent("write a poem on love", [None])
        self.assertIsNone(agent.run("write a poem on love", [], tools))


class ScenesAndNamesTest(unittest.TestCase):
    STATES = [{"entity_id": "light.office_1", "name": "Office light", "state": "on"},
              {"entity_id": "light.office_2", "name": "Office light 2", "state": "on"}]

    def control(self, args, question="put the office light on the cozy setting"):
        with mock.patch.object(catalog.HOME, "states", return_value=self.STATES), \
                mock.patch.object(catalog.HOME, "attributes", return_value={"effect_list": ["Ocean", "Cozy"]}), \
                mock.patch.object(catalog.HOME, "call", return_value={"state": "on"}) as call:
            out = run_tool("home_control", args, context(question))
        return out, call

    def test_a_scene_by_name_or_as_a_color(self):
        out, call = self.control({"entity_id": "Office light", "action": "set", "scene": "cozy setting"})
        self.assertTrue(out.ok, out.error)
        self.assertEqual(call.call_args.args[1:], ("light.office_1", "turn_on", {"effect": "Cozy"}),
                         "'Office light' is the exact name, not also 'Office light 2'")
        out, call = self.control({"entity_id": "light.office_2", "action": "set", "color": "cozy"})
        self.assertEqual(call.call_args.args[3], {"effect": "Cozy"})
        out, _ = self.control({"entity_id": "light.office_2", "action": "set", "scene": "disco"})
        self.assertIn("its scenes are: Ocean, Cozy", out.error)

    def test_the_office_lights_means_both(self):
        """Measured three times: 'the office lights' turned on one of the two."""
        rooms = {"light.office_1": "Office", "light.office_2": "Office", "light.hall": "Hall",
                 "sensor.office_power": "Office"}
        with mock.patch.object(catalog.HOME, "rooms", return_value=rooms), \
                mock.patch.object(catalog.HOME, "call", side_effect=lambda c, e, s, d, expect=None:
                                  {"entity_id": e, "name": e, "state": expect}) as call:
            out = run_tool("home_control", {"entity_id": "light.office_1", "action": "turn_on"},
                           context("turn the office lights on"))
            self.assertTrue(out.ok, out.error)
            self.assertEqual([c.args[1] for c in call.call_args_list], ["light.office_1", "light.office_2"])
            self.assertEqual(call.call_args.kwargs["expect"], "on")
            self.assertIn("light.office_2 is on", out.summary())
            call.reset_mock()
            run_tool("home_control", {"entity_id": "light.office_1", "action": "turn_on"},
                     context("turn on office light 1"))
            self.assertEqual([c.args[1] for c in call.call_args_list], ["light.office_1"], "one light: one light")

    def test_a_light_that_did_not_change_is_said_plainly(self):
        """'done: turn_on light.x' read as success while 'now' showed it off (2026-11-29)."""
        for state, extra in (("off", ""), ("unavailable", "off at the wall")):
            with mock.patch.object(catalog.HOME, "call", return_value={"entity_id": "light.office_1",
                                                                       "name": "Office light", "state": state}):
                out = run_tool("home_control", {"entity_id": "light.office_1", "action": "turn_on"},
                               context("turn on office light 1"))
            self.assertTrue(out.ok, "sent; it may only be slow")
            self.assertEqual(out.result["not_changed"], {"Office light": state})
            self.assertIn("did NOT turn on", out.for_model())
            self.assertIn(extra, out.result["note"])
        with mock.patch.object(catalog.HOME, "call", return_value={"entity_id": "light.office_1", "state": "on"}):
            out = run_tool("home_control", {"entity_id": "light.office_1", "action": "turn_on"},
                           context("turn on office light 1"))
        self.assertNotIn("not_changed", out.result)

    def test_lights_report_their_color_and_scene(self):
        from somni_studio.integrations.home_assistant import _friendly
        blue = _friendly({"entity_id": "light.a", "state": "on",
                          "attributes": {"friendly_name": "A", "color_mode": "rgb", "rgb_color": [0, 0, 255]}})
        self.assertEqual(blue["color"], "blue")
        cozy = _friendly({"entity_id": "light.a", "state": "on",
                          "attributes": {"friendly_name": "A", "effect": "Cozy", "effect_list": ["Cozy", "Ocean"]}})
        self.assertEqual((cozy["scene"], cozy["scenes"]), ("Cozy", 2))


if __name__ == "__main__":
    unittest.main()
