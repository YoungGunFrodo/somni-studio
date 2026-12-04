"""engine/planner.py: plan every step first, do them, check them in the house, say what was done (2026-12-02)."""
import json
import unittest
from unittest import mock

from somni_studio.engine import planner
from somni_studio.engine.agent import Step
from somni_studio.tools.catalog import BY_NAME, CallRecord, ToolContext


class House:
    """A tiny house and schedule behind run_tool: what the planner reads and changes."""

    def __init__(self, on=("light.pantry",), jobs=(), broken=()):
        self.on, self.jobs, self.broken, self.calls = set(on), list(jobs), set(broken), []

    def run_tool(self, name, args, ctx):
        self.calls.append((name, dict(args)))
        if name == "find_tools":
            return CallRecord(name, args, True, {"tools": [{"name": "home_control"}, {"name": "reminder"}]})
        if name == "home_states":
            rows = [{"entity_id": e, "name": e.split(".")[1], "state": "on" if e in self.on else "off"}
                    for e in ("light.pantry", "light.barn_1", "light.barn_2", "switch.well_pump")]
            return CallRecord(name, args, True, {"devices": rows, "count": len(rows)})
        if name == "schedule_list":
            return CallRecord(name, args, True, {"scheduled": [{"id": i, "job": j} for i, j in enumerate(self.jobs)],
                                                 "count": len(self.jobs)})
        if name == "home_control":
            eid = args["entity_id"]
            if eid not in self.broken:
                (self.on.add if args["action"] == "turn_on" else self.on.discard)(eid)
            return CallRecord(name, args, True, {"done": eid})
        if name == "reminder":
            self.jobs.append(f"remind: {args['what']} ({args['when']})")
            return CallRecord(name, args, True, {"id": len(self.jobs)})
        return CallRecord(name, args, False, error="not in this house")


class Model:
    """Plans are what the script says; the reply is the last step."""

    def __init__(self, plans, reply="Done, sir."):
        self.plans, self.reply, self.prompts, self.said = list(plans), reply, [], []

    def complete(self, messages, max_new, should_stop=None):
        self.prompts.append(messages[0]["content"])
        return json.dumps(self.plans.pop(0)) if self.plans else '{"steps": []}'

    def step(self, messages, tools, first):
        self.said.append(messages[-1]["content"])
        return Step(text=self.reply)


def ctx():
    c = ToolContext(integration_config=lambda _id: {}, integration_ready=lambda i: True,
                    allowed_domains=frozenset({"light", "switch"}), question="")
    c.device_names = lambda: []
    c.mentioned_devices = lambda _q: []
    return c


def run(question, model, house):
    tools = [BY_NAME[n] for n in ("home_control", "reminder", "schedule_list", "home_states")]
    with mock.patch.object(planner, "run_tool", house.run_tool), \
            mock.patch.object(planner, "available_tools", lambda _c: [BY_NAME[n] for n in (
                "find_tools", "home_states", "schedule_list", "home_control", "reminder")]):
        return planner.PlanAgent(model, ctx(), mock.Mock()).run(question, [], tools, [])


class PlannerTest(unittest.TestCase):
    def test_every_step_is_done_and_the_house_and_schedule_were_read_first(self):
        house = House()
        model = Model([{"steps": [
            {"tool": "home_control", "args": {"entity_id": "light.barn_1", "action": "turn_on"}},
            {"tool": "home_control", "args": {"entity_id": "light.barn_2", "action": "turn_on"}},
            {"tool": "reminder", "args": {"what": "switch the barn lights off", "when": "in 30 minutes"}}]}])
        result = run("barn lights on and remind me in half an hour to switch them off", model, house)
        self.assertEqual(house.on, {"light.pantry", "light.barn_1", "light.barn_2"})
        self.assertEqual(len(house.jobs), 1)
        self.assertEqual([c[0] for c in house.calls[:3]], ["find_tools", "home_states", "schedule_list"])
        self.assertIn("light.pantry: pantry, on", model.prompts[0], "the plan is written knowing the house")
        self.assertEqual(result.text, "Done, sir.")
        self.assertEqual(result.messages[-1], {"role": "assistant", "content": "Done, sir."})
        self.assertTrue(any(m.get("tool_calls") for m in result.messages), "the turn reads as tool calls")

    def test_a_step_that_did_not_take_is_planned_again_once(self):
        house = House(broken={"light.barn_1"})
        model = Model([{"steps": [{"tool": "home_control", "args": {"entity_id": "light.barn_1", "action": "turn_on"}}]},
                       {"steps": [{"tool": "home_control", "args": {"entity_id": "light.barn_1", "action": "turn_on"}}]}])
        result = run("barn light on", model, house)
        self.assertIn("light.barn_1 should be on but is off", model.prompts[1], "told what did not take")
        self.assertEqual(len(model.prompts), 2, "planned again once, no more")
        self.assertIn("did not work", model.said[-1], "the reply must say so")
        self.assertTrue(result.corrections)

    def test_ask_and_cannot_reach_the_reply(self):
        house = House()
        model = Model([{"steps": [], "ask": "When should I remind you, sir?", "cannot": "order things online"}])
        run("order feed and remind me to call the vet", model, house)
        self.assertIn("When should I remind you", model.said[-1])
        self.assertIn("order things online", model.said[-1])
        self.assertEqual(house.jobs, [], "nothing guessed")

    def test_a_tool_it_was_not_given_is_not_run(self):
        house = House()
        model = Model([{"steps": [{"tool": "web_search", "args": {"query": "x"}}]}])
        result = run("search the web", model, house)
        self.assertNotIn("web_search", [c[0] for c in house.calls])
        self.assertFalse([r for r in result.calls if r.name == "web_search"][0].ok)

    def test_no_plan_hands_the_request_to_the_tool_loop(self):
        class Mute(Model):
            def complete(self, messages, max_new, should_stop=None):
                return "I think I should turn on the lights."
        self.assertIsNone(run("lights on", Mute([]), House()))

    def test_the_plan_parser(self):
        self.assertEqual(planner.parse_plan('<think>x</think>{"steps": [{"tool": "a", "args": {"b": 1}}], "ask": ""}'),
                         {"steps": [{"tool": "a", "args": {"b": 1}}], "ask": "", "cannot": ""})
        self.assertIsNone(planner.parse_plan("no json here"))
        self.assertEqual(planner.expected(CallRecord("home_control", {"entity_id": "light.x", "action": "turn_off"},
                                                     True)), ("light.x", "off"))


if __name__ == "__main__":
    unittest.main()
