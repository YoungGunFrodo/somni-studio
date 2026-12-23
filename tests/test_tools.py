"""Tools: validation, the guards, device control rules, and the agent loop (with a scripted model)."""
import json
import unittest

from somni_studio.engine.agent import Step, ToolAgent, could_be_tool_call, parse_tool_calls, system_message
from somni_studio.events import EventType
from somni_studio.tools import catalog
from somni_studio.tools.catalog import BY_NAME, ToolContext, ToolFailed, available_tools, run_tool, validate


def context(question="", ha_ready=False, remember=None, request_sleep=None, domains=("light", "switch")):
    # Nothing set up unless ready (Home Assistant set up but not answering: tests/test_relocate.py).
    return ToolContext(integration_config=lambda i: {"url": "http://ha", "token": "t"} if ha_ready else {},
                       integration_ready=lambda i: ha_ready, allowed_domains=frozenset(domains),
                       remember=remember, request_sleep=request_sleep, question=question)


class ValidateTest(unittest.TestCase):
    def test_arguments_are_checked(self):
        tool = BY_NAME["home_control"]
        self.assertEqual(validate(tool, {"entity_id": "light.a", "action": "turn_on"}),
                         {"entity_id": "light.a", "action": "turn_on"})
        self.assertEqual(validate(tool, {"entity_id": "light.a", "action": "turn_on", "colour": "red"})["color"], "red",
                         "a near miss is the setting it meant")
        self.assertNotIn("domain", validate(tool, {"entity_id": "light.a", "action": "turn_on", "domain": "light"}),
                         "an extra setting is ignored, not a failed request")
        for bad in ({"entity_id": "light.a"}, {"entity_id": "light.a", "action": "explode"},
                    {"entity_id": 5, "action": "turn_on"}, "not an object"):
            with self.subTest(bad=bad), self.assertRaises(ToolFailed):
                validate(tool, bad)
        args = validate(tool, {"entity_id": "x.y", "action": "set", "brightness_pct": 40.0})
        self.assertEqual(args["brightness_pct"], 40, "a whole float is accepted as an integer")

    def test_tool_names_are_safe_for_openai_style_servers(self):
        import re
        self.assertTrue(all(re.fullmatch(r"[A-Za-z0-9_-]+", t.name) for t in catalog.TOOLS))


class AvailabilityTest(unittest.TestCase):
    def test_tools_need_their_connection_and_permissions(self):
        names = {t.name for t in available_tools(context())}
        self.assertEqual(names, {"clock_now", "computer_info", "system_status", "news", "briefing", "find_tools", "diagnose",
                                 "fix_part", "look_at_myself", "run_check"},
                         "nothing connected: self, computer and the news (no key needed)")
        names = {t.name for t in available_tools(context(ha_ready=True, remember=lambda t: 1,
                                                         request_sleep=lambda: None))}
        self.assertTrue({"clock_now", "memory_remember", "sleep_start", "home_states", "home_control"} <= names)

    def test_unknown_or_unavailable_tool(self):
        record = run_tool("home_control", {"entity_id": "light.a", "action": "turn_on"}, context())
        self.assertFalse(record.ok)
        self.assertIn("no tool", record.error)


class GuardTest(unittest.TestCase):
    def test_a_correction_can_be_remembered(self):
        """No word gate on "remember" (2026-11-26): a correction is something to keep, and what is saved still goes
        through sleep's checks and the morning review."""
        saved = []
        ctx = context("no, my favourite colour is green",
                      remember=lambda t, about="", replaces="": saved.append((t, about, replaces)) or "user/x")
        self.assertTrue(run_tool("memory_remember", {"fact": "The user's favourite colour is green.",
                                                     "about": "favourite colour",
                                                     "replaces": "user/favourite-colour"}, ctx).ok)
        ctx.question = "Please remember that my sister is called Ana"
        record = run_tool("memory_remember", {"fact": "My sister is called Ana."}, ctx)
        self.assertTrue(record.ok)
        self.assertEqual(saved, [("The user's favourite colour is green.", "favourite colour", "user/favourite-colour"),
                                 ("My sister is called Ana.", "", "")])
        ctx.remember = lambda *a, **k: None                  # the store refused it (lint): said, not claimed
        self.assertFalse(run_tool("memory_remember", {"fact": "x"}, ctx).ok)

    def test_which_tools_wait_to_be_asked(self):
        """No word list per tool (2026-11-26): each tool says whether it may only run when asked, and the agent's
        one check reads the conversation."""
        asked = {n for n, t in BY_NAME.items() if t.needs_asking({"action": "create", "preference": "less"})}
        self.assertEqual(asked, {"sleep_start", "fix_part", "device_connect", "speaker_say", "home_routine", "home_organize",
                                 "news"})
        self.assertFalse(BY_NAME["home_routine"].needs_asking({"action": "list"}), "looking is not acting")
        self.assertTrue(BY_NAME["home_discovered"].needs_asking({"action": "add"}))
        self.assertFalse(BY_NAME["news"].needs_asking({"topic": "sports"}))
        self.assertFalse(BY_NAME["home_control"].needs_asking({}), "devices: the goal check, not a permission")


class AskedTest(unittest.TestCase):
    """agent.ToolAgent._asked: one check, before any tool that waits to be asked."""

    def run_sleep(self, question, answer, history=()):
        slept = []
        prompts = []

        class Model(ScriptedBackend):
            def complete(self, messages, max_new):
                if messages[0]["content"].startswith("You are checking an action"):
                    prompts.append(messages[0]["content"])
                    if isinstance(answer, Exception):
                        raise answer
                    return answer
                return "DONE"
        backend = Model(Step(calls=[{"name": "sleep_start", "arguments": {}}]), Step(text="Okay."))
        ctx = context(question, request_sleep=lambda: slept.append(1))
        result = ToolAgent(backend, ctx, lambda *a, **k: None).run(question, [], available_tools(ctx), list(history))
        return result, slept, prompts, backend

    def test_yes_runs_it(self):
        result, slept, prompts, _ = self.run_sleep("ok, off you go then", "YES",
                                                   [{"role": "assistant", "content": "Shall I sleep now?"}])
        self.assertEqual(slept, [1])
        self.assertTrue(result.calls[0].ok)
        self.assertIn("Shall I sleep now?", prompts[0], "the check reads the conversation")
        self.assertIn("go to sleep: sleep_start()", prompts[0])

    def test_no_or_noise_or_a_failed_check_does_not(self):
        for answer in ("NO: they asked for a poem", "Hmm, maybe", RuntimeError("server down")):
            with self.subTest(answer=answer):
                result, slept, _, backend = self.run_sleep("write a poem", answer)
                self.assertEqual(slept, [])
                self.assertFalse(result.calls[0].ok)
                self.assertIn("the user did not ask for this", backend.seen[1][-1]["content"])

    def test_without_a_way_to_check_it_does_not(self):
        backend = ScriptedBackend(Step(calls=[{"name": "sleep_start", "arguments": {}}]), Step(text="Okay."))
        ctx = context("go to sleep", request_sleep=lambda: None)
        result = ToolAgent(backend, ctx, lambda *a, **k: None).run("go to sleep", [], available_tools(ctx))
        self.assertFalse(result.calls[0].ok)

    def test_the_answer(self):
        from somni_studio.engine.agent import parse_asked
        self.assertEqual(parse_asked("YES"), (True, ""))
        self.assertEqual(parse_asked("**Yes** (they said go ahead)"), (True, ""))
        self.assertEqual(parse_asked("NO: they only asked about it"), (False, "they only asked about it"))
        self.assertEqual(parse_asked(""), (False, ""))


class HomeControlTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self._states, self._call = catalog.HOME.states, catalog.HOME.call
        devices = [{"entity_id": "light.kitchen", "name": "Kitchen light", "state": "off"},
                   {"entity_id": "lock.front_door", "name": "Front door", "state": "locked"}]
        catalog.HOME.states = lambda config, search="", domain="", limit=40: [
            d for d in devices if all(w in d["name"].lower() for w in search.lower().split())]
        catalog.HOME.call = lambda config, entity, service, data=None, expect=None: (
            self.calls.append((entity, service, data)) or {"entity_id": entity, "name": entity, "state": "on"})

    def tearDown(self):
        catalog.HOME.states, catalog.HOME.call = self._states, self._call

    def test_control_by_name_and_by_id(self):
        ctx = context("turn on the kitchen light", ha_ready=True)
        self.assertTrue(run_tool("home_control", {"entity_id": "kitchen", "action": "turn_on"}, ctx).ok)
        self.assertTrue(run_tool("home_control", {"entity_id": "light.kitchen", "action": "set",
                                                  "brightness_pct": 150}, ctx).ok)
        self.assertEqual(self.calls, [("light.kitchen", "turn_on", {}),
                                      ("light.kitchen", "turn_on", {"brightness_pct": 100})])

    def test_locks_are_not_allowed_by_default(self):
        record = run_tool("home_control", {"entity_id": "lock.front_door", "action": "turn_off"},
                          context("unlock the front door", ha_ready=True))
        self.assertFalse(record.ok)
        self.assertIn("switched off", record.error)
        self.assertEqual(self.calls, [], "nothing was sent to the lock")

    def test_ambiguous_names_are_not_guessed(self):
        record = run_tool("home_control", {"entity_id": "door light", "action": "turn_on"},
                          context("turn on the door light", ha_ready=True))
        self.assertFalse(record.ok)
        self.assertIn("matches 0 devices", record.error)


class ParseTest(unittest.TestCase):
    def test_parse_qwen_tool_calls(self):
        text = ('<tool_call>\n{"name": "home_control", '
                '"arguments": {"entity_id": "light.a", "action": "turn_on"}}\n</tool_call>')
        self.assertEqual(parse_tool_calls(text), [{"name": "home_control",
                                                   "arguments": {"entity_id": "light.a", "action": "turn_on"}}])
        self.assertEqual(parse_tool_calls('<tool_call>{"name": "clock_now", "arguments": "{}"}'),
                         [{"name": "clock_now", "arguments": {}}], "unclosed tag, string arguments")
        self.assertEqual(parse_tool_calls("Paris is the capital."), [])
        self.assertEqual(parse_tool_calls("<tool_call>{broken</tool_call>"), [])

    def test_early_stop_rule(self):
        self.assertTrue(could_be_tool_call(""))
        self.assertTrue(could_be_tool_call("<tool"))
        self.assertTrue(could_be_tool_call(' <tool_call>{"name"'))
        self.assertFalse(could_be_tool_call("Paris"))

    def test_system_message_lists_devices_and_memories(self):
        from somni_studio.somni.runtime import ensure_sleepai

        from .helpers import SOMNI_REPO, require_somni
        require_somni(self)
        ensure_sleepai(SOMNI_REPO)                     # the memory preamble is Somni's own text

        class M:
            status, strength, key, summary = "active", "verified", "sister/name", "My sister is Ana."
        from somni_studio.engine.agent import context_message
        fixed = system_message(["Kitchen light (light.kitchen)"])["content"]
        now = context_message([M()], notes=["It is now Monday."])["content"]
        self.assertIn("Kitchen light (light.kitchen)", fixed)
        self.assertNotIn("Ana", fixed, "the fixed start holds nothing that changes per message (it is reused)")
        self.assertIn("sister/name: My sister is Ana.", now)
        self.assertIn("It is now Monday.", now)
        self.assertIsNone(context_message([]))


class ScriptedBackend:
    """Replays model turns."""

    def __init__(self, *steps):
        self.steps, self.seen = list(steps), []

    def step(self, messages, tools, first):
        self.seen.append(json.loads(json.dumps(messages)))
        return self.steps.pop(0)


class AgentTest(unittest.TestCase):
    def test_no_tool_hands_back_to_somni(self):
        agent = ToolAgent(ScriptedBackend(None), context(), lambda *a, **k: None)
        self.assertIsNone(agent.run("When was Tesla born?", [], available_tools(context())))

    def test_tool_round_trip(self):
        events = []
        backend = ScriptedBackend(Step(calls=[{"name": "clock_now", "arguments": {}}]), Step(text="It is noon."))
        agent = ToolAgent(backend, context(), lambda kind, **p: events.append((kind, p)))
        result = agent.run("What time is it?", [], available_tools(context()))
        self.assertEqual(result.text, "It is noon.")
        self.assertEqual([r.name for r in result.calls], ["clock_now"])
        self.assertEqual([k for k, _ in events], [EventType.TOOL_CALL, EventType.TOOL_RESULT])
        tool_message = backend.seen[1][-1]
        self.assertEqual(tool_message["role"], "tool")
        self.assertIn('"time"', tool_message["content"])

    def test_failed_tool_is_reported_to_the_model(self):
        backend = ScriptedBackend(Step(calls=[{"name": "memory_remember", "arguments": {"fact": "x"}}]),
                                  Step(text="Saved it."), Step(text="I couldn't save that."))
        ctx = context("write a poem", remember=lambda *a, **k: None)
        result = ToolAgent(backend, ctx, lambda *a, **k: None).run("write a poem", [], available_tools(ctx))
        self.assertFalse(result.calls[0].ok)
        self.assertIn("could not be saved", backend.seen[1][-1]["content"])
        self.assertEqual(result.text, "I couldn't save that.", "every action failed: said plainly")

    def test_a_reply_that_says_it_failed_stands(self):
        """Every action failed and the reply says so: no correction, no second ask (2026-11-29)."""
        from somni_studio.engine import agent as agent_mod

        class Checked(ScriptedBackend):
            def __init__(self, claims, *steps):
                super().__init__(*steps)
                self.claims = claims

            def complete(self, messages, max_new, should_stop=None):
                text = str(messages[0]["content"])
                if text.startswith(agent_mod.CLAIMS_PROMPT[:40]):
                    return self.claims if "Saved it" in text or "CHANGED: no" in self.claims else \
                        "CHANGED: no\nDID: none\nLOOKED: none\nCANNOT: none"
                return "NO" if text.startswith(agent_mod.STATE_PROMPT[:40]) else "DONE"
        save = Step(calls=[{"name": "memory_remember", "arguments": {"fact": "x"}}])
        ctx = context("remember x", remember=lambda *a, **k: None)
        honest = Checked("CHANGED: no\nDID: none\nLOOKED: none\nCANNOT: none", save,
                         Step(text="I couldn't save that, sir."))
        agent = ToolAgent(honest, ctx, lambda *a, **k: None)
        result = agent.run("remember x", [], available_tools(ctx))
        self.assertEqual(result.text, "I couldn't save that, sir.")
        self.assertEqual(len(honest.seen), 2, "not asked again")
        self.assertFalse(any("said it worked" in str(c) for c in agent.corrections))
        claimed = Checked("CHANGED: yes\nDID: saved x\nLOOKED: none\nCANNOT: none", save, Step(text="Saved it."),
                          Step(text="I couldn't save that."))
        result = ToolAgent(claimed, ctx, lambda *a, **k: None).run("remember x", [], available_tools(ctx))
        self.assertEqual(result.text, "I couldn't save that.", "a claim of success is still corrected")

    def test_round_limit(self):
        from somni_studio.engine import agent
        from somni_studio.engine.agent import GOAL_ROUNDS
        self.addCleanup(setattr, agent, "REPEAT_GUARD", agent.REPEAT_GUARD)
        agent.REPEAT_GUARD = False                       # the step limit itself, not the repeat guard (test_repeat_guard)
        loop = Step(calls=[{"name": "clock_now", "arguments": {}}])
        backend = ScriptedBackend(*[loop] * (GOAL_ROUNDS + 1))
        result = ToolAgent(backend, context(), lambda *a, **k: None, max_rounds=2).run("time?", [],
                                                                                      available_tools(context()))
        self.assertIn("too many steps", result.text)
        self.assertNotIn("done;", result.text, "not the tool log")
        self.assertEqual(len(result.calls), GOAL_ROUNDS)

    def test_out_of_steps_it_answers_in_its_own_words(self):
        from somni_studio.engine import agent
        from somni_studio.engine.agent import GOAL_ROUNDS
        self.addCleanup(setattr, agent, "REPEAT_GUARD", agent.REPEAT_GUARD)
        agent.REPEAT_GUARD = False                       # the step limit itself, not the repeat guard (test_repeat_guard)
        loop = Step(calls=[{"name": "clock_now", "arguments": {}}])
        backend = ScriptedBackend(*[loop] * GOAL_ROUNDS, loop, Step(text="It's just past noon, sir."))
        result = ToolAgent(backend, context(), lambda *a, **k: None, max_rounds=2).run("time?", [],
                                                                                      available_tools(context()))
        self.assertEqual(result.text, "It's just past noon, sir.")


if __name__ == "__main__":
    unittest.main()


class SummaryNeverFailsTest(unittest.TestCase):
    """2026-12-23: system_status's "devices" list has no "count"; the summary's KeyError replaced the whole reply."""

    def test_system_status_devices_without_count(self):
        from somni_studio.tools.catalog import CallRecord
        self.assertEqual(CallRecord("system_status", {}, True, {"model": "x", "devices": ["a", "b"]}).summary(),
                         "2 devices")

    def test_a_broken_summary_is_only_a_label(self):
        from somni_studio.tools.catalog import CallRecord
        r = CallRecord("odd", {}, True, {"headlines": ["a"]})      # no "topic": the label fails, not the answer
        self.assertEqual(r.summary(), "odd done")
