"""Keep going until the goal is done (or say plainly what cannot be), and know-how recalled when relevant."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from somni_studio.engine import agent as agent_module
from somni_studio.engine.agent import Step, ToolAgent, conversation_lines, parse_verdict
from somni_studio.tools.catalog import BY_NAME, CallRecord, ToolContext

ASK = "add the new bulb, call it office light 3 and put it in the office"


def context(question):
    ctx = ToolContext(integration_config=lambda _id: {}, integration_ready=lambda i: i == "home_assistant",
                      allowed_domains=frozenset({"light"}), question=question)
    ctx.device_names = lambda: []
    ctx.mentioned_devices = lambda _q: []
    return ctx


def ok(name, args, _ctx):
    return CallRecord(name, args, True, {"organized": args.get("device", "x"), "name": args.get("name", ""),
                                         "room": args.get("room", "")})


class Scripted:
    """A model that says what the script says; `checks` are its answers to 'is everything done?'."""

    def __init__(self, steps, checks=()):
        self.steps, self.checks = list(steps), list(checks)
        self.prompts = []

    def step(self, messages, tools, first):
        self.prompts.append(messages[-1]["content"])
        self.offered = getattr(self, "offered", []) + [[t["function"]["name"] for t in tools]]
        return self.steps.pop(0)

    def complete(self, messages, max_new):
        if messages[0]["content"].startswith("You are checking an action"):
            return "YES"                                  # the request asks for it (agent._asked)
        if "Does the user ask for something to happen later" in messages[0]["content"]:
            return "YES" if hasattr(self, "plan") else "NO"   # agent.LATER_PROMPT
        if messages[0]["content"].startswith("A user said this to their home assistant"):
            return getattr(self, "plan", "now: it")       # agent._make_plan
        if messages[0]["content"].startswith("A home assistant wrote this reply"):
            return self.states.pop(0) if getattr(self, "states", None) else "NO"     # agent.STATE_PROMPT
        if messages[0]["content"].startswith("Read a home assistant's draft reply"):
            return self.claims.pop(0) if getattr(self, "claims", None) else "DID: none\nCANNOT: none"
        return self.checks.pop(0) if self.checks else "DONE"


def run(question, backend, run_tool=ok, lookup=False):
    names = ("devices_find", "home_organize", "home_states") + (("find_tools",) if lookup else ())
    tools = [BY_NAME[n] for n in names]
    with mock.patch.object(agent_module, "run_tool", side_effect=run_tool):
        return ToolAgent(backend, context(question), mock.Mock(), max_rounds=3).run(question, [], tools)


class GoalTest(unittest.TestCase):
    def test_the_verdict(self):
        self.assertEqual(parse_verdict("NEXT: put it in the Office"), ("next", "put it in the Office"))
        self.assertEqual(parse_verdict("UNTRUE: says the lights are off"), ("untrue", "says the lights are off"))
        self.assertEqual(parse_verdict("**STUCK:** no such room"), ("stuck", "no such room"))
        self.assertEqual(parse_verdict("Everything looks good"), ("done", ""), "unclear never loops")
        self.assertEqual(parse_verdict("UNANSWERED: whether it can dim lights"),
                         ("unanswered", "whether it can dim lights"))

    def test_a_reply_that_answers_nothing_is_sent_back_to_answer(self):
        # 2026-12-01 capabilities exam: "are you able to dim lights?" -> "Very good, sir.", passed as done.
        q = "are you able to sort out my devices?"
        backend = Scripted([
            Step(text="Very good, sir."),
            Step(text="Yes, sir: I can find new devices, name them and put them in rooms.")],
            checks=["UNANSWERED: whether it can sort out devices", "DONE"])
        result = run(q, backend)
        self.assertEqual(result.calls, [], "an answer, not an action")
        self.assertEqual(result.text, "Yes, sir: I can find new devices, name them and put them in rooms.")
        self.assertIn("does not answer the user: whether it can sort out devices", backend.prompts[1])
        self.assertTrue(any(c["kind"] == "did not answer what was asked" for c in result.corrections))

    def test_it_carries_on_when_it_stopped_short(self):
        backend = Scripted([
            Step(calls=[{"name": "devices_find", "arguments": {}}]),
            Step(calls=[{"name": "home_organize", "arguments": {"device": "the new bulb", "name": "Office light 3"}}]),
            Step(text="Named it Office light 3, sir."),                                      # forgot the room
            Step(calls=[{"name": "home_organize", "arguments": {"device": "Office light 3", "room": "Office"}}]),
            Step(text="Office light 3 is named and in the Office, sir.")],
            checks=["NEXT: put Office light 3 in the Office room", "DONE"])
        result = run(ASK, backend)
        self.assertEqual([r.name for r in result.calls], ["devices_find", "home_organize", "home_organize"])
        self.assertEqual(result.text, "Office light 3 is named and in the Office, sir.")
        self.assertIn("put Office light 3 in the Office", backend.prompts[3])
        self.assertTrue(any(c["kind"] == "stopped before the goal was reached" for c in result.corrections))

    def test_it_says_plainly_what_cannot_be_done(self):
        backend = Scripted([
            Step(calls=[{"name": "devices_find", "arguments": {}}]),
            Step(text="All done, sir."),                       # only looked
            Step(text="I looked, sir, but there is no new bulb on the network, so nothing was named.")],
            checks=["STUCK: no new bulb was found on the network"])
        result = run(ASK, backend)
        self.assertIn("no new bulb", result.text)

    def test_more_steps_for_a_goal_and_no_repeating_a_failure(self):
        fail = Step(calls=[{"name": "home_organize", "arguments": {"device": "the new bulb", "room": "Office"}}])
        backend = Scripted([fail, fail, Step(text="Done, sir."),
                            Step(text="I couldn't add the bulb, sir: Home Assistant refused it.")],
                           checks=["STUCK: Home Assistant refused it"])

        def refuse(name, args, _ctx):
            return CallRecord(name, args, False, error="Home Assistant refused it")
        result = run(ASK, backend, refuse)
        self.assertIn("failed the same way twice", backend.prompts[2])
        self.assertIn("couldn't", result.text)

    def test_the_same_look_with_the_same_answer_is_pointed_out_once(self):
        from somni_studio.engine import agent
        self.addCleanup(setattr, agent, "REPEAT_NUDGE", agent.REPEAT_NUDGE)
        self.addCleanup(setattr, agent, "REPEAT_GUARD", agent.REPEAT_GUARD)
        agent.REPEAT_NUDGE, agent.REPEAT_GUARD = True, False   # the nudge on its own (the guard: test_repeat_guard)
        look = Step(calls=[{"name": "home_states", "arguments": {}}])
        backend = Scripted([look, look, look, Step(text="The stairwell light is off, sir.")], checks=["DONE"])

        def same(name, args, _ctx):
            return CallRecord(name, args, True, result={"count": 1, "devices": [{"name": "Stairwell", "state": "off"}]})
        result = run("why is the stairwell still dark?", backend, same)
        nudges = [p for p in backend.prompts if "gave exactly the same as before" in p]
        self.assertTrue(nudges, "pointed out after the second identical answer")
        self.assertNotIn("gave exactly the same as before", backend.prompts[1], "not after the first")
        self.assertEqual(max(p.count("gave exactly the same as before") for p in backend.prompts), 1, "said once")
        self.assertEqual(result.text, "The stairwell light is off, sir.")

    def test_a_finished_turn_is_checked_once_and_kept(self):
        backend = Scripted([Step(calls=[{"name": "home_states", "arguments": {}}]), Step(text="Both are on, sir.")],
                           checks=["DONE"])
        result = run("are the office lights on?", backend)
        self.assertEqual(result.text, "Both are on, sir.")
        self.assertEqual(result.corrections, [])

    def test_a_claim_no_tool_shows_is_done_or_taken_back(self):
        """Every reply is checked, with no word list deciding which (2026-11-25: "I've canceled the schedule"
        with no tool, then "did you actually?" -> "Yes")."""
        backend = Scripted([Step(text="Yes, I canceled it."),
                            Step(calls=[{"name": "home_states", "arguments": {}}]),
                            Step(text="No, sir: I had not. I've checked now and nothing was changed.")],
                           checks=["UNTRUE: says the schedule was canceled", "DONE"])
        history = [{"role": "user", "content": "stop the 1pm schedule"},
                   {"role": "assistant", "content": "I've canceled it."}]
        tools = [BY_NAME[n] for n in ("home_states",)]
        with mock.patch.object(agent_module, "run_tool", side_effect=ok):
            result = ToolAgent(backend, context("did you actually?"), mock.Mock()).run("did you actually?", [],
                                                                                      tools, history)
        self.assertIn("had not", result.text)
        self.assertIn("no tool result shows it", backend.prompts[1])
        self.assertIn("Assistant (used no tool): I've canceled it.", conversation_lines(history))


class PlanTest(unittest.TestCase):
    """What was asked, split into now and later by the model before it acts (agent._make_plan)."""

    def test_a_plan_with_a_later_step_is_shown_and_checked_but_not_learned(self):
        backend = Scripted([Step(text="Done, sir.")])
        backend.plan = "now: turn the office lights off\nin 30 minutes: turn the office lights on"
        prompts = []
        complete = backend.complete
        backend.complete = lambda messages, n: prompts.append(messages[0]["content"]) or complete(messages, n)
        result = run("turn the office lights off, then back on in half an hour", backend)
        self.assertTrue(any("in 30 minutes: turn the office lights on" in p and "step by step" in p for p in prompts),
                        "the check sees the plan")
        self.assertFalse(any("step by step" in str(m.get("content")) for m in result.messages),
                         "the plan is a note, not part of the lesson")

    def test_no_later_step_no_plan(self):
        for plan in ("now: I cannot see camera feeds", "answer: it is 9pm", ""):
            backend = Scripted([Step(text="Done, sir.")])
            backend.plan = plan
            agent = ToolAgent(backend, context("x"), mock.Mock(), max_rounds=3)
            with mock.patch.object(agent_module, "run_tool", side_effect=ok):
                agent.run("x", [], [BY_NAME["home_states"]])
            self.assertEqual(agent._plan, "", plan)


class ClaimsTest(unittest.TestCase):
    """The model says what the draft claims; the tool results say whether it is so (agent._claims_check)."""

    def test_reading_the_claims(self):
        self.assertEqual(agent_module.parse_claims("CHANGED: yes\nDID: stopped the daily 1pm schedule\nCANNOT: none"),
                         ("stopped the daily 1pm schedule", ""))
        self.assertEqual(agent_module.parse_claims("DID: nothing.\nCANNOT: see the camera"), ("", "see the camera"))
        self.assertEqual(agent_module.parse_claims("I am not sure"), ("", ""), "unclear claims nothing")
        self.assertEqual(agent_module.parse_claims("CHANGED: no\nDID: stated the current model\nCANNOT: none"),
                         ("", ""), "an answer is not a change")

    def test_a_claim_of_doing_with_nothing_done_is_sent_back(self):
        backend = Scripted([
            Step(text="I have stopped the daily schedule, sir."),
            Step(calls=[{"name": "home_organize", "arguments": {"device": "x", "room": "Office"}}]),
            Step(text="Done: it is in the Office, sir.")])
        backend.claims = ["CHANGED: yes\nDID: stopped the daily schedule\nCANNOT: none",
                          "CHANGED: yes\nDID: put it in the Office\nCANNOT: none"]
        result = run(ASK, backend, lookup=True)
        self.assertEqual([r.name for r in result.calls], ["find_tools", "home_organize"],
                         "its tools were looked up with the claim's words, then it did it")
        self.assertTrue(any(c["kind"] == "said what no tool result shows" for c in result.corrections))
        self.assertEqual(result.text, "Done: it is in the Office, sir.")

    def test_i_cannot_without_looking_is_sent_back_to_look(self):
        backend = Scripted([Step(text="I don't have camera access, sir."), Step(text="I looked: no camera, sir.")])
        backend.claims = ["DID: none\nCANNOT: camera access", "DID: none\nCANNOT: camera access"]
        result = run(ASK, backend, lookup=True)
        self.assertEqual(result.calls[0].name, "find_tools")
        self.assertEqual(result.text, "I looked: no camera, sir.", "after a lookup, the full check decides")

    def test_how_the_home_is_said_without_looking_is_sent_back(self):
        backend = Scripted([Step(text="The living room is 22°C, sir."),
                            Step(calls=[{"name": "home_states", "arguments": {}}]),
                            Step(text="The living room is 68°F, sir.")])
        backend.states = ["YES"]
        result = run("what's the temperature in the living room?", backend, lookup=True)
        self.assertIn("home_states", [r.name for r in result.calls])
        self.assertEqual(result.text, "The living room is 68°F, sir.", "after a look, it is not asked again")

    def test_what_was_done_earlier_is_not_a_false_claim(self):
        history = [{"role": "user", "content": "turn the office light off"},
                   {"role": "assistant", "content": "", "tool_calls": [
                       {"id": "c", "type": "function", "function": {"name": "home_control", "arguments": {}}}]},
                   {"role": "tool", "tool_call_id": "c", "name": "home_control", "content": "{}"},
                   {"role": "assistant", "content": "It is off."}]
        self.assertTrue(agent_module.acted_before(history))
        self.assertFalse(agent_module.acted_before(history[:1] + history[-1:]))


class OfferedToolsTest(unittest.TestCase):
    """After a lookup the model has its first tools, the ones it used, and the ones just found; tools found
    earlier and never used are dropped, so long turns stay short enough to learn from."""

    def names(self, schemas):
        return [s["function"]["name"] for s in schemas]

    def test_unused_finds_are_dropped_used_ones_kept(self):
        schemas = [BY_NAME[n].schema() for n in ("find_tools", "home_states", "news", "home_control")]
        got = agent_module.offered_after_lookup(schemas, [{"name": "reminder"}, {"name": "home_control"}],
                                                {"find_tools", "home_control"})
        self.assertEqual(self.names(got), ["find_tools", "home_control", "reminder"])

    def test_a_tool_that_cannot_be_used_is_not_offered(self):
        got = agent_module.offered_after_lookup([BY_NAME["find_tools"].schema()],
                                                [{"name": "news"}, {"name": "no_such_tool"}], {"find_tools"},
                                                usable=lambda tool: False)
        self.assertEqual(self.names(got), ["find_tools"])

    def test_the_lookup_names_its_tools_once(self):
        ctx = ToolContext(integration_config=lambda _id: {}, integration_ready=lambda _i: False,
                          allowed_domains=frozenset())
        row = agent_module.run_tool("find_tools", {"need": "what time is it"}, ctx).result
        self.assertTrue(row["tools"])
        self.assertTrue(all(set(t) == {"name"} for t in row["tools"]), "descriptions come with the tools")


class LookupAfterTheCheckTest(unittest.TestCase):
    """2026-11-26 replay: the check said "NEXT: set a reminder" three times, the model had only find_tools and never
    used it, and "I cannot set reminders" went out."""

    def test_the_check_s_next_step_brings_its_tools(self):
        backend = Scripted([Step(text="I cannot set reminders."),
                            Step(calls=[{"name": "reminder", "arguments": {"what": "check the oven",
                                                                           "when": "in 20 minutes"}}]),
                            Step(text="I'll remind you in 20 minutes, sir.")],
                           checks=["NEXT: set a reminder in 20 minutes to check the oven", "DONE"])
        ctx = context("remind me in 20 minutes to check the oven")
        ctx.jobs = object()

        def tools_run(name, args, _ctx):
            if name == "find_tools":
                return CallRecord(name, args, True, {"tools": [{"name": "reminder"}]})
            return CallRecord(name, args, True, {"scheduled": "remind: check the oven", "first": "x"})
        with mock.patch.object(agent_module, "run_tool", side_effect=tools_run), \
                mock.patch("somni_studio.jobs.running_job", return_value=None):
            result = ToolAgent(backend, ctx, mock.Mock()).run(ctx.question, [], [BY_NAME["find_tools"]])
        self.assertEqual([r.name for r in result.calls], ["find_tools", "reminder"])
        self.assertEqual(result.calls[0].arguments, {"need": "set a reminder in 20 minutes to check the oven"})
        self.assertIn("reminder", backend.offered[1], "the model had the tool when it was sent back")
        self.assertIn("find_tools", [c["function"]["name"] for m in result.messages for c in m.get("tool_calls") or []],
                      "the lesson keeps the lookup")

    def test_still_wrong_when_the_checks_run_out_is_said_plainly(self):
        backend = Scripted([Step(text="I cancelled it."), Step(text="I cancelled it, sir."),
                            Step(text="It is cancelled."), Step(text="Cancelled."),
                            Step(text="I could not cancel anything: I did not use a tool.")],
                           checks=["UNTRUE: says it was cancelled"] * 3)
        result = run("cancel the 1pm schedule", backend)
        self.assertEqual(result.text, "I could not cancel anything: I did not use a tool.")
        self.assertIn("there is no more time", backend.prompts[-1])
        self.assertTrue(any(c["kind"] == "still not done when the checks ran out" for c in result.corrections))

    def test_a_last_reply_claiming_what_failed_gives_way_to_the_failure(self):
        backend = Scripted([Step(calls=[{"name": "home_organize", "arguments": {"device": "x", "room": "Office"}}]),
                            Step(text="Done."), Step(text="Done, sir."), Step(text="It is done."),
                            Step(text="It is in the Office."), Step(text="I moved it to the Office.")],
                           checks=["UNTRUE: says it was moved"] * 3)
        backend.claims = ["DID: none\nCANNOT: none"] * 3 + ["CHANGED: yes\nDID: moved it\nCANNOT: none"]

        def fails(name, args, _ctx):
            return CallRecord(name, args, False, error="no device called x")
        result = run("put x in the office", backend, run_tool=fails)
        self.assertEqual(result.text, "I couldn't do that: no device called x.")
        self.assertTrue(any("home_organize failed: no device called x" in p for p in backend.prompts),
                        "the failure is repeated where it is read last")

    def test_the_check_sees_whether_it_looked(self):
        from somni_studio.engine.agent import CHECK_PROMPT, _done_lines
        self.assertIn("Looked up which tools it has (find_tools): NO, it never looked", _done_lines([]))
        self.assertIn("cannot be done", CHECK_PROMPT)


class HowToTest(unittest.TestCase):
    def setUp(self):
        from .helpers import _ensure_path, require_somni
        require_somni(self)
        _ensure_path()
        from sleepai.memory.store import MemoryStore
        self.dir = tempfile.TemporaryDirectory()
        self.paths = mock.Mock(memory_db=Path(self.dir.name) / "memory.db")
        MemoryStore(self.paths.memory_db).db.close()

    def tearDown(self):
        self.dir.cleanup()

    def test_recalled_for_its_job_only(self):
        from sleepai.memory.store import MemoryStore

        from somni_studio.engine.recall import recording_orchestrator
        from somni_studio.somni.howto import ensure_howto
        self.assertEqual(ensure_howto(self.paths), 7)
        self.assertEqual(ensure_howto(self.paths), 0, "added once")
        store = MemoryStore(self.paths.memory_db)
        try:
            recall = recording_orchestrator(store, mock.Mock(), use_tags=False, on_recall=lambda _i: None).recall
            keys = [m.key for m in recall("I've got a new smart bulb, add it and put it in the office")]
            self.assertIn("somni/how-to/new-device", keys)
            self.assertFalse(any("how-to" in m.key for m in recall("what's the capital of France?")))
        finally:
            store.db.close()


if __name__ == "__main__":
    unittest.main()
