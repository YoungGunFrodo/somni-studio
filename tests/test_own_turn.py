"""The mind's own time as one agent turn with native tool calls (mind/own_turn.py)."""
import dataclasses
import unittest

from somni_studio.engine.agent import Step
from somni_studio.mind.journal import Event

from .test_mind_full import Case, done


class OwnTurnTest(Case):
    def setUp(self):
        super().setUp()
        self.settings = dataclasses.replace(self.settings, own_turns=True)
        self.steps, self.seen = [], []

        def step(messages, tools, max_new, stop):
            self.seen.append(([m.copy() for m in messages], [t["function"]["name"] for t in tools]))
            return done(self.steps.pop(0) if self.steps else Step(text=""))
        self.mind.env.step = step

    def call(self, name, **args):
        return Step(calls=[{"name": name, "arguments": args}])

    def test_a_goal_turn_uses_a_tool_then_tells_the_user_with_the_result_in_between(self):
        e = self.journal.add_event(Event("request", "", "make me a game in your free time", "user", attention=0.9))
        g = self.mind.goals.create("Make a small game for the user", "care", [f"E{e.id}"], ["user"], 0.5)
        self.tool_result = (True, "Python games: pygame is a common library ...")
        self.steps = [self.call("web_search", query="how to make a small game in python"),
                      self.call("tell_user", text="I've started reading up on how to make a small game for you."),
                      Step(text="I know where to start.")]
        t = self.mind._one("work", {"goal": self.mind.goals.get(g.id)})
        self.assertEqual(self.tools, [("web_search", {"query": "how to make a small game in python"})])
        second_step_messages = self.seen[1][0]
        self.assertIn("pygame is a common library", second_step_messages[-1]["content"])  # the full result came back
        self.assertEqual((t.status, t.intent), ("kept", "tell"), t.reason)
        self.assertEqual([q.text for q in self.mind.queue.all()],
                         ["I've started reading up on how to make a small game for you."])
        self.assertIn("web_search", self.seen[0][1])
        self.assertIn("tell_user", self.seen[0][1])

    def test_a_refused_decision_comes_back_as_the_tools_error_and_it_can_go_on(self):
        e = self.journal.add_event(Event("request", "", "turn the office lights on at five", "user", attention=0.9))
        g = self.mind.goals.create("Turn the office lights on at five", "care", [f"E{e.id}"], ["user"], 0.5)
        self.steps = [self.call("change_home", text="lights"),                 # no request: refused
                      self.call("change_home", request="turn on the office lights", text="lights on")]
        self.mind._one("work", {"goal": self.mind.goals.get(g.id)})
        told = self.seen[1][0][-1]["content"]
        self.assertIn("not done: no request to run", told)
        self.assertEqual(len(self.seen), 3)

    def test_it_cannot_use_a_tool_that_changes_things_outside_its_own(self):
        e = self.journal.add_event(Event("tool-failed", "camera_look", "the camera gave no picture", "tool",
                                         failure=True, attention=0.9))
        self.mind._one("consider", {"events": [e]})
        offered = set(self.seen[0][1])
        self.assertNotIn("home_control", offered)
        self.assertNotIn("fix_part", offered)

    def test_off_it_is_the_json_mind(self):
        self.settings = dataclasses.replace(self.settings, own_turns=False)
        e = self.journal.add_event(Event("sense", "pc.camera.cam", "the user sat down", "tool", attention=0.9))
        self.reply(do="note", text="The user sat down at the PC.", cites=[f"E{e.id}"])
        t = self.mind._one("consider", {"events": [e]})
        self.assertEqual(self.seen, [])
        self.assertEqual(t.intent, "note")


class TakeOnTest(OwnTurnTest):
    def test_chat_can_take_something_on_for_its_own_time(self):
        from somni_studio.tools.base import ToolContext
        from somni_studio.tools.catalog import run_tool
        made = []
        ctx = ToolContext(integration_config=lambda _i: {}, integration_ready=lambda _i: False,
                          allowed_domains=frozenset(), take_on=lambda what, why: made.append((what, why)) or "g1")
        record = run_tool("take_on", {"what": "make a small game", "why": "the user asked"}, ctx)
        self.assertTrue(record.ok, record.error)
        self.assertEqual(made, [("make a small game", "the user asked")])
        self.assertFalse(run_tool("take_on", {"what": "x"}, ctx).ok)


class RunCheckTest(unittest.TestCase):
    """run_check: read-only commands only, on the real PC or a made-up one."""

    def ctx(self, faults=None):
        from somni_studio.tools.base import ToolContext
        from somni_studio.tools.diagnose import SimMachine
        return ToolContext(integration_config=lambda i: {}, integration_ready=lambda i: False, allowed_domains=(),
                           machine=SimMachine(faults or {}))

    def test_looking_runs_and_changing_does_not(self):
        from somni_studio.tools.base import ToolFailed
        from somni_studio.tools.checks import _run_check, check
        out = _run_check({"command": "ping -n 2 192.168.1.27"}, self.ctx({"network": "switched"}))["output"]
        self.assertIn("100% loss", out)
        self.assertIn("Neighbour-Guest", _run_check({"command": "netsh wlan show interfaces"},
                                                    self.ctx({"network": "switched"}))["output"])
        for bad in ("ipconfig /release", "Stop-Process -Name x", "Get-Process | % { $_.Kill() }",
                    "Get-Content C:/x.txt", "netsh wlan show profile name=x key=clear", "ping -t 1.1.1.1",
                    "VBoxManage controlvm x poweroff", "Get-Service | Out-File x", "del x"):
            with self.assertRaises(ToolFailed, msg=bad):
                check(bad)
        for good in ("ipconfig /all", "arp -a", "Get-NetIPAddress -AddressFamily IPv4 | Select-Object IPAddress",
                     "Test-Connection 192.168.1.1 -Count 1", 'VBoxManage showvminfo "Home Assistant"'):
            check(good)


class ProblemLoopTest(Case):
    """Stuck: it logs the problem, works on it in free time, the teacher is asked when that stalls, and its goal is
    worked on again with the teacher's reasoning (the user, 2026-12-06)."""

    def test_logged_stalled_asked_answered(self):
        from somni_studio.mind import books
        asked = []
        self.mind.env = dataclasses.replace(self.mind.env, ask_teacher=lambda need, kind, ctx: asked.append(
            (need, kind, ctx)) or {"id": "r1"})
        said = self.mind.log_problem("why the office lights are unavailable", "home_states: both unavailable")
        self.assertIn("goal", said)
        problem = self.mind.problems.open()[0]
        goal = self.mind.goals.get(problem.goal_id)
        self.assertEqual(goal.status, "active")
        self.assertIn("already logged", self.mind.log_problem("Why the office lights are unavailable"))
        for i in range(books.STALL_ATTEMPTS):
            self.mind.goals.step(goal.id, f"checked something {i}", progressed=False)
        self.mind._stuck(goal.id)
        self.assertEqual(asked[0][:2], ("why the office lights are unavailable", "problem"))
        self.assertIn("home_states: both unavailable", asked[0][2])
        self.assertEqual(self.mind.problems.get(problem.id).status, "asked")
        self.mind.problem_answered({"id": "r1", "answer": "Ping the bulbs first; then ipconfig."})
        self.assertEqual(self.mind.problems.get(problem.id).status, "answered")
        self.assertEqual(self.mind.goals.get(goal.id).status, "active")
        prompt, _ = self.mind._workspace("work", {"goal": self.mind.goals.get(goal.id), "events": []})
        self.assertIn("Ping the bulbs first", prompt)

    def test_the_teacher_keeps_its_reasoning_as_a_lesson(self):
        import json
        import tempfile
        from pathlib import Path

        from somni_studio.teacher.workshop import Workshop
        home = Path(tempfile.mkdtemp())
        said, told = [], []
        shop = Workshop(home, say=said.append, teacher=lambda prompt: "Ping them; if no answer, run ipconfig.")
        shop.on_problem = told.append
        req = shop.ask("why the office lights are unavailable", "problem", "home_states: unavailable")
        self.assertTrue(req["asked"])
        shop.work_once()
        self.assertEqual(told[0]["answer"], "Ping them; if no answer, run ipconfig.")
        lesson = json.loads((home / "teacher" / "problems" / f"{req['id']}.json").read_text(encoding="utf-8"))
        self.assertEqual(lesson["somni_tried"], "home_states: unavailable")
        self.assertIn("work out", said[-1])


class ThoughtKeptTest(unittest.TestCase):
    def test_a_step_keeps_its_thinking_with_its_calls(self):
        from somni_studio.engine.agent import with_thought
        msg = {"role": "assistant", "content": "", "tool_calls": []}
        self.assertEqual(with_thought(msg, Step(calls=[], thought="the bulbs may be off the network"))
                         ["reasoning_content"], "the bulbs may be off the network")
        self.assertNotIn("reasoning_content", with_thought(msg, Step(calls=[])))


class CodeInDecisionTest(unittest.TestCase):
    """2026-12-06: a webpage in a decision was cut at a CSS brace and refused as "'' is not something it can do"."""

    def test_whole_json_with_code_braces(self):
        import json
        from somni_studio.mind.loop import _json_object
        html = "<style>body { margin: 0 } .a{color:red}</style><script>let o = {a: 1}; if (x) { y(); }</script>"
        intent = {"do": "make", "tool": "file_write", "args": {"path": "a.html", "text": html}}
        self.assertEqual(_json_object(json.dumps(intent)), intent)

    def test_unbalanced_brace_in_string(self):
        import json
        from somni_studio.mind.loop import _json_object
        intent = {"do": "note", "text": "a lone { brace"}
        self.assertEqual(_json_object(json.dumps(intent)), intent)


class ShowAndLookTest(unittest.TestCase):
    """2026-12-06, the user: "let it open the file itself so it can show me, or what if it wants to open something it
    makes to see how it looks"."""

    def setUp(self):
        import tempfile
        from pathlib import Path
        from somni_studio.tools.base import ToolContext
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self.tmp.name) / "workspace"
        self.ws.mkdir()
        (self.ws / "page.html").write_text("<h1>hi</h1>", encoding="utf-8")
        (self.ws / "run.py").write_text("print(1)", encoding="utf-8")
        self.shown, self.asked = [], []
        self.ctx = ToolContext(integration_config=lambda _i: {}, integration_ready=lambda _i: False,
                               integration_details=lambda _i: {}, allowed_domains=frozenset(), workspace=self.ws,
                               show=self.shown.append,
                               view_picture=lambda png, q: self.asked.append((png, q)) or "a heading that says hi")

    def tearDown(self):
        self.tmp.cleanup()

    def test_show_opens_its_own_page(self):
        from somni_studio.tools.workspace import _show_user
        self.assertEqual(_show_user({"path": "page.html"}, self.ctx)["opened"], "page.html")
        self.assertEqual(self.shown, [self.ws / "page.html"])

    def test_show_refuses_programs_and_outside(self):
        from somni_studio.tools.base import ToolFailed
        from somni_studio.tools.workspace import _show_user
        for path in ("run.py", "../outside.html", "missing.html"):
            with self.assertRaises(ToolFailed):
                _show_user({"path": path}, self.ctx)
        self.assertEqual(self.shown, [])

    def test_look_draws_and_describes(self):
        from unittest import mock
        from somni_studio.tools import workspace
        with mock.patch.object(workspace, "render_page", return_value=b"PNG") as draw:
            out = workspace._look_at_my_page({"path": "page.html"}, self.ctx)
        draw.assert_called_once()
        self.assertEqual(out["what_it_looks_like"], "a heading that says hi")
        self.assertEqual(self.asked[0][0], b"PNG")

    def test_tools_only_where_wired(self):
        from somni_studio.tools.catalog import BY_NAME
        self.assertTrue(BY_NAME["show_user"].available(self.ctx))
        self.ctx.show = None
        self.assertFalse(BY_NAME["show_user"].available(self.ctx))
        from somni_studio.mind.rules import MAKE_TOOLS, READ_ONLY_TOOLS
        self.assertIn("look_at_my_page", READ_ONLY_TOOLS)
        self.assertNotIn("show_user", READ_ONLY_TOOLS | MAKE_TOOLS)    # no window pops up in its free time
