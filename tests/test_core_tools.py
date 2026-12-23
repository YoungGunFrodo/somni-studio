"""tools/workspace.py: Somni's core tools. Files only inside its workspace; code only when it reads as read-only; a tool
it writes is kept when its tests pass (live at once if it only reads)."""
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from somni_studio.tools import catalog
from somni_studio.tools.base import ToolContext

GOOD_TOOL = '''NAME = "days_between"
TITLE = "Days between two dates"
DESCRIPTION = "How many days lie between two dates (YYYY-MM-DD)."
PARAMETERS = {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}, "required": ["a", "b"]}
ACTS = False
TAGS = ("days", "dates")
TESTS = [{"args": {"a": "2026-12-01", "b": "2026-12-25"}, "expect": {"days": 24}},
         {"args": {"a": "2026-01-01", "b": "2026-01-01"}, "expect": {"days": 0}}]
import datetime


def run(args):
    a = datetime.date.fromisoformat(args["a"])
    b = datetime.date.fromisoformat(args["b"])
    return {"days": abs((b - a).days)}
'''


class CoreToolsTest(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp())
        self.ctx = ToolContext(integration_config=lambda _i: {}, integration_ready=lambda _i: False,
                               allowed_domains=frozenset(), workspace=self.home / "workspace",
                               tools_dir=self.home / "tools")

    def tearDown(self):
        catalog.BY_NAME.pop("days_between", None)
        catalog.TOOLS = tuple(t for t in catalog.TOOLS if t.name != "days_between")
        shutil.rmtree(self.home, ignore_errors=True)

    def call(self, name, **args):
        return catalog.run_tool(name, args, self.ctx)

    def test_files_live_in_the_workspace_only(self):
        wrote = self.call("file_write", path="notes/shopping.md", text="- milk\n")
        self.assertTrue(wrote.ok, wrote.error)
        self.assertTrue(self.call("file_write", path="notes/shopping.md", text="- eggs\n", append=True).ok)
        read = self.call("file_read", path="notes/shopping.md")
        self.assertEqual(read.result["text"], "- milk\n- eggs\n")
        self.assertEqual(self.call("file_list").result["items"][0]["path"], "notes")
        for outside in ("../secret.txt", "C:/Windows/win.ini", "notes/../../x.txt"):
            out = self.call("file_write", path=outside, text="x")
            self.assertFalse(out.ok, outside)
            self.assertIn("outside my workspace", out.error)
        self.assertFalse((self.home / "secret.txt").exists())

    def test_code_runs_only_when_it_only_computes(self):
        out = self.call("code_run", code="import math\nresult = round(math.pi * 2, 3)")
        self.assertTrue(out.ok, out.error)
        self.assertEqual(out.result["result"], 6.283)
        refused = self.call("code_run", code="import os\nresult = os.getcwd()")
        self.assertFalse(refused.ok)
        self.assertIn("only compute and read", refused.error)

    def test_a_tool_it_writes_is_kept_when_its_tests_pass(self):
        made = self.call("tool_make", code=GOOD_TOOL, need="count days between dates")
        self.assertTrue(made.ok, made.error)
        self.assertTrue(made.result["live"])
        self.assertIn("days_between", catalog.BY_NAME, "found by find_tools from now on")
        used = self.call("days_between", a="2026-12-03", b="2026-12-25")
        self.assertEqual(used.result, {"days": 22})
        broken = GOOD_TOOL.replace("days_between", "days_apart").replace('"expect": {"days": 24}', '"expect": {"days": 99}')
        self.assertFalse(self.call("tool_make", code=broken).ok, "a failing test: not kept")
        self.assertFalse((self.home / "tools" / "days_apart" / "manifest.json").exists())

    def test_a_form_style_file_is_told_the_python_shape(self):
        # 2026-12-23: Somni wrote "NAME: GameDevHelper" five times and never learned why it did not parse
        bad = "NAME: GameDevHelper\nTITLE: Game helper\ndef run(args):\n    return {}\n"
        got = self.call("tool_make", code=bad)
        self.assertFalse(got.ok)
        self.assertIn("Python assignments", got.error)
        self.assertIn('NAME = "word_count"', got.error)

    def test_the_teacher_is_sent_the_failed_attempts(self):
        self.ctx.question = "make me a game helper"
        self.call("tool_make", code="NAME: X\n")
        sent = {}
        self.ctx.teacher = lambda need, kind, context: sent.update(context=context) or {"asked": True}
        self.assertTrue(self.call("ask_teacher", need="help me make a tool", kind="help").ok)
        self.assertIn("The user said: make me a game helper", sent["context"])
        self.assertIn("Tried tool_make", sent["context"])
        self.assertIn("NAME is missing", sent["context"])

    def test_without_a_workspace_the_tools_are_not_offered(self):
        ctx = ToolContext(integration_config=lambda _i: {}, integration_ready=lambda _i: False,
                          allowed_domains=frozenset())
        names = {t.name for t in catalog.available_tools(ctx)}
        self.assertFalse(names & {"file_read", "file_write", "file_list", "code_run", "tool_make"})


class TeacherWorkTest(unittest.TestCase):
    def test_work_is_done_in_the_workspace_and_its_files_are_named(self):
        from somni_studio.teacher.workshop import Workshop
        home = Path(tempfile.mkdtemp())
        said, seen = [], {}

        def worker(prompt, folder):
            seen["folder"], seen["prompt"] = folder, prompt
            (folder / "budget").mkdir(parents=True, exist_ok=True)
            (folder / "budget" / "budget.py").write_text("print(1)", encoding="utf-8")
            return "I wrote budget/budget.py, a small budget calculator."
        w = Workshop(home, say=said.append, worker=worker)
        self.assertTrue(w.ask("write me a small budget calculator in python", kind="work")["asked"])
        req = w.work_once()
        self.assertEqual(req["status"], "done")
        self.assertEqual(seen["folder"], home / "workspace")
        self.assertEqual(req["files"], [str(Path("budget") / "budget.py")])
        self.assertIn("1 new files in my workspace", said[-1])
        shutil.rmtree(home, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
