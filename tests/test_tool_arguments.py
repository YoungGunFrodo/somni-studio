"""Tool arguments are checked against their JSON Schema all the way down, and code_run runs code as a script."""
import tempfile
import unittest
from pathlib import Path

from somni_studio.teacher import plugins
from somni_studio.tools.base import ToolFailed, check_value, validate
from somni_studio.tools.catalog import TOOLS


def tool(name):
    return next(t for t in TOOLS if t.name == name)


class NestedArgumentsTest(unittest.TestCase):
    def test_somnis_steps_go_through(self):          # 2026-12-23: every list was refused
        args = {"path": "g.html", "steps": [{"click": [100, 300]}, {"wait": 200}, {"look": True}]}
        self.assertEqual(validate(tool("play_my_page"), args)["steps"][0]["click"], [100, 300])

    def test_wrong_shape_says_where(self):
        with self.assertRaisesRegex(ToolFailed, r"steps\[0\]\.click must be a list"):
            validate(tool("play_my_page"), {"path": "g.html", "steps": [{"click": {"x": 1, "y": 2}}]})
        with self.assertRaisesRegex(ToolFailed, r"steps\[0\]\.click must have 2 items"):
            validate(tool("play_my_page"), {"path": "g.html", "steps": [{"click": [1]}]})

    def test_old_rules_hold(self):
        spec = {"type": "object", "properties": {"n": {"type": "integer"}, "on": {"type": "boolean"}},
                "required": ["n"]}
        self.assertEqual(check_value({"n": 2.0}, spec, "x"), {"n": 2})
        with self.assertRaises(ToolFailed):
            check_value({"n": True}, spec, "x")          # true is not a number
        with self.assertRaises(ToolFailed):
            check_value({"on": True}, spec, "x")         # n is required

    def test_every_tool_schema_is_checkable(self):
        for t in TOOLS:                                 # an empty call fails only for a missing argument
            try:
                validate(t, {})
            except ToolFailed as exc:
                self.assertIn("missing", str(exc), t.name)


class ScriptCodeTest(unittest.TestCase):
    def test_global_works_like_a_script(self):         # 2026-12-23: NameError from a hidden function
        code = ("score = 0\ndef click():\n    global score\n    score += 10\n"
                "for _ in range(3):\n    click()\nprint(score)\nresult = score")
        out = plugins.run_snippet(code, Path(tempfile.mkdtemp()))
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["result"]["result"], 30)
        self.assertEqual(out["result"]["printed"], "30\n")

    def test_top_level_return_still_works(self):
        out = plugins.run_snippet("x = 2\nreturn {'v': x * 3}", Path(tempfile.mkdtemp()))
        self.assertEqual(out["result"], {"v": 6})

    def test_still_read_only(self):
        out = plugins.run_snippet("import os\nos.system('echo hi')", Path(tempfile.mkdtemp()))
        self.assertFalse(out["ok"])


if __name__ == "__main__":
    unittest.main()
