"""scripts/skills_night.py gate 4 and the sleep's hook for it (no GPU)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "framework"), str(ROOT)]

import skills_night  # noqa: E402
from somni_studio.somni import practice_night  # noqa: E402


class GateFourTest(unittest.TestCase):
    OLD = {"tool": [28, 55], "cannot": [17, 20], "plain": [25, 25], "all": [70, 100]}

    def test_better_is_adopted(self):
        new = {"tool": [35, 55], "cannot": [17, 20], "plain": [25, 25], "all": [77, 100]}
        self.assertTrue(skills_night.better_or_equal(new, self.OLD)[0])

    def test_worse_overall_is_refused(self):
        new = {"tool": [27, 55], "cannot": [17, 20], "plain": [25, 25], "all": [69, 100]}
        self.assertFalse(skills_night.better_or_equal(new, self.OLD)[0])

    def test_blind_lookups_are_refused(self):
        # more tool wins but it stopped just answering: learned to look things up blindly
        new = {"tool": [40, 55], "cannot": [17, 20], "plain": [21, 25], "all": [78, 100]}
        ok, why = skills_night.better_or_equal(new, self.OLD)
        self.assertFalse(ok)
        self.assertIn("plain", why)

    def test_table_kinds(self):
        t = skills_night.table([{"id": "tf-plain-1", "passed": True}, {"id": "tf-no-2", "passed": False},
                                {"id": "tf-file-3", "passed": True}])
        self.assertEqual(t["plain"], [1, 1])
        self.assertEqual(t["cannot"], [0, 1])
        self.assertEqual(t["tool"], [1, 1])
        self.assertEqual(t["all"], [2, 3])


class HookTest(unittest.TestCase):
    def test_failure_never_raises(self):
        def boom(*a, **k):
            raise RuntimeError("no card")
        self.assertFalse(practice_night.skills_after_sleep("x", run=boom))

    def test_runs_skills_night(self):
        seen = {}

        class Done:
            returncode, stdout, stderr = 0, "[skills] adopted", ""

        def fake(cmd, **k):
            seen["cmd"] = cmd
            return Done()
        self.assertTrue(practice_night.skills_after_sleep("home", run=fake))
        self.assertTrue(seen["cmd"][2].endswith("skills_night.py"))


if __name__ == "__main__":
    unittest.main()


class MainStartsTest(unittest.TestCase):
    """main() itself runs (2026-12-22: a stray local `import os` made it crash on its first line, so no skills night
    ran after sleep 15 and nothing said why)."""

    def test_home_with_nothing_to_learn(self):
        import io
        import json
        import os
        import tempfile
        from contextlib import redirect_stdout
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "config.json").write_text(json.dumps({}), encoding="utf-8")
            old = os.environ.get("SOMNI_HOME")
            out = io.StringIO()
            try:
                with redirect_stdout(out):
                    self.assertEqual(skills_night.main(["--home", tmp]), 0)
            finally:
                if old is None:
                    os.environ.pop("SOMNI_HOME", None)
                else:
                    os.environ["SOMNI_HOME"] = old
            self.assertIn("no practice yet", out.getvalue())
