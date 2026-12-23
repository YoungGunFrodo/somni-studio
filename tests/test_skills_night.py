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



def T(a, n):
    return {"all": [a, n]}


class NightVerdictTest(unittest.TestCase):
    """The user's rule (2026-12-23): dips within chance pass, not twice running, never really below the floor."""
    OLD = {"tools": T(34, 40), "notes": T(5, 24), "self": T(14, 24), "multi": T(14, 24)}

    def test_the_night_of_12_23_passes(self):
        new = {"tools": T(32, 40), "notes": T(10, 24), "self": T(24, 24), "multi": T(12, 24)}
        ok, why, dips = skills_night.night_verdict(new, self.OLD, self.OLD, [])
        self.assertTrue(ok, why)
        self.assertEqual(sorted(dips), ["multi", "tools"])

    def test_same_set_dipping_again_is_refused(self):
        new = {"tools": T(32, 40), "notes": T(10, 24), "self": T(24, 24), "multi": T(15, 24)}
        ok, why, _ = skills_night.night_verdict(new, self.OLD, self.OLD, ["tools"])
        self.assertFalse(ok)
        self.assertIn("two nights running", why)

    def test_real_drop_is_refused_even_with_a_better_total(self):
        new = {"tools": T(34, 40), "notes": T(20, 24), "self": T(24, 24), "multi": T(5, 24)}
        ok, why, _ = skills_night.night_verdict(new, self.OLD, self.OLD, [])
        self.assertFalse(ok)
        self.assertIn("beyond chance", why)

    def test_no_gain_overall_is_refused(self):
        ok, why, _ = skills_night.night_verdict(dict(self.OLD), self.OLD, self.OLD, [])
        self.assertFalse(ok)
        self.assertIn("overall", why)

    def test_slow_slide_below_the_floor_is_refused(self):
        old = {"tools": T(27, 40), "notes": T(5, 24)}            # last night's adapter had already slid
        floor = {"tools": T(36, 40), "notes": T(5, 24)}
        new = {"tools": T(26, 40), "notes": T(12, 24)}
        ok, why, _ = skills_night.night_verdict(new, old, floor, [])
        self.assertFalse(ok)
        self.assertIn("floor", why)

    def test_blind_lookups_still_refused(self):
        old = {"tools": {"all": [70, 100], "plain": [25, 25]}}
        new = {"tools": {"all": [78, 100], "plain": [21, 25]}}
        self.assertFalse(skills_night.night_verdict(new, old, old, [])[0])



class RisingFloorTest(unittest.TestCase):
    """The user's rising floor (2026-12-23): up only on a confirmed gain beyond chance, never down."""
    NONE = {"self": T(14, 24), "tools": T(34, 40)}

    def test_real_confirmed_gain_raises_the_floor(self):
        state = {}
        raised = skills_night.raise_floor(state, self.NONE, {"self": T(24, 24), "tools": T(32, 40)},
                                          lambda t: [46, 48])
        self.assertEqual(raised, ["self"])
        self.assertEqual(state["floor"]["self"], [70, 72])
        self.assertNotIn("tools", state["floor"])
        self.assertEqual(skills_night.floor_of(state, self.NONE)["tools"]["all"], [34, 40])

    def test_lucky_night_not_confirmed_keeps_the_floor(self):
        state = {}
        raised = skills_night.raise_floor(state, self.NONE, {"self": T(21, 24)}, lambda t: [16, 48])
        self.assertEqual(raised, [])
        self.assertEqual(skills_night.floor_of(state, self.NONE)["self"]["all"], [14, 24])

    def test_small_gain_asks_for_no_confirmation(self):
        asked = []
        skills_night.raise_floor({}, self.NONE, {"self": T(16, 24)}, lambda t: asked.append(t) or [0, 0])
        self.assertEqual(asked, [])

    def test_floor_never_goes_down(self):
        state = {"floor": {"self": [70, 72]}}
        skills_night.raise_floor(state, self.NONE, {"self": T(15, 24)}, lambda t: [0, 0])
        self.assertEqual(state["floor"]["self"], [70, 72])

    def test_risen_floor_refuses_a_slide(self):
        state = {"floor": {"self": [70, 72]}}
        floor = skills_night.floor_of(state, self.NONE)
        new = {"self": T(16, 24), "tools": T(40, 40)}
        old = {"self": T(17, 24), "tools": T(30, 40)}
        ok, why, _ = skills_night.night_verdict(new, old, floor, [])
        self.assertFalse(ok)
        self.assertIn("floor", why)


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
