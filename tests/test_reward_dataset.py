import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import reward_dataset as rd  # noqa: E402


def t(steps, kept=False, passed=None, n=0):
    return {"lesson": [{"role": "user"}] + [{"role": "assistant", "s": s} for s in steps],
            "kept": kept, "passed": kept if passed is None else passed, "try": n}


def render(tr):
    out, hist = [], "ask"
    for m in tr["lesson"][1:]:
        out.append((hist, m["s"]))
        hist += "|" + m["s"]
    return out


class RewardDataset(unittest.TestCase):
    def test_shared_steps_cancel_and_split_step_is_pushed(self):
        # two wins look up then act; two failures say "can't" straight away; one failure looks up then fails
        by = {"r": [t(["look", "act"], kept=True), t(["look", "act"], kept=True),
                    t(["cant"]), t(["cant"]), t(["look", "wrong"])]}
        out, why = rd.build(by, render)
        w = {(x["prompt"], x["completion"]): x["weight"] for x in out}
        # mean 0.4: look = 2*0.6 - 0.4 = 0.8, cant = -0.8, act = 1.2, wrong = -0.4
        self.assertAlmostEqual(w[("ask", "look")], 0.8)
        self.assertAlmostEqual(w[("ask", "cant")], -0.8)
        self.assertAlmostEqual(w[("ask|look", "act")], 1.2)
        self.assertAlmostEqual(w[("ask|look", "wrong")], -0.4)
        self.assertEqual(why["mixed"], 1)

    def test_all_same_outcome_teaches_nothing_unless_anchored(self):
        by = {"a": [t(["x"], kept=True, n=1), t(["y"], kept=True, n=0)], "b": [t(["z"]), t(["z"])]}
        out, why = rd.build(by, render)
        self.assertEqual(out, [])
        out, why = rd.build(by, render, anchor=0.1)
        self.assertEqual([(x["completion"], x["weight"]) for x in out], [("y", 0.1)])   # the first win only

    def test_passed_but_not_own_is_left_out(self):
        by = {"r": [t(["a"], kept=False, passed=True), t(["b"], kept=True), t(["c"])]}
        out, _ = rd.build(by, render)
        self.assertEqual(sorted(x["completion"] for x in out), ["b", "c"])

    def test_a_win_that_needed_a_correction_counts_half(self):
        self.assertEqual(rd.score({"kept": True, "corrections": [{"kind": "stopped before finishing"}]}), 0.5)
        self.assertEqual(rd.score({"kept": True, "corrections": []}), 1.0)
        self.assertEqual(rd.score({"kept": False, "passed": False}), 0.0)

    def test_nearly_cancelled_steps_are_dropped(self):
        by = {"r": [t(["s", "a"], kept=True), t(["s", "b"])]}
        out, why = rd.build(by, render)
        self.assertNotIn("s", [x["completion"] for x in out])
        self.assertEqual(why["steps cancelled"], 1)


if __name__ == "__main__":
    unittest.main()


class WinsOnlyTest(unittest.TestCase):
    """Expert iteration: one own win per request, weight 1, nothing pushed down; newest tries first."""

    def test_one_win_per_request_newest_first(self):
        from reward_dataset import build_wins
        by = {"a": [{"id": "a", "kept": True, "n": "new"}, {"id": "a", "kept": True, "n": "old"},
                    {"id": "a", "passed": False}],
              "b": [{"id": "b", "passed": False}],
              "c": [{"id": "c", "kept": True, "corrections": 1}]}          # needed the checker: not its own win
        out, why = build_wins(by, lambda t: [("p-" + t["n"], "c")])
        self.assertEqual([(x["prompt"], x["weight"]) for x in out], [("p-new", 1.0)])
        self.assertEqual(dict(why), {"won": 1, "none won": 2})


class RunawayTest(unittest.TestCase):
    def test_a_runaway_pass_is_a_failure(self):
        import reward_dataset as rd
        ok = {"kept": True, "passed": True, "calls": ["find_tools", "file_read", "file_read"]}
        loop = {"kept": True, "passed": True, "calls": ["find_tools"] + ["memory_remember"] * 12}
        many = {"kept": True, "passed": True, "calls": ["find_tools", "file_read"] * 9}
        self.assertEqual(rd.score(ok), 1.0)
        self.assertEqual(rd.score(loop), 0.0)
        self.assertEqual(rd.score(many), 0.0)
