"""Skill replay (2026-12-13): coverage first (a skill is never dropped), then a budget; the retention gate."""
import json
import tempfile
import unittest
from pathlib import Path

import skill_replay as sr


def win(rid, calls, i=0):
    return {"id": rid, "try": i, "kept": True, "passed": True, "calls": calls, "lesson": [{"role": "user"}]}


def write(path: Path, tries):
    path.write_text("".join(json.dumps(t) + "\n" for t in tries), encoding="utf-8")


class KeyTest(unittest.TestCase):
    def test_keys(self):
        self.assertEqual(sr.skill_key(win("a", ["find_tools", "file_read", "file_read"])), "tools:file_read")
        self.assertEqual(sr.skill_key(win("a", ["find_tools", "reminder", "home_control"])),
                         "tools:home_control+reminder")
        self.assertEqual(sr.skill_key(win("a", ["find_tools"])), "looked-then-answered")
        self.assertEqual(sr.skill_key(win("a", [])), "answered")


class StoreTest(unittest.TestCase):
    def test_a_skill_is_never_dropped_and_the_budget_holds(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            store = d / "replay.jsonl"
            old = d / "night1.jsonl"
            write(old, [win("rare", ["find_tools", "web_search"])])
            sr.update(store, [old], budget=3)
            new = d / "night2.jsonl"
            write(new, [win(f"file{i}", ["find_tools", "file_read"]) for i in range(10)])
            rec = sr.update(store, [new], budget=3)
            skills = {e["skill"] for e in sr.load(store)}
            self.assertIn("tools:web_search", skills)            # the old skill is kept
            self.assertEqual(rec["wins"], 3)                       # the budget holds
            self.assertEqual(rec["skills"]["tools:file_read"], 2)

    def test_coverage_beats_the_budget(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            f = d / "n.jsonl"
            write(f, [win("a", ["file_read"]), win("b", ["reminder"]), win("c", ["web_search"])])
            rec = sr.update(d / "replay.jsonl", [f], budget=1)
            self.assertEqual(rec["wins"], 3)                       # one per skill even past the budget

    def test_failures_runaways_and_repeats_are_left_out(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            f = d / "n.jsonl"
            lost = {**win("x", ["file_read"]), "kept": False, "passed": False}
            loop = win("y", ["find_tools"] + ["memory_remember"] * 12)
            write(f, [win("a", ["file_read"]), lost, loop])
            store = d / "replay.jsonl"
            sr.update(store, [f])
            rec = sr.update(store, [f])                            # the same file again adds nothing
            self.assertEqual([e["id"] for e in sr.load(store)], ["a"])
            self.assertEqual(rec["added"], 0)

    def test_newest_win_of_a_skill_comes_first(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            store = d / "replay.jsonl"
            a, b = d / "a.jsonl", d / "b.jsonl"
            write(a, [win("old", ["file_read"])])
            sr.update(store, [a], budget=1)
            write(b, [win("new", ["file_read"])])
            sr.update(store, [b], budget=1)
            self.assertEqual([e["id"] for e in sr.load(store)], ["new"])


class RetentionTest(unittest.TestCase):
    def test_verdict(self):
        ok, _ = sr.retention_verdict({"s": -0.30, "t": -0.5}, {"s": -0.25, "t": -0.6})
        self.assertTrue(ok)
        ok, why = sr.retention_verdict({"s": -0.50}, {"s": -0.25})
        self.assertFalse(ok)
        self.assertIn("s", why)

    def test_per_skill_logp(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "lp.out"
            out.write_text('{"i": 0, "logp": -10.0, "n": 100}\n{"i": 1, "logp": -30.0, "n": 100}\n', encoding="utf-8")
            got = sr.per_skill_logp(out, [{"origin": "a"}, {"origin": "b"}], {"a": "s", "b": "s"})
            self.assertAlmostEqual(got["s"], -0.2)


if __name__ == "__main__":
    unittest.main()


class PruneTest(unittest.TestCase):
    def test_keeps_the_newest_whole_checkpoints(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "vulkan"))
        from train_lora import prune_checkpoints
        with tempfile.TemporaryDirectory() as d:
            ck = Path(d)
            for step in (10, 20, 30, 40):
                x = ck / f"checkpoint_step_{step:08d}"
                x.mkdir()
                for f in ("model.gguf", "optimizer.gguf", "metadata.txt"):
                    if step != 40 or f != "optimizer.gguf":          # step 40 was cut off mid-save
                        (x / f).write_text("x")
            self.assertEqual(prune_checkpoints(ck, keep=2), 1)
            self.assertEqual(sorted(p.name[-2:] for p in ck.iterdir()), ["20", "30", "40"])


def call(name, **args):
    return {"role": "assistant", "tool_calls": [{"function": {"name": name, "arguments": args}}]}


class CleanWinTest(unittest.TestCase):
    """2026-12-23: a request keeps its shortest win; a win that repeats a call with the same arguments is left out."""

    def test_shortest_win_of_a_request(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            store, f = d / "replay.jsonl", d / "night.jsonl"
            write(f, [win("due", ["find_tools", "file_list", "run_check", "run_check", "file_read"], 0),
                      win("due", ["find_tools", "file_list", "file_read"], 1)])
            sr.update(store, [f])
            kept = sr.load(store)
            self.assertEqual([e["try"]["try"] for e in kept], [1])
            self.assertEqual(kept[0]["skill"], "tools:file_list+file_read")   # no run_check "skill" from the loop

    def test_identical_repeat_left_out(self):
        loop = win("x", ["memory_remember", "memory_remember", "file_read"])
        loop["lesson"] = [call("memory_remember", fact="a"), call("memory_remember", fact="a"), call("file_read", path="p")]
        fine = win("y", ["file_list", "file_list"])
        fine["lesson"] = [call("file_list", folder="a"), call("file_list", folder="b")]
        self.assertTrue(sr.repeats_a_call(loop))
        self.assertFalse(sr.repeats_a_call(fine))                    # two folders listed is not a loop
