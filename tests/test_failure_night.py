"""The skills loop's night (scripts/nightly_practice.py failure_night), with the model replaced by made-up tries."""
import argparse
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "framework"), str(ROOT)]


def lesson_row(i, request, corrected=(), outcome="looked", calls=()):
    steps = [{"role": "user", "content": request}]
    for name, args in calls:
        steps.append({"role": "assistant", "tool_calls": [{"function": {"name": name, "arguments": args}}]})
    return {"id": f"t{i}", "request": request, "steps": steps, "before": [], "outcome": outcome, "day": 5,
            "corrected": [{"kind": k, "wrong": "x"} for k in corrected], "time": "2026-12-01 10:00"}


class FailureNight(unittest.TestCase):
    def setUp(self):
        # own_practice sets SOMNI_THINKING=1 on import (as live Studio); put it back for the tests that follow
        self._thinking = os.environ.get("SOMNI_THINKING")

    def tearDown(self):
        if self._thinking is None:
            os.environ.pop("SOMNI_THINKING", None)
        else:
            os.environ["SOMNI_THINKING"] = self._thinking

    def test_tries_until_solved_then_feedback_and_writes_weighted_examples(self):
        import nightly_practice as night
        import practice
        from somni_studio.engine import llama
        home = Path(tempfile.mkdtemp())
        (home / "workspace").mkdir()
        (home / "workspace" / "list.txt").write_text("tent, stove", encoding="utf-8")
        rows = [lesson_row(1, "what's on my packing list", corrected=["answered without using a tool"]),
                lesson_row(2, "turn off the office light", outcome="failed",
                           calls=[("home_control", '{"entity_id": "light.office", "action": "turn_off"}')]),
                lesson_row(3, "hi", outcome="no tool")]
        (home / "tool_lessons.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        import day_cases
        found = day_cases.failures(home)
        self.assertEqual(sorted(c["id"] for c in found), ["day-t1", "day-t2"])

        seen = []

        def collect(args, tries, make_house):
            out = []
            for c in tries:
                house = make_house(c)
                if c["id"] == "day-t2":     # the copy starts with the light the other way round
                    seen.append(house.states["light.office"]["state"])
                # day-t1 is solved on the second sampled try; day-t2 never, so it gets the feedback round
                win = c["id"] == "day-t1" and c["try_no"] == 1
                out.append({"id": c["id"], "try": c["try_no"], "passed": win, "corrections": [],
                            "lesson": [{"role": "user"}, {"role": "assistant", "content": f"r{c['try_no']}",
                                                         "reasoning_content": "t"}],
                            "failed_parts": [] if win else ["you didn't actually do it"]})
            return out, {"passed": sum(o["passed"] for o in out), "total": len(out)}
        plain = practice.collect_cases, practice.lesson_steps, llama.tokenizer
        practice.collect_cases = collect
        practice.lesson_steps = lambda t, tok: [("p-" + t["id"], t["lesson"][-1]["content"], "think")]

        class Tok:
            eos_token = "<eos>"
        llama.tokenizer = lambda *_a, **_k: Tok()
        try:
            states = {"light.office": {"entity_id": "light.office", "state": "off", "attributes": {}}}
            args = argparse.Namespace(tries=3)
            rc = night.failure_night(args, home, found, states, {"light.office": "Office"}, [], night.twin_class())
        finally:
            practice.collect_cases, practice.lesson_steps, llama.tokenizer = plain
        self.assertEqual(rc, 0)
        self.assertTrue(seen and all(s == "on" for s in seen))       # must end off, so it starts on
        name = next((home / "practice").glob("skills-turns-*.json"))
        turns = json.loads(name.read_text(encoding="utf-8"))
        t1 = [t["try"] for t in turns if t["id"] == "day-t1"]
        t2 = [(t["try"], t.get("note")) for t in turns if t["id"] == "day-t2"]
        self.assertEqual(t1, [0, 1])                                    # stopped once it worked
        self.assertEqual(t2, [(0, None), (1, None), (2, None), (3, "feedback")])
        rows = [json.loads(x) for x in next((home / "practice").glob("skills-2*.jsonl")).read_text(
            encoding="utf-8").splitlines()]
        w = {(r["origin"], r["completion"]): r["weight"] for r in rows}
        self.assertGreater(w[("day-t1", "r1<eos>")], 0)                 # the win pushed up
        self.assertLess(w[("day-t1", "r0<eos>")], 0)                    # its failed try pushed down
        self.assertFalse(any(o == "day-t2" for o, _ in w))              # all failed: nothing to learn yet
        unsolved = json.loads(next((home / "practice").glob("skills-unsolved-*.json")).read_text(encoding="utf-8"))
        self.assertEqual([u["id"] for u in unsolved["unsolved"]], ["day-t2"])


if __name__ == "__main__":
    unittest.main()
