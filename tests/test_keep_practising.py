"""Keep practising (2026-12-16): more, and easier, variations while a failure's family is short of distinct wins."""
import time
import unittest

import nightly_practice as np_
import variants


class ShortFamiliesTest(unittest.TestCase):
    def test_family_coverage_counts_distinct_solved_problems(self):
        cases = [{"id": "a"}, {"id": "a-v1", "variant_of": "a"}, {"id": "a-v2", "variant_of": "a"},
                 {"id": "b"}, {"id": "b-v1", "variant_of": "b"}]
        turns = [{"id": "a", "kept": True}, {"id": "a", "kept": True},          # two wins, one problem
                 {"id": "b", "kept": True}]
        self.assertEqual(np_.short_families(cases, turns), {"a": 1})          # a: 1 of 3; b: 1 of 2 is enough


class TopUpTest(unittest.TestCase):
    def run_top_up(self, solves):
        cases = [{"id": "a", "ask": "find my note"}]
        turns, written, practised = [], [], []

        def write(seeds, seen, easier, tag):
            written.append(([s["id"] for s in seeds], set(easier), tag, set(seen)))
            return [{"id": f"a-{tag}{i}", "ask": f"variation {tag}{i}", "variant_of": "a"} for i in (1, 2)]

        def practise(new):
            practised.append([c["id"] for c in new])
            turns.extend({"id": c["id"], "kept": c["id"] in solves} for c in new)

        np_.top_up(cases, turns, practise, write, time.time())
        return cases, written, practised

    def test_easier_when_none_solved_then_stops_once_enough(self):
        cases, written, practised = self.run_top_up({"a-t2v1", "a-t2v2", "a-t3v1"})
        self.assertEqual(written[0][1], {"a"})              # nothing solved yet: a step easier
        self.assertIn("find my note", written[0][3])        # never the same request again
        self.assertEqual(len(written), 3)                   # 2 of 5 after round 2 is short; 3 of 7 after round 3
        self.assertEqual(len(cases), 7)

    def test_stops_when_covered(self):
        cases, written, _ = self.run_top_up({"a-t1v1", "a-t1v2"})
        self.assertEqual(len(written), 1)                   # 2 of 3 solved: enough, no more rounds

    def test_stops_when_out_of_time(self):
        cases, turns = [{"id": "a", "ask": "x"}], []
        calls = []
        np_.top_up(cases, turns, lambda new: None, lambda *a: calls.append(a) or [], time.time() - 3600 * 2)
        self.assertEqual(calls, [])


class EasierPromptTest(unittest.TestCase):
    def test_easier_adds_the_step_down_and_ids_carry_the_round(self):
        prompts = []

        def complete(msgs, n):
            prompts.append(msgs[0]["content"])
            return '[{"ask": "how many tins for the hall?", "check": {"reply_has": ["3"]}}]'

        cases = [{"id": "a", "ask": "how many tins of paint?", "spec": {"reply_has": ["4"]}}]
        kept, _ = variants.variants_of(complete, cases, {"workspace": {"n.md": "hall 3 tins"}}, {}, {"reply_has"},
                                       lambda spec, reply, calls: True, k=1, easier={"a"}, tag="t2v")
        self.assertIn("EASIER", prompts[0])
        self.assertEqual(kept[0]["id"], "a-t2v1")
        variants.variants_of(complete, cases, {"workspace": {"n.md": "hall 3 tins"}}, {}, {"reply_has"},
                             lambda spec, reply, calls: True, k=1)
        self.assertNotIn("EASIER", prompts[1])


if __name__ == "__main__":
    unittest.main()
