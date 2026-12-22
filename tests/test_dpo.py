"""Stage 2 (learning from failures): pairs, the DPO weights, and the fallback to the wins adapter (no GPU)."""
import json
import math
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "framework"), str(ROOT)]

import dpo_train  # noqa: E402
import reward_dataset  # noqa: E402
import skills_train  # noqa: E402


def try_(i, won, steps):
    return {"id": "r1", "try": i, "kept": won, "passed": won, "lesson": [1], "steps": steps}


def render(t):
    return t["steps"]


class PairsTest(unittest.TestCase):
    def test_whole_tries_are_paired(self):
        win = try_(0, True, [("P1", "look up"), ("P2", "do it")])
        fail = try_(1, False, [("P1b", "look up"), ("P2b", "give up")])
        out, why = reward_dataset.build_pairs({"r1": [win, fail]}, render)
        self.assertEqual(out[0]["chosen"], [["P1", "look up"], ["P2", "do it"]])
        self.assertEqual(out[0]["rejected"], [["P1b", "look up"], ["P2b", "give up"]])

    def test_identical_answers_are_not_a_pair(self):
        out, why = reward_dataset.build_pairs({"r1": [try_(0, True, [("P", "a")]), try_(1, False, [("Q", "a")])]},
                                              render)
        self.assertEqual(out, [])
        self.assertEqual(why["same answers"], 1)

    def test_no_pair_without_both(self):
        out, why = reward_dataset.build_pairs({"r1": [try_(0, True, [("P", "a")])]}, render)
        self.assertEqual(out, [])
        self.assertEqual(why["no failure"], 1)


class WeightsTest(unittest.TestCase):
    PAIRS = [{"chosen": [["p1", "a"], ["p2", "b"]], "rejected": [["p1", "c"]]}]

    def test_try_score_is_the_sum_of_its_steps(self):
        rows, owner = dpo_train.flat(self.PAIRS)
        self.assertEqual(owner, [(0, 1), (0, 1), (0, -1)])
        self.assertEqual(dpo_train.sums([-1.0, -2.0, -5.0], owner, 1), [[-3.0, -5.0]])

    def test_start_weights(self):
        # at the start the policy is the reference: margin 0, sigmoid 0.5
        rows, owner = dpo_train.flat(self.PAIRS)
        ref = dpo_train.sums([-1.0, -2.0, -5.0], owner, 1)
        m = dpo_train.margins(ref, ref, 0.1)
        self.assertEqual(m, [0.0])
        w = [x["weight"] for x in dpo_train.weighted(rows, owner, m, [10, 20, 30], 0.1, 1.0)]
        self.assertEqual(w, [round(0.1 * 0.5 * 10 + 1.0, 4), round(0.1 * 0.5 * 20 + 1.0, 4), round(-0.1 * 0.5 * 30, 4)])

    def test_learned_pairs_push_less(self):
        # once the win is much preferred, the push shrinks (DPO's self-limit)
        rows, owner = dpo_train.flat(self.PAIRS)
        ref = [[-3.0, -5.0]]
        pol = [[-1.0, -40.0]]
        m = dpo_train.margins(pol, ref, 0.1)
        w = dpo_train.weighted(rows, owner, m, [10, 10, 10], 0.1, 0.0)[2]["weight"]
        self.assertAlmostEqual(abs(w), 0.1 * 10 / (1 + math.exp(m[0])), places=3)
        self.assertLess(abs(w), 0.1 * 0.5 * 10)


class TrainerExactTest(unittest.TestCase):
    """The piece weights against the trainer's own rules, re-done here: the segment mask from re-tokenized prefixes
    (common/finetune.cpp), shifted by one (position t predicts token t+1), loss -w log p / n per piece of ub
    positions (cross_entropy_loss_masked.comp). Every answer token must come out at exactly coef."""

    def effective(self, tok, segs, ub):
        text, ends = "", []
        for sg in segs:
            text += sg["text"]
            ends.append(len(tok(text, add_special_tokens=False).input_ids))
        n = ends[-1]
        mask = [0.0] * n
        start = 0
        for sg, end in zip(segs, ends):
            for t in range(start, end):
                mask[t] = sg["weight"]
            start = end
        rows = [mask[t + 1] if t + 1 < n else 0.0 for t in range(n)]          # the shift
        eff = {}
        for p0 in range(0, n, ub):
            piece = rows[p0:p0 + ub]
            valid = sum(1 for w in piece if w != 0)
            for k, w in enumerate(piece):
                if w != 0:
                    eff[p0 + k + 1] = w / valid                               # token p0+k+1, predicted at p0+k
        return eff

    def test_every_answer_token_gets_coef(self):
        try:
            from somni_studio.engine import llama
            from somni_studio.somni.home import HomePaths, base_model
            tok = llama.tokenizer(base_model(HomePaths(ROOT / "data" / "home")))
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"no tokenizer: {e}")
        prompt = "<|im_start|>user\n" + "Tell me about the garden. " * 60 + "<|im_end|>\n<|im_start|>assistant\n"
        completion = "The tomatoes need water every morning, and the basil likes sun. " * 50 + "<|im_end|>"
        for ub in (64, 256):
            for coef in (0.3, -0.05):
                segs, exact = dpo_train.piece_segments(tok, prompt, completion, coef, ub)
                self.assertTrue(exact)
                eff = self.effective(tok, segs, ub)
                n_prompt = len(tok(prompt, add_special_tokens=False).input_ids)
                n = len(tok(prompt + completion, add_special_tokens=False).input_ids)
                self.assertEqual(sorted(eff), list(range(n_prompt, n)))          # every answer token, nothing else
                for j, w in eff.items():
                    self.assertAlmostEqual(w, coef, places=3, msg=f"token {j}, ub {ub}")


class FallbackTest(unittest.TestCase):
    def test_too_few_pairs_keeps_the_wins_adapter(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            (work / "pairs.jsonl").write_text(json.dumps({"chosen": [["p", "c"]], "rejected": [["p", "r"]]}) + "\n")
            start = work / "wins.gguf"
            got, rec = skills_train.gated_dpo(lambda *a, **k: "", "py", work, [], "", "", 3072, work, "t", start)
            self.assertEqual(got, start)
            self.assertIn("skipped", rec["stage2"])

    def test_gate_failure_keeps_the_wins_adapter(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            (work / "pairs.jsonl").write_text("".join(
                json.dumps({"chosen": [["p", f"c{i}"]], "rejected": [["p", "r"]]}) + "\n" for i in range(6)))
            start = work / "wins.gguf"
            said = "[dpo] GATE did not take: the pairs' mean margin did not rise"
            got, rec = skills_train.gated_dpo(lambda *a, **k: said, "py", work, [], "", "", 3072, work, "t", start)
            self.assertEqual(got, start)
            self.assertIn("did not take", rec["stage2"])


if __name__ == "__main__":
    unittest.main()


class LeanestTest(unittest.TestCase):
    def test_fewest_calls_newest_first(self):
        import reward_dataset
        won = [{"id": "a", "calls": ["x", "y", "z"]}, {"id": "b", "calls": ["x"]}, {"id": "c", "calls": ["y"]}]
        self.assertEqual([t["id"] for t in reward_dataset.leanest(won)], ["b", "c"])
