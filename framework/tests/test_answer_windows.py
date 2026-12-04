"""Long answers trained in windows (experts.answer_windows) and the vocabulary loss in chunks
(experts.chunked_vocab_loss). 2026-12-04: the 9B's transfer sleep skipped 136 uses of examples whose answers were
over 128 tokens: the multi-step ones. Tiny models on the CPU."""
import unittest

import torch

from sleepai.models import prompt_frozen
from sleepai.models.experts import answer_windows, chunked_vocab_loss
from tests.test_prompt_frozen import tiny


def example(n=300, answers=((60, 140), (170, 290))):
    torch.manual_seed(3)
    ids = torch.randint(3, 128, (n,))
    lab = torch.full((n,), -100)
    for lo, hi in answers:                       # two assistant turns, a tool result between them
        lab[lo:hi] = ids[lo:hi]
    return ids, lab


class AnswerWindowsTest(unittest.TestCase):
    def test_every_trained_token_once_and_the_weight_kept(self):
        ids, lab = example()
        wins = answer_windows((ids, lab, 2.0, False), 50)
        self.assertGreater(len(wins), 3)
        seen = torch.zeros(len(lab), dtype=torch.long)
        for a, b, w, s in wins:
            self.assertEqual(len(a), len(b))
            self.assertTrue(torch.equal(a, ids[:len(a)]))
            trained = (b != -100).nonzero()[:, 0]
            self.assertLessEqual(int(trained[-1] - trained[0]) + 1, 50)
            seen[trained] += 1
            self.assertFalse(s)
        self.assertTrue(torch.equal(seen.bool(), lab != -100))
        self.assertEqual(int(seen.max()), 1)
        self.assertAlmostEqual(sum(w for _, _, w, _ in wins), 2.0, places=6)

    def test_short_answer_is_one_window(self):
        ids, lab = example(answers=((60, 90),))
        wins = answer_windows((ids, lab, 1.0, True), 50)
        self.assertEqual(len(wins), 1)
        self.assertTrue(torch.equal((wins[0][1] != -100), (lab != -100)[:len(wins[0][1])]))

    def check_same_loss(self, kind):
        """Windows read after a frozen prefix score each answer token exactly as the whole example does."""
        model = tiny(kind)
        ids, lab = example()
        with torch.no_grad():
            h = model.model(input_ids=ids[None]).last_hidden_state[0, :-1]
            t = lab[1:]
            whole = torch.nn.functional.cross_entropy(model.lm_head(h), t, ignore_index=-100, reduction="sum")
            total = 0.0
            for a, b, _, _ in answer_windows((ids, lab, 1.0, False), 50):
                split = max(0, prompt_frozen.answer_start(b[None]) - 1)
                hw = prompt_frozen.forward(model.model, a[None], torch.ones_like(a[None]), split,
                                           prefill_chunk=64)[0, :-1]
                total += float(torch.nn.functional.cross_entropy(model.lm_head(hw), b[1:], ignore_index=-100,
                                                                 reduction="sum"))
        self.assertAlmostEqual(total, float(whole), delta=1e-3 * abs(float(whole)))

    def test_same_loss_ordinary_attention(self):
        self.check_same_loss("qwen3")

    def test_same_loss_hybrid_linear_attention(self):
        self.check_same_loss("qwen3.5")


class ChunkedVocabLossTest(unittest.TestCase):
    def test_same_values_and_gradients(self):
        torch.manual_seed(0)
        head = torch.nn.Linear(32, 500, bias=False)
        h0 = torch.randn(300, 32)
        t = torch.randint(0, 500, (300,))
        t[290:] = -100                            # padding rows

        def run(rows):
            head.zero_grad()
            h = h0.clone().requires_grad_(True)
            loss = chunked_vocab_loss(head, h, t, rows=rows)
            loss.sum().backward()
            return loss.detach(), h.grad.clone(), head.weight.grad.clone()
        full, chunked = run(10_000), run(64)
        for x, y in zip(full, chunked):
            self.assertTrue(torch.allclose(x, y, atol=1e-5), (x - y).abs().max())


if __name__ == "__main__":
    unittest.main()
