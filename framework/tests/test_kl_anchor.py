"""The KL anchor (experts.chunked_kl, ExpertTrainer.kl_anchor, ctx["skip_new"]), 2026-12-04: on rehearsal examples the
model's whole next-word distribution is kept near the model as it was before tonight's expert. Tiny models, CPU."""
import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from sleepai.models.experts import _module_class, chunked_kl
from tests.test_trainer_resume import ignore_pc_load, tiny_model


class ChunkedKlTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.head = torch.nn.Linear(16, 50, bias=False)

    def direct(self, h, r):
        logp = torch.log_softmax(self.head(h).float(), -1)
        logq = torch.log_softmax(self.head(r).float(), -1).detach()
        return (logq.exp() * (logq - logp)).sum(-1)

    def test_same_values_and_gradients_as_all_at_once(self):
        h = torch.randn(300, 16, requires_grad=True)
        r = torch.randn(300, 16)
        a = chunked_kl(self.head, h, r, rows=64)
        b = self.direct(h, r)
        self.assertTrue(torch.allclose(a, b, atol=1e-5))
        ga, = torch.autograd.grad(a.sum(), h)
        h2 = h.detach().clone().requires_grad_(True)
        gb, = torch.autograd.grad(self.direct(h2, r).sum(), h2)
        self.assertTrue(torch.allclose(ga, gb, atol=1e-5))

    def test_zero_when_nothing_moved_and_positive_otherwise(self):
        h = torch.randn(40, 16)
        self.assertLess(float(chunked_kl(self.head, h, h).abs().max()), 1e-5)
        self.assertGreater(float(chunked_kl(self.head, h + torch.randn(40, 16), h).min()), 0.0)


class SkipNewTest(unittest.TestCase):
    def test_skip_new_is_the_model_without_tonights_expert(self):
        torch.manual_seed(1)
        cls = _module_class()
        ctx: dict = {}
        layer = cls(torch.nn.Linear(8, 8), ctx)
        layer.add_expert(4, 8.0, 20.0)          # an older night (gate open)
        layer.add_expert(4, 8.0, 20.0)          # tonight
        for p in (layer.B[0], layer.B[1]):
            torch.nn.init.normal_(p)
        x = torch.randn(3, 5, 8)
        full = layer(x)
        ctx["skip_new"] = True
        skipped = layer(x)
        ctx["skip_new"] = False
        self.assertFalse(torch.allclose(full, skipped))
        layer.B[1].data.zero_()                 # tonight's expert adds nothing: the two must agree
        self.assertTrue(torch.allclose(layer(x), skipped, atol=1e-6))


class TrainWithAnchorTest(unittest.TestCase):
    def setUp(self):
        ignore_pc_load(self)
        self.dir = Path(tempfile.mkdtemp(prefix="sleepai-kl-"))
        self.base = tiny_model(self.dir / "base")
        if self.base is None:
            self.skipTest("no local Qwen3 tokenizer")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_a_night_trains_with_the_anchor_and_reports_it(self):
        from sleepai.models.base import TrainingExample
        from sleepai.models.experts import ExpertTrainer

        class Student:
            adapter_dir = None
        trainer = ExpertTrainer(self.base, str(self.dir / "out"), gated=False, route=False, max_len=64,
                                batch_size=4, seed=1)
        trainer.kl_anchor = 1.0
        new = [TrainingExample(f"what is item {i}?", f"item {i} is {i * 7}.") for i in range(220)]
        stay = [TrainingExample(f"say a word about {i}", f"{i} is a number.", 1.0, "base") for i in range(220)]
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            trainer.train(Student(), new + stay, epochs=1, from_base=True, out_name="t")
        log = printed.getvalue()
        self.assertIn(" kl ", log, log[-600:])


if __name__ == "__main__":
    unittest.main()
