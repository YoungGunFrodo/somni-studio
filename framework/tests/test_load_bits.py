"""4-bit base loading (models/hf.set_load_bits) and the expert wrapper taking 4-bit layers (CHANGES 16)."""
import unittest
from pathlib import Path

import torch
from torch import nn

from sleepai.models import experts, hf


class Linear4bit(nn.Linear):
    """Stands in for bitsandbytes' 4-bit layer: the wrapper matches on the class name."""


class LoadBitsTest(unittest.TestCase):
    def tearDown(self):
        hf.set_load_bits(None)

    def test_default_is_full_precision(self):
        self.assertEqual(hf.load_kwargs("cuda", torch.bfloat16), {"torch_dtype": torch.bfloat16})

    def test_four_bits_on_the_gpu_only(self):
        hf.set_load_bits(4)
        self.assertEqual(hf.load_kwargs("cpu", torch.float32), {"torch_dtype": torch.float32})
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            self.skipTest("bitsandbytes not installed")
        kw = hf.load_kwargs("cuda", torch.float16)
        self.assertTrue(kw["quantization_config"].load_in_4bit)
        self.assertEqual(kw["torch_dtype"], torch.bfloat16)

    def test_other_bits_refused(self):
        with self.assertRaises(ValueError):
            hf.set_load_bits(8)

    def model_dir(self, gb: float) -> str:
        """A model folder whose weights "weigh" gb (weights_bytes faked: nothing large is written)."""
        import tempfile
        from unittest import mock
        d = Path(tempfile.mkdtemp(prefix="sleepai-bits-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(d, ignore_errors=True))
        sizes = getattr(self, "_sizes", None)
        if sizes is None:
            self._sizes = sizes = {}
            real = hf.weights_bytes
            patcher = mock.patch.object(hf, "weights_bytes", lambda m: sizes.get(str(m), real(m)))
            patcher.start()
            self.addCleanup(patcher.stop)
        sizes[str(d)] = int(gb * 2 ** 30)
        return str(d)

    def test_weights_bytes_reads_file_sizes(self):
        import tempfile
        d = Path(tempfile.mkdtemp(prefix="sleepai-bits-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(d, ignore_errors=True))
        (d / "a.safetensors").write_bytes(b"x" * 1000)
        (d / "b.safetensors").write_bytes(b"x" * 24)
        self.assertEqual(hf.weights_bytes(str(d)), 1024)

    def test_size_decides_before_loading(self):
        GB = 2 ** 30
        quiet = dict(log=lambda *_: None)
        four = 4 if hf.can_load_4bit() else None
        self.assertIsNone(hf.choose_load_bits(self.model_dir(8.0), 10 * GB, **quiet))     # a 4B on 10 GB: full
        self.assertEqual(hf.choose_load_bits(self.model_dir(19.0), 10 * GB, **quiet), four)   # a 9B: 4 bits
        self.assertEqual(hf.choose_load_bits(self.model_dir(9.0), 10 * GB, **quiet), four)    # no room to train
        self.assertIsNone(hf.choose_load_bits(self.model_dir(19.0), None, **quiet))     # no GPU: unchanged

    def test_explicit_setting_wins(self):
        hf.set_load_bits(4)
        self.assertEqual(hf.choose_load_bits(self.model_dir(1.0), 100 * 2 ** 30, log=lambda *_: None), 4)

    def test_failure_at_full_precision_means_four_bits_next_time(self):
        if not hf.can_load_4bit():
            self.skipTest("bitsandbytes not installed")
        model, out = self.model_dir(1.0), self.model_dir(0.0)
        self.assertIsNone(hf.choose_load_bits(model, 100 * 2 ** 30, out, log=lambda *_: None))
        self.assertTrue(hf.record_load_failure(out, "not even a short example fits"))
        self.assertEqual(hf.choose_load_bits(model, 100 * 2 ** 30, out, log=lambda *_: None), 4)

    def test_wrap_takes_four_bit_layers(self):
        model = nn.Module()
        model.q_proj = Linear4bit(8, 8)
        model.other = Linear4bit(8, 8)
        wrapped = experts.wrap(model, ["q_proj"], {})
        self.assertEqual([n for n, _ in wrapped], [".q_proj"])


if __name__ == "__main__":
    unittest.main()


class DropTensorsTest(unittest.TestCase):
    def test_a_model_that_refuses_to_move_is_emptied(self):
        """A 4-bit model refuses .to("meta") (2026-12-04): clear_cache empties its tensors instead."""
        import torch
        from sleepai.models import hf

        class Stubborn(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(64, 64)
                self.register_buffer("b", torch.ones(10))

            def to(self, *a, **k):
                raise ValueError("`.to` is not supported for `4-bit` models")
        m = Stubborn()
        hf._CACHE[("x", None)] = (m, None)
        hf.clear_cache()
        self.assertEqual(sum(t.numel() for t in m.parameters()) + sum(b.numel() for b in m.buffers()), 0)
        self.assertEqual(hf._CACHE, {})

