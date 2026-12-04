"""models/hf.py: one model at a time on a card too small for two, and the teacher's text in the dtype that writes
fastest (added in Somni Studio's copy of the framework, 2026-12-02; were runtime patches in Studio before)."""
import unittest
from unittest import mock

from sleepai.models import hf


class CacheTest(unittest.TestCase):
    def test_cards_under_24_gb_hold_one_model(self):
        self.assertEqual(hf.cache_limit(16.0), 1)
        self.assertEqual(hf.cache_limit(48.0), 2)

    def test_loading_another_model_frees_the_first_on_a_small_card(self):
        freed = []
        fake = {"model": object()}

        def clear():
            freed.append(list(hf._CACHE))
            hf._CACHE.clear()
        saved = dict(hf._CACHE)
        hf._CACHE.clear()
        try:
            with mock.patch.object(hf, "cache_limit", lambda total_gb=None: 1), \
                    mock.patch.object(hf, "clear_cache", clear):
                hf._CACHE[("base", None)] = (fake, None)
                self.assertIs(hf._load("base", None)[0], fake, "cached: nothing freed")
                self.assertEqual(freed, [])
                try:
                    hf._load("base", "adapter")            # a real load follows; the cache was freed first
                except Exception:
                    pass
                self.assertEqual(freed, [[("base", None)]])
        finally:
            hf._CACHE.clear()
            hf._CACHE.update(saved)

    def test_the_load_dtype_is_used_when_none_is_asked_for_and_keeps_the_cache_key(self):
        import torch
        seen = []

        class Stop(Exception):
            pass

        def from_pretrained(name, torch_dtype=None, **kw):
            seen.append(torch_dtype)
            raise Stop
        saved = dict(hf._CACHE)
        hf._CACHE.clear()
        try:
            hf.set_load_dtype(torch.float16)
            tok = mock.Mock(pad_token="x")
            with mock.patch("transformers.AutoModelForCausalLM.from_pretrained", from_pretrained),                     mock.patch("transformers.AutoTokenizer.from_pretrained", lambda name: tok),                     mock.patch.object(hf, "cache_limit", lambda total_gb=None: 2):
                with self.assertRaises(Stop):
                    hf._load("base", None)
                with self.assertRaises(Stop):
                    hf._load("base", None, dtype=torch.float32)
            self.assertEqual(seen, [torch.float16, torch.float32], "asked-for dtype wins over the load dtype")
            hf._CACHE[("base", None)] = ("model", "tok")
            self.assertEqual(hf._load("base", None), ("model", "tok"), "same key as HFStudent's")
        finally:
            hf.set_load_dtype(None)
            hf._CACHE.clear()
            hf._CACHE.update(saved)

    def test_text_dtype_is_a_torch_dtype(self):
        import torch
        self.assertIn(hf.text_dtype(), (torch.float16, torch.bfloat16, torch.float32))


if __name__ == "__main__":
    unittest.main()
