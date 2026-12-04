import importlib.util
import unittest

from somni_studio.settings import SettingsError, StudioSettings

from .helpers import SOMNI_REPO, require_somni

HAVE_TORCH = importlib.util.find_spec("torch") is not None


class DtypeSettingTest(unittest.TestCase):
    def test_default_is_auto_and_choices_are_validated(self):
        self.assertEqual(StudioSettings().provider.dtype, "auto")
        self.assertEqual(StudioSettings().merged({"provider": {"dtype": "float16"}}).provider.dtype, "float16")
        with self.assertRaisesRegex(SettingsError, "provider.dtype"):
            StudioSettings().merged({"provider": {"dtype": "fp8"}})


@unittest.skipUnless(HAVE_TORCH, "torch is not installed")
class PrecisionTest(unittest.TestCase):
    def test_explicit_choices(self):
        import torch

        from somni_studio.engine.precision import resolve_dtype
        self.assertIs(resolve_dtype("float16"), torch.float16)
        self.assertIs(resolve_dtype("bfloat16"), torch.bfloat16)
        self.assertIn(resolve_dtype("auto"), (torch.float16, torch.bfloat16, torch.float32))

    def test_the_framework_loader_takes_the_answering_dtype(self):
        require_somni(self)
        import torch

        from somni_studio.somni.runtime import ensure_sleepai
        ensure_sleepai(SOMNI_REPO)
        from sleepai.models import hf
        self.assertTrue(callable(hf.set_load_dtype))
        hf.set_load_dtype(torch.float16)
        try:
            self.assertIs(hf._LOAD_DTYPE, torch.float16)
        finally:
            hf.set_load_dtype(None)
        self.assertIsNone(hf._LOAD_DTYPE)


if __name__ == "__main__":
    unittest.main()
