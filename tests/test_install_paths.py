"""A fresh install finds its own llama.cpp, trainer and graphics card (2026-12-20)."""
import unittest

from somni_studio.engine.llama import pick_device


class PickDeviceTest(unittest.TestCase):
    def test_the_card_not_the_processors_graphics(self):
        # an RX 6800 and the processor's Radeon graphics both report about 16 GB (shared memory)
        self.assertEqual(pick_device([("Vulkan0", "AMD Radeon RX 6800", 16368),
                                      ("Vulkan1", "AMD Radeon(TM) Graphics", 16068)]), "Vulkan0")
        self.assertEqual(pick_device([("Vulkan0", "Intel(R) UHD Graphics 770", 8000),
                                      ("Vulkan1", "NVIDIA GeForce RTX 3060", 12288)]), "Vulkan1")
        self.assertEqual(pick_device([("Vulkan0", "NVIDIA GeForce RTX 3060", 12288),
                                      ("Vulkan1", "NVIDIA GeForce RTX 4090", 24564)]), "Vulkan1")

    def test_only_built_in_graphics_or_nothing(self):
        self.assertEqual(pick_device([("Vulkan0", "Intel(R) Iris(R) Xe Graphics", 8000)]), "Vulkan0")
        self.assertEqual(pick_device([]), "")


class ModelFolderTest(unittest.TestCase):
    def test_a_folder_is_used_as_given(self):
        import tempfile
        from pathlib import Path
        from somni_studio.engine.llama import model_folder
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(model_folder(Path(d)), Path(d))
            self.assertEqual(model_folder(d), Path(d))


class ByteOrderMarkTest(unittest.TestCase):
    """Windows PowerShell 5.1 and some editors save JSON with a byte-order mark; Studio must still start."""

    def test_settings_with_a_bom(self):
        import json
        import tempfile
        from pathlib import Path
        from somni_studio.settings import load_settings
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "studio.json"
            p.write_text(json.dumps({"server": {"port": 8799}}), encoding="utf-8-sig")
            self.assertEqual(load_settings(p).server.port, 8799)


if __name__ == "__main__":
    unittest.main()
