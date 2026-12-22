"""somni/llama_judge.py: one server holds standing adapters (always on) and each side's experts (on for that side)."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from somni_studio.somni import llama_judge


class JudgeScalesTest(unittest.TestCase):
    def test_each_side_switches_on_only_its_own_experts(self):
        d = Path(tempfile.mkdtemp())
        std = d / "std.gguf"
        std.write_bytes(b"x")
        server = llama_judge.JudgeServer("base", d, d, [(std, 0.5), (d / "missing.gguf", 1.0)])
        ggufs = {"cur": [d / "c0.gguf"], "cand": [d / "k0.gguf", d / "k1.gguf"]}
        with mock.patch("somni_studio.engine.llama.lora_ggufs", lambda ex, *a: ggufs[Path(ex).name] if ex else []):
            cur = server.add_side(str(d / "cur"))
            cand = server.add_side(str(d / "cand"))
            base = server.add_side(None)
        self.assertEqual(len(server.loras), 4)                       # missing standing adapter left out
        self.assertEqual([s["scale"] for s in server.scales(cur)], [0.5, 1.0, 0.0, 0.0])
        self.assertEqual([s["scale"] for s in server.scales(cand)], [0.5, 0.0, 1.0, 1.0])
        self.assertEqual([s["scale"] for s in server.scales(base)], [0.5, 0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
