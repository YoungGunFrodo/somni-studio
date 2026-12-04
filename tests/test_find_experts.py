"""Somni answers with the adopted experts only; a trained but unadopted folder is for pictures."""
import json
import tempfile
import unittest
from pathlib import Path

from somni_studio.somni.home import HomePaths, find_experts


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


class FindExpertsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.paths = HomePaths(self.home)
        write(self.home / "checkpoints" / "registry.json", {"base": "ckpt-0000", "active": "ckpt-0000"})
        (self.home / "checkpoints" / "ckpt-0000").mkdir()
        write(self.home / "adapters" / "experts-1" / "experts.json", {"experts": 1, "route": [0.3]})

    def tearDown(self):
        self.tmp.cleanup()

    def test_an_unadopted_expert_is_not_used_for_answers(self):
        self.assertEqual(find_experts(self.paths).source, "none")

    def candidate(self, status):
        write(self.home / "checkpoints" / "ckpt-0001" / "adapter" / "experts.json", {"experts": 1, "route": [0.3]})
        write(self.home / "checkpoints" / "registry.json", {"base": "ckpt-0000", "active": "ckpt-0000",
                                                            "candidates": {"ckpt-0001": {"status": status}}})

    def test_the_brain_picture_shows_a_sleep_waiting_for_review(self):
        self.candidate("awaiting review")
        found = find_experts(self.paths, unadopted=True)
        self.assertEqual((found.source, found.checkpoint), ("latest", "ckpt-0001"))
        self.assertEqual(find_experts(self.paths).source, "none")

    def test_a_rejected_sleep_or_a_stray_folder_is_not_drawn(self):
        self.assertEqual(find_experts(self.paths, unadopted=True).source, "none")    # adapters/ only
        self.candidate("rejected")
        self.assertEqual(find_experts(self.paths, unadopted=True).source, "none")

    def test_an_adopted_checkpoint_is_used(self):
        write(self.home / "checkpoints" / "ckpt-0001" / "adapter" / "experts.json", {"experts": 1, "route": [0.3]})
        write(self.home / "checkpoints" / "registry.json", {"base": "ckpt-0000", "active": "ckpt-0001"})
        found = find_experts(self.paths)
        self.assertEqual((found.source, found.checkpoint), ("active", "ckpt-0001"))


if __name__ == "__main__":
    unittest.main()
