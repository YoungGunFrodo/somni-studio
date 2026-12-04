"""Somni looking at itself (tools/self_look.py): read-only facts about its brain, history and design."""
import json
import tempfile
import types
import unittest
from pathlib import Path

from somni_studio.somni.home import HomePaths
from somni_studio.tools import self_look
from somni_studio.tools.base import ToolContext, ToolFailed
from somni_studio.tools.diagnose import _look_at_myself


class SelfLookTest(unittest.TestCase):
    def setUp(self):
        home = Path(tempfile.mkdtemp())
        (home / "config.json").write_text(json.dumps({"base_model": "Qwen/Qwen3.5-9B"}), encoding="utf-8")
        (home / "sleeps" / "sleep-0001").mkdir(parents=True)
        (home / "sleeps" / "sleep-0001" / "report.json").write_text(json.dumps(
            {"sleep_no": 1, "recommendation": "adopt", "consolidation": {"new_memories": ["a", "b"]}}),
            encoding="utf-8")
        (home / "archive" / "20261204-053639-Qwen-Qwen3-4B-Instruct-2507-snapshots-cdbee75").mkdir(parents=True)
        (home / "TRANSFER").write_text("", encoding="utf-8")
        self.studio = types.SimpleNamespace(
            paths=HomePaths(home), settings=types.SimpleNamespace(somni=types.SimpleNamespace(standing_adapters="")),
            engine=types.SimpleNamespace(status=lambda: {"model": "x"}), gpu=None, life=None)

    def test_brain(self):
        b = self_look.look(self.studio, "brain")
        self.assertEqual(b["model"], "Qwen3.5-9B")
        self.assertTrue(b["loaded_now"])
        self.assertEqual(b["brains_i_had_before"], ["Qwen-Qwen3-4B-Instruct-2507 (until 2026-12-04)"])
        self.assertIn("brain transfer", b["waiting"])

    def test_history(self):
        h = self_look.look(self.studio, "history")
        self.assertEqual(h["sleeps"], 1)
        self.assertEqual(h["last_sleeps"][0]["memories_learned"], 2)
        self.assertEqual(h["last_sleeps"][0]["outcome"], "adopt")

    def test_design_notes_list_and_read(self):
        d = self_look.look(self.studio, "design")
        names = [x["name"] for x in d["design_notes"]]
        self.assertIn("mind-design", names)
        self.assertIn("Mind", self_look.look(self.studio, "design", "mind-design")["text"][:200])
        self.assertIn("error", self_look.look(self.studio, "design", "../../secrets"))

    def test_unknown_part_and_no_access(self):
        self.assertIn("error", self_look.look(self.studio, "soul"))
        ctx = ToolContext(integration_config=lambda _i: {}, integration_ready=lambda _i: False,
                          allowed_domains=frozenset())
        with self.assertRaises(ToolFailed):
            _look_at_myself({"part": "body"}, ctx)


if __name__ == "__main__":
    unittest.main()
