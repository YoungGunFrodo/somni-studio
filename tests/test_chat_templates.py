"""Somni's own chat templates for model families whose template refuses what Somni sends (2026-12-03)."""
import unittest
from pathlib import Path

from somni_studio.engine.llama import TEMPLATES, chat_template_for


class ChatTemplateTest(unittest.TestCase):
    def test_qwen35_gets_somnis_template(self):
        for name in ("Qwen3.5-4B-Q8_0.gguf", "Qwen3.5-9B-Q4_K_M.gguf"):
            self.assertEqual(chat_template_for(Path("models") / name), TEMPLATES / "qwen3.5.jinja")

    def test_snapshot_folder_matches_by_repository_name(self):
        snap = Path("hub/models--Qwen--Qwen3.5-9B/snapshots/c2022362")
        self.assertEqual(chat_template_for(snap), TEMPLATES / "qwen3.5.jinja")
        self.assertIsNone(chat_template_for(Path("hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/abc")))

    def test_other_models_keep_their_own(self):
        for name in ("Qwen3-4B-Instruct-2507-Q8_0.gguf", "Qwen3-8B-Q8_0.gguf", "gemma-4-12B-it.gguf"):
            self.assertIsNone(chat_template_for(Path(name)))

    def test_template_allows_later_system_and_no_user(self):
        text = (TEMPLATES / "qwen3.5.jinja").read_text(encoding="utf-8")
        self.assertNotIn("System message must be at the beginning", text)
        self.assertNotIn("No user query found", text)


if __name__ == "__main__":
    unittest.main()
