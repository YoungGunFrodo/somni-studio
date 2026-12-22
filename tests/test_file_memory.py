"""Saving a file leaves one memory that points to it (tools/workspace._remember_file)."""
import tempfile
import unittest
from pathlib import Path

from somni_studio.tools import workspace
from somni_studio.tools.base import ToolContext


def ctx_for(root: Path, saved: list):
    def remember(fact, about="", replaces=""):
        saved.append((fact, about, replaces))
        return f"note/{len(saved)}"
    return ToolContext(integration_config=lambda *_: {}, integration_ready=lambda *_: True,
                       allowed_domains=frozenset(), workspace=root, tools_dir=root, remember=remember)


class FileMemoryTest(unittest.TestCase):
    def test_one_memory_per_file_replaced_on_change(self):
        with tempfile.TemporaryDirectory() as d:
            saved = []
            ctx = ctx_for(Path(d), saved)
            out = workspace._file_write({"path": "trips/cornwall.md", "text": "# Cottage wifi\nseagull42\n"}, ctx)
            self.assertEqual(out["remembered"], "note/1")
            self.assertIn("trips/cornwall.md", saved[0][0])
            self.assertIn("Cottage wifi", saved[0][0])
            self.assertNotIn("seagull42", saved[0][0])          # a pointer, not the contents
            workspace._file_write({"path": "trips/cornwall.md", "text": "Gull's Rest\n"}, ctx)
            self.assertEqual(saved[1][2], "note/1")             # replaces the first memory
            listed = workspace._file_list({}, ctx)["items"]
            self.assertEqual([x["path"] for x in listed], ["trips"])   # the index stays hidden

    def test_no_mind_no_memory(self):
        with tempfile.TemporaryDirectory() as d:
            ctx = ToolContext(integration_config=lambda *_: {}, integration_ready=lambda *_: True,
                              allowed_domains=frozenset(), workspace=Path(d), tools_dir=Path(d))
            out = workspace._file_write({"path": "a.md", "text": "x"}, ctx)
            self.assertNotIn("remembered", out)


if __name__ == "__main__":
    unittest.main()
