"""Tool lookup modes (2026-12-13): words (default), meaning, map (every tool's name in the system prompt)."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from somni_studio.tools.base import ToolContext
from somni_studio.tools.catalog import BY_NAME, tool_map
from somni_studio.tools.lookup import ToolIndex, lookup_mode


class FakeEmbedder:
    available = True

    def embed(self, texts):
        # one dimension per tool family: enough to check ranking plumbing without the real model
        keys = ["file", "memory", "web", "home"]
        return [[1.0 if k in t.lower() else 0.0 for k in keys] for t in texts]


def ctx():
    d = Path(tempfile.mkdtemp())
    return ToolContext(integration_config=lambda _i: {}, integration_ready=lambda _i: False,
                       allowed_domains=frozenset(), workspace=d / "workspace", tools_dir=d / "tools")


class ModeTest(unittest.TestCase):
    def test_default_is_words(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SOMNI_TOOL_LOOKUP", None)
            self.assertEqual(lookup_mode(), "words")
        with mock.patch.dict(os.environ, {"SOMNI_TOOL_LOOKUP": "MAP"}):
            self.assertEqual(lookup_mode(), "map")
        with mock.patch.dict(os.environ, {"SOMNI_TOOL_LOOKUP": "nonsense"}):
            self.assertEqual(lookup_mode(), "words")

    def test_map_lists_tools_by_name(self):
        text = tool_map(ctx())
        self.assertIn("file_read", text)
        self.assertNotIn("find_tools,", text)
        self.assertLess(len(text), 2000)

    def test_find_tools_returns_named_tools_first_in_map_mode(self):
        c = ctx()
        c.tool_index = ToolIndex(embedder=FakeEmbedder())
        with mock.patch.dict(os.environ, {"SOMNI_TOOL_LOOKUP": "map"}):
            got = BY_NAME["find_tools"].run({"need": "file_read the plant diary"}, c)
        names = [t["name"] for t in got["tools"]]
        self.assertEqual(names[0], "file_read")

    def test_words_mode_unchanged(self):
        c = ctx()
        with mock.patch.dict(os.environ, {"SOMNI_TOOL_LOOKUP": "words"}):
            got = BY_NAME["find_tools"].run({"need": "check the weather tomorrow"}, c)
        self.assertTrue(got["tools"])
        self.assertFalse(c.tool_index.meaning if c.tool_index else False)


if __name__ == "__main__":
    unittest.main()
