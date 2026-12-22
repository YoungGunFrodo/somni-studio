"""The sleep's checks (2026-12-17): a 2+ h evaluation that was mostly the teacher thinking, for memories never checked."""
from __future__ import annotations

import json
import unittest
from unittest import mock

from sleepai.models import llm
from sleepai.sleep import evaluation


class ChatTest(unittest.TestCase):
    def test_asks_without_thinking(self):
        sent = {}

        class Resp:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()

        def fake(req, timeout=0):
            sent.update(json.loads(req.data))
            return Resp()

        with mock.patch.object(llm.urllib.request, "urlopen", fake):
            self.assertEqual(llm.chat("http://x", [{"role": "user", "content": "q"}]), "ok")
        self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": False})


class TeacherServerTest(unittest.TestCase):
    def test_server_has_no_thinking_budget(self):
        from pathlib import Path
        src = Path(evaluation.__file__).parents[1] / "models" / "teacher_server.py"
        self.assertIn('"--reasoning-budget", "0"', src.read_text(encoding="utf-8"))


class RetiredTest(unittest.TestCase):
    def test_no_probes_for_retired(self):
        src = __import__("inspect").getsource(evaluation.evaluate)
        self.assertIn('if m.status != "retired":', src)


if __name__ == "__main__":
    unittest.main()
