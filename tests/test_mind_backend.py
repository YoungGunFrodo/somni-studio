"""The mind thinks on the base model: its thought request sets every adapter to 0 (engine/providers.py
_think_backend), while tool turns keep the server's strengths (2026-12-01: mind replay k7 standing 46/55, none 50)."""
import io
import json
import unittest
from unittest import mock

from somni_studio.engine.agent import ServerBackend


class Captured:
    def __init__(self):
        self.bodies = []

    def __call__(self, req, timeout=None):
        self.bodies.append(json.loads(req.data))
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "{\"do\": \"drop\"}"}}]}).encode())


class MindBackendTest(unittest.TestCase):
    def provider(self, count):
        from somni_studio.engine.providers import LlamaProvider
        p = LlamaProvider.__new__(LlamaProvider)
        p.server, p.adapter_count = mock.Mock(url="http://127.0.0.1:1"), count
        p.settings = mock.Mock()
        p.settings.provider.max_new_tokens = 256
        p.settings.mind.adapters = False
        return p

    def test_a_thought_turns_every_adapter_off_for_its_request(self):
        sent = Captured()
        with mock.patch("urllib.request.urlopen", sent):
            self.provider(3)._think_backend().complete([{"role": "user", "content": "x"}], 50)
        self.assertEqual(sent.bodies[0]["lora"], [{"id": i, "scale": 0.0} for i in range(3)])

    def test_kept_on_when_asked_and_nothing_sent_without_adapters(self):
        sent = Captured()
        with mock.patch("urllib.request.urlopen", sent), \
                mock.patch.dict("os.environ", {"SOMNI_MIND_ADAPTERS": "1"}):
            self.provider(2)._think_backend().complete([{"role": "user", "content": "x"}], 50)
        with mock.patch("urllib.request.urlopen", sent):
            self.provider(0)._think_backend().complete([{"role": "user", "content": "x"}], 50)
            ServerBackend("http://127.0.0.1:1").complete([{"role": "user", "content": "x"}], 50)
        self.assertTrue(all("lora" not in b for b in sent.bodies), "the server's own strengths")

    def test_the_setting_keeps_them_on_and_the_environment_wins(self):
        sent = Captured()
        on = self.provider(2)
        on.settings.mind.adapters = True
        with mock.patch("urllib.request.urlopen", sent):
            on._think_backend().complete([{"role": "user", "content": "x"}], 50)
            with mock.patch.dict("os.environ", {"SOMNI_MIND_ADAPTERS": "0"}):
                on._think_backend().complete([{"role": "user", "content": "x"}], 50)
        self.assertNotIn("lora", sent.bodies[0], "mind.adapters on: the server's own strengths")
        self.assertEqual(sent.bodies[1]["lora"], [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.0}])


if __name__ == "__main__":
    unittest.main()
