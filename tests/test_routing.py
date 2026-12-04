"""The router on llama.cpp: the night's adapters only for Somni's own answers (engine/providers.LlamaProvider)."""
import io
import json
import unittest
from unittest import mock

from somni_studio.engine import agent, providers


def reply(message: dict):
    return io.BytesIO(json.dumps({"choices": [{"message": message}]}).encode())


class RoutingTest(unittest.TestCase):
    def test_a_first_reply_without_a_tool_goes_to_somnis_own_answer(self):
        with mock.patch("urllib.request.urlopen", side_effect=lambda *a, **k: reply({"content": "Hello, sir."})):
            routed = agent.ServerBackend("http://x", own_answers=True)
            first = routed.step([], [], first=True)
            self.assertTrue(first.own and first.text == "Hello, sir.", "the draft goes to the goal check first")
            self.assertEqual(routed.step([], [], first=False).text, "Hello, sir.", "later replies stay in the turn")
            plain = agent.ServerBackend("http://x").step([], [], first=True)
            self.assertFalse(plain.own)
        call = {"tool_calls": [{"function": {"name": "weather", "arguments": "{}"}}]}
        with mock.patch("urllib.request.urlopen", return_value=reply(call)):
            self.assertEqual(agent.ServerBackend("http://x", own_answers=True).step([], [], True).calls[0]["name"],
                             "weather")

    def test_the_answer_request_names_its_adapters(self):
        sent = {}

        def urlopen(req, timeout=0):
            sent.update(json.loads(req.data))
            return reply({"content": "Sam."})
        with mock.patch("urllib.request.urlopen", side_effect=urlopen):
            text = providers.routed_chat("http://x", [{"role": "user", "content": "q"}], [{"id": 0, "scale": 1.0}])
        self.assertEqual(text, "Sam.")
        self.assertEqual(sent["lora"], [{"id": 0, "scale": 1.0}])


if __name__ == "__main__":
    unittest.main()
