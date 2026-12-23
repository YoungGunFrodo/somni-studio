"""Near-repeat calls are not run again, a loop of them ends the turn, and long chains of real steps are left alone."""
import unittest
from unittest import mock

from somni_studio.engine import agent as agent_module
from somni_studio.engine.agent import Step, ToolAgent, nearly_same
from somni_studio.tools.catalog import BY_NAME, CallRecord
from tests.test_goals import Scripted, context

LOOP = ["Somni is checking the clicker_game.html file to fix the button issue.",      # 2026-12-23, word for word
        "Somni is looking at the clicker_game.html file to find the button issue.",
        "Somni is examining the clicker_game.html file contents.",
        "Somni is about to check the clicker_game.html file with computer_info.",
        "Somni is checking the clicker_game.html file now."]


def remember(fact):
    return Step(calls=[{"name": "memory_remember", "arguments": {"fact": fact}}])


def run(question, backend, names):
    ran = []

    def tool(name, args, _ctx):
        ran.append((name, args))
        return CallRecord(name, args, True, {"done": True})
    with mock.patch.object(agent_module, "run_tool", side_effect=tool):
        result = ToolAgent(backend, context(question), mock.Mock(), max_rounds=3).run(
            question, [], [BY_NAME[n] for n in names])
    return result, ran


class NearlySameTest(unittest.TestCase):
    def test_reworded_text_is_the_same(self):
        for later in LOOP[1:]:
            self.assertTrue(any(nearly_same("memory_remember", {"fact": later}, "memory_remember", {"fact": e})
                                for e in LOOP[:LOOP.index(later)]), later)

    def test_different_facts_and_different_clicks_are_not(self):
        self.assertFalse(nearly_same("memory_remember", {"fact": "Somni has file_write and used it."},
                                     "memory_remember", {"fact": "The clicker game's button doesn't work."}))
        a = {"path": "g.html", "steps": [{"click": [100, 300]}]}
        b = {"path": "g.html", "steps": [{"click": [512, 400]}]}
        self.assertFalse(nearly_same("play_my_page", a, "play_my_page", b))
        self.assertFalse(nearly_same("file_read", {"path": "a.html"}, "file_read", {"path": "b.html"}))


class GuardTest(unittest.TestCase):
    def test_the_loop_from_the_chat_stops(self):
        backend = Scripted([remember(f) for f in LOOP] + [Step(text="I couldn't open the file, sorry.")] * 3)
        result, ran = run("look at the clicker game and fix the button", backend, ("memory_remember", "file_read"))
        self.assertEqual(len(ran), 1, "the rewordings after the first were not run")
        self.assertTrue(any("nearly the same" in p for p in backend.prompts))
        self.assertEqual(len(result.calls), 4, "it stopped after three refused repeats instead of running out")

    def test_a_long_chain_of_real_steps_runs(self):
        chain = []
        for i in range(12):                             # read, change, read again: twelve times over
            chain += [Step(calls=[{"name": "file_read", "arguments": {"path": "game.html"}}]),
                      Step(calls=[{"name": "file_write", "arguments": {"path": "game.html", "text": f"v{i}"}}])]
        backend = Scripted(chain + [Step(text="Fixed the game.")])
        result, ran = run("fix my game", backend, ("file_read", "file_write"))
        self.assertEqual(len(ran), 24, "every step ran: 24 calls, more than the old limit of 8 rounds")
        self.assertEqual(result.text, "Fixed the game.")


if __name__ == "__main__":
    unittest.main()
