"""workspace W4: the stage leads the mind, working memory as background, trains of thought, go / no-go before speaking."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from somni_studio.mind.journal import Event, Journal
from somni_studio.workspace.affect import Affect
from somni_studio.workspace.centers import EventsCenter
from somni_studio.workspace.core import Workspace
from somni_studio.workspace.reactions import Reactions
from somni_studio.workspace.tallies import Tallies
from somni_studio.workspace.thinking import MAX_LINKS, Thinking


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


class ThinkingTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.clock = Clock()
        self.journal = Journal(Path(self.dir.name) / "j.db", clock=self.clock)
        self.events = EventsCenter(Tallies(None, clock=self.clock))
        self.journal.listeners.append(self.events.on_event)
        self.ws = Workspace([self.events], clock=self.clock)
        self.affect = Affect(None, clock=self.clock)
        self.reactions = Reactions(self.affect, None, clock=self.clock, learning_rate=lambda: 1.0)
        self.dials = {"patience": 0.5}
        self.chance = {"value": 0.8}
        self.t = Thinking(self.ws, self.journal, self.reactions, lambda: self.dials,
                          chance=lambda key, kind: self.chance["value"], clock=self.clock)

    def tearDown(self):
        self.journal.close()
        self.dir.cleanup()

    def test_the_stage_says_what_to_consider(self):
        e = self.journal.add_event(Event("connection", "home_assistant", "error: not answering", "system",
                                         failure=True, attention=0.8))
        self.ws.tick()
        self.assertEqual(self.t.stage(), [e.id])

    def test_working_memory_is_background(self):
        self.journal.add_event(Event("tool", "weather", "rain at 5 pm", "tool", attention=0.5))
        self.ws.tick()
        self.clock.t += 600
        self.journal.add_event(Event("connection", "ha", "error: down", "system", failure=True, attention=0.9))
        self.ws.tick()
        aware = self.t.aware()
        self.assertTrue(any("rain at 5 pm" in a for a in aware))
        self.assertFalse(any("error: down" in a for a in aware))          # the focus itself is not background

    def test_a_train_of_thought_continues_then_ends(self):
        focus = "consider"
        followed = []
        parent_event = self.journal.add_event(Event("tool", "x", "y", "tool", attention=0.6))
        f = f"event:{parent_event.id}"
        for i in range(MAX_LINKS + 2):
            thought = SimpleNamespace(status="kept", text=f"note {i}", reason="", intent="note", focus=f)
            before = len(self.journal.recent_events(limit=100))
            self.t.on_thought(thought, focus)
            after = self.journal.recent_events(limit=100)
            if len(after) > before:
                new = after[0]
                followed.append(new)
                f = f"event:{new.id}"
        self.assertEqual(len(followed), MAX_LINKS - 1)
        self.assertTrue(all(e.kind == "thought" and e.provenance == "self" for e in followed))
        self.assertEqual(self.t.snapshot()[0]["kind"], "chain-end")

    def test_dropped_thoughts_are_crossed_out_in_the_stream(self):
        self.t.on_thought(SimpleNamespace(status="repeat", text="", reason="said before", intent=""), "consider")
        self.assertTrue(self.t.snapshot()[0]["crossed"])

    def test_gate_holds_a_remark_after_a_bad_similar_moment(self):
        item = SimpleNamespace(kind="tell", value=0.3, text="Your package arrived, sir.")
        self.assertEqual(self.t.gate("gaming|evening", item), "")            # 0.8 x 0.8 = 0.64 >= 0.5
        self.reactions.acted("q1", "remark:tell", 0.6, "gaming|evening", text="The news is in.")
        self.reactions.from_words("not now, shut up")
        why = self.t.gate("gaming|evening", item)
        self.assertIn("similar moments", why)
        self.assertEqual(self.t.gate("using the PC|evening", item), "")      # another kind of moment is unaffected
        self.assertEqual(self.t.snapshot()[0]["kind"], "held")

    def test_more_patience_holds_more(self):
        item = SimpleNamespace(kind="tell", value=0.3, text="x")
        self.dials["patience"] = 0.9
        self.assertTrue(self.t.gate("using the PC|evening", item))


class MindHooksTest(unittest.TestCase):
    """The mind with the workspace's hooks: the stage leads, the background is in the prompt, thoughts are reported."""

    def setUp(self):
        import threading
        from concurrent.futures import Future

        from somni_studio.mind.loop import Mind
        from somni_studio.settings import MindSettings
        self.dir = tempfile.TemporaryDirectory()
        self.clock = Clock()
        self.journal = Journal(Path(self.dir.name) / "mind" / "journal.db", clock=self.clock)
        self.prompts = []

        def think(messages, max_tokens, should_stop):
            self.prompts.append(messages[-1]["content"])
            f = Future()
            f.set_result('{"drop": "nothing"}')
            return f
        self.mind = Mind(self.journal, think, lambda: MindSettings(enabled=True, idle_before_s=60), lambda: "",
                         recall=lambda text: [], clock=self.clock)
        self.mind._thread = threading.current_thread()

    def tearDown(self):
        self.journal.close()
        self.dir.cleanup()

    def test_stage_leads_and_background_is_shown(self):
        weak = self.journal.add_event(Event("tool", "weather", "drizzle later", "tool", attention=0.01))
        seen = []
        self.mind.env.stage = lambda: [weak.id]
        self.mind.env.aware = lambda: ["the user seemed busy this morning"]
        self.mind.env.on_thought = lambda t, f: seen.append((t.status, f))
        self.clock.t += 600
        self.mind.tick(force=True)
        self.assertTrue(self.prompts, "a thought about the staged event, though its attention alone is too low")
        self.assertIn("drizzle later", self.prompts[0])
        self.assertIn("the user seemed busy this morning", self.prompts[0])
        self.assertEqual(seen[0][1], "consider")


if __name__ == "__main__":
    unittest.main()
