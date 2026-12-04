"""models/llm.py LLMTeacher formation options: a second look, styled training questions, memories per speaker
(added in Somni Studio's copy, 2026-12-02; were runtime patches there). All off by default."""
import unittest
from types import SimpleNamespace

from sleepai.models import llm
from sleepai.models.base import ProposedMemory


def mem(key, value, summary):
    return ProposedMemory(key=key, type="fact", summary=summary, value=value, strength="user-confirmed")


class Teacher(llm.LLMTeacher):
    """Formation passes are scripted; everything else is the real teacher's."""

    def __init__(self):
        super().__init__(url="test", model="test")
        self.prompts, self.seen = [], []

    def _form_once(self, episode, prompt):
        self.prompts.append(prompt)
        self.seen.append(episode.transcript[0]["content"])
        if "Second look" in prompt:
            return [mem("user/dog-name", "Rex", "x"), mem("sam/visit", "came by on Monday", "y")]
        return [mem("user/dog-name", "Rex", "The user's dog is named Rex.")]


class SecondLookTest(unittest.TestCase):
    def test_off_by_default_and_both_passes_kept_when_on(self):
        t = Teacher()
        ep = SimpleNamespace(day=739_000, transcript=[{"role": "user", "content": "x" * 80}])
        self.assertEqual(len(t.form_memories(ep)), 1)
        self.assertEqual(len(t.prompts), 1, "one pass unless switched on")
        t = Teacher()
        t.second_look = True
        out = t.form_memories(ep)
        self.assertEqual([m.key for m in out], ["user/dog-name", "sam/visit"], "union, the first pass wins")
        self.assertIn("This episode happened on", t.prompts[1])
        self.assertNotIn("Second look", llm.FORM_PROMPT, "the module's prompt is never changed")
        t.prompts.clear()
        t.form_memories(SimpleNamespace(day=0, transcript=[{"role": "user", "content": "hi"}]))
        self.assertEqual(len(t.prompts), 1, "a short chat gets one pass")


class StylesTest(unittest.TestCase):
    def test_the_pairs_prompt_asks_for_more_styles_when_on(self):
        t = Teacher()
        asked = []
        t._chat = lambda messages, **k: asked.append(messages[0]["content"]) or "[]"
        memory = SimpleNamespace(summary="The port is 8042.", value="8042", key="server/port")
        t.training_pairs(memory, 3)
        t.pair_styles = True
        t.training_pairs(memory, 3)
        self.assertNotIn("negation", asked[0])
        self.assertEqual(asked[1].count("negation"), 1)


class SpeakerTest(unittest.TestCase):
    def test_a_conversation_with_someone_else_is_about_them(self):
        t = Teacher()
        t.speaker_of = lambda episode: "Sam" if episode.id == 7 else None
        ep = SimpleNamespace(id=7, transcript=[{"role": "user", "content": "my dog is Rex"}])
        m = t.form_memories(ep)[0]
        self.assertTrue(t.seen[0].startswith("(Sam is speaking, not the usual user)"))
        self.assertEqual((m.key, m.summary), ("sam/dog-name", "Sam's dog is named Rex."))
        self.assertEqual(ep.transcript[0]["content"], "my dog is Rex", "the episode itself is unchanged")
        mine = t.form_memories(SimpleNamespace(id=8, transcript=[{"role": "user", "content": "my cat"}]))[0]
        self.assertEqual(mine.key, "user/dog-name", "the user's own conversation: untouched")


if __name__ == "__main__":
    unittest.main()
