"""A short acknowledgement only when an answer has to use a tool first (the user: not for a hello)."""
import unittest
from types import SimpleNamespace

from somni_studio.events import EventType
from somni_studio.speech.service import ACK_ACTS, ACK_LOOKS, SpeechSession


class Service:
    acknowledging = True

    def __init__(self):
        self.said = []

    def enqueue(self, request_id, seq, sentence):
        self.said.append((seq, sentence))


class AckTest(unittest.TestCase):
    def test_a_tool_call_before_any_words_gets_one_acknowledgement(self):
        svc = Service()
        s = SpeechSession(svc, "r1")
        self.assertTrue(s.acknowledge(acts=True))
        self.assertFalse(s.acknowledge(acts=False), "once per answer")
        s.feed("The office lights are on. ")
        self.assertEqual(svc.said, [(0, ACK_ACTS), (1, "The office lights are on.")])

    def test_no_filler_once_the_answer_has_started(self):
        svc = Service()
        s = SpeechSession(svc, "r2")
        s.feed("Hello")
        self.assertFalse(s.acknowledge(acts=False))
        self.assertEqual(svc.said, [])

    def test_the_setting_turns_it_off(self):
        svc = Service()
        svc.acknowledging = False
        self.assertFalse(SpeechSession(svc, "r3").acknowledge(acts=False))

    def test_the_emitter_acknowledges_on_a_tool_call(self):
        from somni_studio.engine.worker import SpeakingEmitter
        calls = []
        session = SimpleNamespace(feed=lambda *a: None, acknowledge=lambda acts: calls.append(acts))
        bus = SimpleNamespace(publish=lambda *a, **k: None)
        emit = SpeakingEmitter(bus, "r4", session)
        emit(EventType.TOOL_CALL, call_id="c0", name="weather", arguments={})
        emit(EventType.TOOL_CALL, call_id="c1", name="home_control", arguments={})
        self.assertEqual(calls, [False, True])
        self.assertEqual(ACK_LOOKS, "One moment.")


if __name__ == "__main__":
    unittest.main()


class RealignTest(unittest.TestCase):
    def test_a_change_in_the_spoken_part_does_not_skip_the_rest(self):
        from somni_studio.speech.text import SentenceSplitter
        s = SentenceSplitter()
        out = s.feed("I'm here to help. I can manage your home devices and ")
        self.assertEqual(out, ["I'm here to help."])
        out += s.feed("I\u2019m here to help. I can manage your home devices and more. What first?", replace=True)
        out += s.finish("I\u2019m here to help. I can manage your home devices and more. What first?")
        self.assertEqual(out[1:], ["I can manage your home devices and more.", "What first?"])


class StrayTest(unittest.TestCase):
    def test_stray_characters_before_a_sentence_are_not_read(self):
        from somni_studio.speech.text import speakable
        self.assertEqual(speakable(".1Ah, I see."), "Ah, I see.")
        self.assertEqual(speakable("3 lights are on."), "3 lights are on.", "a real number stays")
