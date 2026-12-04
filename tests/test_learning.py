"""Learning during the day: conversations as episodes, memories made right away, profile recall."""
import sqlite3
import unittest

from somni_studio.engine.conversation import GAP_S, Conversation, with_history
from somni_studio.engine.learning import Fact, is_question
from somni_studio.engine.providers import _RecallingProvider
from somni_studio.engine.recall import open_read_only_store, recording_orchestrator
from somni_studio.somni.store_reader import StoreReader
from somni_studio.tools.catalog import CallRecord

from .helpers import HomeTestCase


class RulesTest(unittest.TestCase):
    def test_a_question(self):
        self.assertTrue(is_question("whats my name"))


class FakeStore:
    def __init__(self):
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE TABLE episodes (id INTEGER PRIMARY KEY, transcript TEXT, formed INTEGER DEFAULT 0)")

    def log_episode(self, kind, transcript, outcome="unknown", day=0):
        import json
        return self.db.execute("INSERT INTO episodes(transcript) VALUES (?)", (json.dumps(transcript),)).lastrowid


def exchange(q, a):
    return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]


class ConversationTest(unittest.TestCase):
    def test_one_episode_per_conversation(self):
        store, conv = FakeStore(), Conversation()
        first = conv.log(store, exchange("whats my name", "I'm not sure."), 1)
        self.assertEqual(conv.log(store, exchange("you can call me sir", "Okay, sir."), 1), first)
        self.assertEqual(len(conv.turns), 4)
        self.assertEqual([m["content"] for m in conv.history()][-2:], ["you can call me sir", "Okay, sir."])
        store.db.execute("UPDATE episodes SET formed = 1")          # a sleep formed it
        self.assertNotEqual(conv.log(store, exchange("hi", "hello"), 1), first)
        conv.last_at -= GAP_S + 1                                    # a long pause
        self.assertEqual(conv.history(), [])
        self.assertNotEqual(conv.log(store, exchange("again", "yes"), 1), first + 1)

    def test_history_goes_between_system_and_question(self):
        msgs = with_history([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
                            exchange("a", "b"))
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant", "user"])


class Student:
    def answer(self, question, context=None):
        from sleepai.models.base import Answer
        return Answer("I'm not sure.", "i'm not sure", 1.0)


class Provider(_RecallingProvider):
    name = "test"
    reply = "NONE"

    def _make_student(self):
        return Student()

    def _tool_backend(self):
        provider = self

        class Backend:
            def complete(self, messages, max_new):
                provider.prompts.append(messages)
                return provider.reply
        return Backend()


class LearningTest(HomeTestCase):
    def setUp(self):
        super().setUp()
        self.provider = Provider(self.settings)
        self.provider.prompts = []
        self.provider.load()
        self.events = []

    def tearDown(self):
        self.provider.close()
        super().tearDown()

    def emit(self, kind, **payload):
        self.events.append((kind, payload))

    def test_a_fact_the_model_saves_is_recalled(self):
        """The model saves what it is told with memory_remember (the provider's _remember); no word list decides
        first (2026-11-26)."""
        key = self.provider._remember("The user wants to be called Sir.", about="preferred name")
        memory = self.provider.store.active_by_key("user/preferred-name")
        self.assertEqual((memory.id, memory.strength), (key, "user-confirmed"))
        recalled = self.provider._orchestrator.recall("whats my name")
        self.assertIn("user/preferred-name", [m.key for m in recalled], "no shared word, still recalled")
        self.assertIn("profile", {i.source for i in self.provider._orchestrator.last_recall})

    def test_a_newer_fact_on_the_same_thing_replaces_the_old_one(self):
        self.provider._remember("The user wants to be called Sir.", about="preferred name")
        self.provider._remember("The user wants to be called Bob.", about="preferred name")
        self.assertEqual(self.provider.store.active_by_key("user/preferred-name").summary,
                         "The user wants to be called Bob.")

    def test_a_correction_replaces_the_memory_it_names(self):
        """"You do have face recognition": the corrected memory is replaced, under its own key, not joined by a
        second one that contradicts it."""
        self.provider._save_fact(Fact("senses", "Somni cannot recognise faces."), place=("somni/senses", ["somni"]))
        self.provider._remember("Somni can recognise faces with the camera.", replaces="somni/senses")
        memory = self.provider.store.active_by_key("somni/senses")
        self.assertEqual((memory.summary, memory.tags), ("Somni can recognise faces with the camera.", ["somni"]))
        self.provider._remember("The user's sister is called Ana.", replaces="user/no-such-key")
        self.assertIsNotNone(self.provider.store.active_by_key("user/sister-is-called-ana"),
                             "an unknown key: saved as a new fact")

    def test_a_new_home_replaces_the_guessed_one(self):
        self.provider._learn_place("Portland, Oregon")
        self.provider._remember("The user lives in Austin, Texas.", about="where they live")
        home = self.provider.store.active_by_key("user/home")
        self.assertEqual((home.summary, home.strength), ("The user lives in Austin, Texas.", "user-confirmed"))

    def test_nothing_is_saved_before_the_model_decides(self):
        self.provider.reply = "preferred name | The user likes rain."
        for q in ("you can call me sir", "Write me a poem about rain"):
            self.provider.ask(q, self.emit)
        self.assertEqual(self.provider.prompts, [], "no word list asked a model to write a fact")
        self.assertIsNone(self.provider.store.active_by_key("user/preferred-name"))

    def test_looked_up_answers_are_kept_as_inferred(self):
        calls = [CallRecord("web_search", {"query": "eiffel"}, True, {"results": []})]
        self.provider.conversation.episode = None
        made = self.provider._learn_from_lookup("How tall is the Eiffel Tower?", calls,
                                                "The Eiffel Tower is 330 metres tall. It was built in 1889. More.")
        self.assertEqual(len(made), 1)
        memory = self.provider.store.active_by_key("learned/how-tall-is-the-eiffel-tower")
        self.assertEqual(memory.strength, "inferred", "not trained in at night until confirmed")
        self.assertEqual(memory.summary, "The Eiffel Tower is 330 metres tall. It was built in 1889.")

    def test_the_conversation_is_one_episode_and_history_reads_it(self):
        for q in ("hi", "whats my name", "ok"):
            self.provider.ask(q, self.emit)
        self.provider.close()
        rows = StoreReader(self.home / "memory.db").conversations()
        self.assertEqual([r["question"] for r in rows], ["hi", "whats my name", "ok"])
        self.assertEqual(len({r["episode_id"] for r in rows}), 1)
        self.provider.load()

    def test_profile_recall_on_a_read_only_store(self):
        self.provider._save_fact(Fact("sister", "The user's sister is called Ana."))
        store = open_read_only_store(self.home / "memory.db")
        try:
            orch = recording_orchestrator(store, None, use_tags=False, on_recall=lambda items: None)
            self.assertIn("user/sister", [m.key for m in orch.recall("trains")])
        finally:
            store.db.close()


if __name__ == "__main__":
    unittest.main()
