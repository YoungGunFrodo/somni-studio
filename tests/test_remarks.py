"""Somni's own remarks (2026-11-23, the user): said aloud like answers, part of the conversation so a typed
reply makes sense and counts as the answer, and what is fresh comes before what is old."""
import json
import unittest
from types import SimpleNamespace

from somni_studio.engine.conversation import Conversation
from somni_studio.mind.books import QueueItem
from tests.test_mind_full import Case


class Store:
    def __init__(self):
        self.logged = []

    def log_episode(self, kind, turns, outcome="unknown", day=0):
        self.logged.append(turns)
        return len(self.logged)


class ConversationTest(unittest.TestCase):
    def test_a_remark_starts_the_conversation_the_reply_belongs_to(self):
        c, store = Conversation(), Store()
        c.remark("Which lights did you mean?")
        self.assertEqual(c.history()[-1], {"role": "assistant", "content": "Which lights did you mean?"})
        c.log(store, [{"role": "user", "content": "the office ones"}, {"role": "assistant", "content": "Got it."}], 0)
        self.assertEqual([t["content"] for t in store.logged[0]],
                         ["Which lights did you mean?", "the office ones", "Got it."])


class SpokenTest(unittest.TestCase):
    def test_a_remark_is_shown_spoken_and_kept_in_the_conversation(self):
        from somni_studio.mind.service import publish_remark
        published, spoken = [], []
        conv = Conversation()
        session = SimpleNamespace(finish=lambda text: spoken.append(text))
        studio = SimpleNamespace(bus=SimpleNamespace(publish=lambda kind, **p: published.append(p)),
                                 engine=SimpleNamespace(_tool_env=SimpleNamespace(conversation=conv)),
                                 speech=SimpleNamespace(session=lambda rid: session if rid == "remark-q1" else None))
        publish_remark(studio, {"id": "q1", "text": "Is that you at the desk?"})
        self.assertEqual((published[0]["text"], spoken), ("Is that you at the desk?", ["Is that you at the desk?"]))
        self.assertEqual(conv.turns[-1]["content"], "Is that you at the desk?")


class TypedAnswerTest(Case):
    def said(self, item_id, memory_id=""):
        self.mind.queue.add(QueueItem(item_id, "ask", "Is that you at the desk?", ["E5"], ["tool"], memory_id=memory_id,
                                      created=self.clock.t, expires=self.clock.t + 86400, status="said",
                                      said_at=self.clock.t))

    def chat(self, text):
        from somni_studio.events import EventType
        self.mind._thread = object()                      # "started", so on_event listens
        self.mind.on_event(EventType.CHAT_START, {"question": text})
        self.mind.tick()                                  # read when the engine is free

    def test_typing_back_answers_the_question(self):
        self.said("a1")
        self.read_as(stop=False, answer="yes", who="me")
        self.chat("yes, that's me")
        self.assertEqual(self.mind.queue.get("a1").status, "answered")

    def test_yes_or_no_to_something_it_noticed_confirms_or_rejects_it(self):
        self.said("a2", memory_id="m42")
        self.read_as(stop=False, answer="no")
        self.chat("no, that's wrong")
        self.assertEqual(self.mind.queue.get("a2").status, "declined")
        self.assertEqual(self.confirmed[-1], ("m42", False))


class FreshTest(Case):
    def test_a_new_question_comes_before_an_old_one_of_the_same_value(self):
        q = self.mind.queue
        q.add(QueueItem("old", "ask", "Which lights did you mean?", ["E1"], ["user"], value=0.75,
                        created=self.clock.t - 12 * 3600, expires=self.clock.t + 86400))
        q.add(QueueItem("new", "ask", "Who is at the desk?", ["E2"], ["tool"], value=0.6,
                        created=self.clock.t, expires=self.clock.t + 86400))
        self.assertEqual([i.id for i in q.waiting()], ["new", "old"])


if __name__ == "__main__":
    unittest.main()


class LiveBrainTest(unittest.TestCase):
    """The brain view lights up while the mind thinks, as it does for an answer (the user, 2026-11-23)."""

    def test_a_thought_is_framed_and_watched(self):
        from somni_studio.engine.worker import EngineWorker
        events, watched = [], []
        bus = SimpleNamespace(publish=lambda kind, **p: events.append((kind.value, p.get("state"))))
        provider = SimpleNamespace(_tool_backend=lambda: SimpleNamespace(complete=lambda m, n, should_stop: "{}"),
                                   _before_answer=lambda emit: watched.append("begin"),
                                   _after_answer=lambda: watched.append("end"))
        w = EngineWorker.__new__(EngineWorker)
        w._bus, w._thoughts, w._pending = bus, 0, 0
        w._lock = __import__("threading").Lock()
        w._ensure_loaded = lambda: provider
        w._set = lambda *a, **k: None
        self.assertEqual(w._run_think([], 10, None), "{}")
        self.assertEqual(watched, ["begin", "end"])
        self.assertEqual([e for e in events if e[0] == "mind.thinking"], [("mind.thinking", "start"),
                                                                           ("mind.thinking", "end")])

    def test_the_minds_own_checks_are_shown_but_not_news(self):
        from somni_studio.events import EventType
        from somni_studio.mind import attention
        mine = {"by_mind": True, "name": "home_states", "ok": True}
        self.assertIsNone(attention.to_event(EventType.TOOL_RESULT, mine))
        self.assertIsNotNone(attention.to_event(EventType.TOOL_RESULT, {"name": "home_states", "ok": True,
                                                                         "summary": "6 devices"}))


class NamedByAnswerTest(Case):
    def ask_about(self, item_id="n1"):
        self.mind.queue.add(QueueItem(item_id, "ask", "I've noticed: unnamed person 1 (at the camera right now) is "
                                      "often at the PC. Is that right?", ["E5"], ["tool"], memory_id="m112",
                                      created=self.clock.t, expires=self.clock.t + 86400, status="said",
                                      said_at=self.clock.t))
        named = []
        self.mind.env.name_person = lambda label, name: named.append((label, name)) or "named"
        return named

    def chat(self, text):
        from somni_studio.events import EventType
        self.mind._thread = object()
        self.mind.on_event(EventType.CHAT_START, {"question": text})
        self.mind.tick()                                  # read when the engine is free

    def test_thats_me_names_the_user(self):
        named = self.ask_about()
        self.read_as(stop=False, answer="yes", who="me")
        self.chat("yeah that's me")
        self.assertEqual(named, [("unnamed person 1", "the user")])
        self.assertEqual(self.mind.queue.get("n1").status, "accepted", "and the observation is confirmed")

    def test_thats_sam_names_sam(self):
        named = self.ask_about("n2")
        self.read_as(stop=False, answer="no", who="Sam")
        self.chat("no, that's Sam, my friend")
        self.assertEqual(named, [("unnamed person 1", "Sam")])

    def test_a_plain_yes_names_nobody(self):
        named = self.ask_about("n3")
        self.read_as(stop=False, answer="yes", who="")
        self.chat("yes")
        self.assertEqual(named, [])


class HistoryTest(unittest.TestCase):
    def test_remark_turns_are_not_paired_as_answers(self):
        import sqlite3
        import tempfile
        from pathlib import Path

        from somni_studio.somni.store_reader import StoreReader
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "memory.db"
            con = sqlite3.connect(db)
            con.execute("CREATE TABLE episodes (id INTEGER PRIMARY KEY, created_at REAL, kind TEXT, transcript TEXT)")
            con.execute("INSERT INTO episodes VALUES (1, 5.0, 'conversation', ?)", (json.dumps([
                {"role": "assistant", "content": "Which lights?", "remark": True},
                {"role": "user", "content": "the office ones"}, {"role": "assistant", "content": "Got it."}]),))
            con.commit()
            con.close()
            msgs = StoreReader(db).conversations()
        self.assertEqual([(m["question"], m["answer"]) for m in msgs], [("the office ones", "Got it.")])


class ReplyNotFollowUpTest(unittest.TestCase):
    def test_after_somnis_question_the_reply_answers_it(self):
        c = Conversation()
        c.turns = [{"role": "user", "content": "turn them back on"}, {"role": "assistant", "content": "Done."}]
        c.last_at = __import__("time").time()
        self.assertFalse(c.answering_remark())
        c.remark("Is that you at the PC?")
        self.assertTrue(c.answering_remark())


class SameQuestionTest(Case):
    """Many questions in a row are fine; one question in many wordings is not (the user, 2026-11-23)."""

    def test_the_same_camera_question_in_other_words_is_held(self):
        from somni_studio.mind.journal import Event
        e1 = self.journal.add_event(Event("sense", "pc.camera.cam", "unnamed person 1 is at the camera", "tool"))
        e2 = self.journal.add_event(Event("sense", "pc.camera.cam", "movement seen by the camera", "tool"))
        self.mind.queue.add(QueueItem("t1", "ask", "Is unnamed person 1 often at the PC?", [f"E{e1.id}"], ["tool"],
                                      created=self.clock.t, expires=self.clock.t + 86400, status="answered",
                                      said_at=self.clock.t))
        other = json.dumps({"do": "ask", "text": "Have you been home recently, or is someone else near the computer?",
                            "cites": [f"E{e2.id}"]})
        t, _ = self.mind.check(other, {f"E{e2.id}"}, "reach-out")
        self.assertEqual(t.status, "repeat")
        self.assertIn("pc.camera.cam", t.reason)

    def test_different_questions_back_to_back_are_fine(self):
        q = self.mind.queue
        for i, text in enumerate(["Which lights did you mean last night?", "Shall I play the radio in the mornings?"]):
            q.add(QueueItem(f"s{i}", "ask", text, [f"E{i + 10}"], ["user"], value=0.6, created=self.clock.t,
                            expires=self.clock.t + 86400))
        self.assertIsNotNone(self.mind.deliver())
        self.clock.t += 60
        self.assertIsNotNone(self.mind.deliver(), "a minute later is fine for a different question")


class EchoTest(unittest.TestCase):
    def test_a_reply_that_repeats_the_remark_is_replaced(self):
        from somni_studio.engine.providers import _RecallingProvider
        p = _RecallingProvider.__new__(_RecallingProvider)
        c = Conversation()
        remark = "The PC camera has detected movement multiple times over the past few hours, including just now."
        c.remark(remark)
        p.tool_env, p._own_conversation = None, c
        p._tool_backend = lambda: type("B", (), {"complete": lambda self, m, n: "Good to hear from you, sir."})()
        self.assertEqual(p._not_an_echo(remark, "it was me"), "Good to hear from you, sir.")
        self.assertEqual(p._not_an_echo("Got it, that was you at the PC."), "Got it, that was you at the PC.")

    def test_an_earlier_remark_copied_back_is_caught_too(self):
        """2026-11-24: "Good afternoon." got an earlier remark back word for word, not the one it answered."""
        from somni_studio.engine.providers import _RecallingProvider
        p = _RecallingProvider.__new__(_RecallingProvider)
        c = Conversation()
        c.remark("Good afternoon. You're back, smiling, and carrying a cup.")
        c.remark("Good evening, sir. There you are. The black suits you.")
        p.tool_env, p._own_conversation = None, c
        p._tool_backend = lambda: type("B", (), {"complete": lambda self, m, n: "Good afternoon, sir."})()
        self.assertEqual(p._not_an_echo("Good afternoon. You're back, smiling, and carrying a cup.", "Good afternoon."),
                         "Good afternoon, sir.")


class ReadOnlyWhatWasSaidTest(Case):
    """The model reads the reply; code keeps it to the user's own words and the camera's own reports."""

    def test_a_name_the_user_never_said_names_nobody(self):
        from somni_studio.events import EventType
        self.mind.queue.add(QueueItem("x1", "ask", "Who is unnamed person 1?", ["E5"], ["tool"],
                                      created=self.clock.t, expires=self.clock.t + 86400, status="said",
                                      said_at=self.clock.t))
        named = []
        self.mind.env.name_person = lambda label, name: named.append((label, name)) or "named"
        self.read_as(stop=False, who="Alexander")
        self.mind.on_event(EventType.CHAT_START, {"question": "my brother"})
        self.mind.tick()
        self.assertEqual(named, [])

    def test_a_reply_waits_while_the_engine_is_busy(self):
        from somni_studio.events import EventType
        self.mind.queue.add(QueueItem("x2", "tell", "Welcome back, sir.", ["E5"], ["tool"], created=self.clock.t,
                                      expires=self.clock.t + 600, status="said", said_at=self.clock.t))
        self.mind.on_event(EventType.CHAT_START, {"question": "not now"})
        self.busy = "waiting: answering you"
        self.mind.tick()
        self.assertEqual(self.mind.queue.get("x2").status, "said", "not read while the answer is being written")
        self.busy = ""
        self.read_as(stop=True)
        self.mind.tick()
        self.assertEqual(self.mind.queue.get("x2").status, "disliked")


class FriendlyQuestionTest(Case):
    """The who-is-this question that does not name its person still names them from "its me" (14:14)."""

    def test_its_me_to_the_friendly_question_names_and_corrects(self):
        from somni_studio.events import EventType
        self.mind.queue.add(QueueItem("f1", "ask", "I don't believe we've had the pleasure. You at the desk, with the "
                                      "grey hair. May I ask who you are?", ["E5"], ["tool"], about="unnamed person 1",
                                      created=self.clock.t, expires=self.clock.t + 86400, status="said",
                                      said_at=self.clock.t))
        named, fixed = [], []
        self.mind.env.name_person = lambda label, name: named.append((label, name)) or "named"
        self.mind.env.correct_looks = lambda label, fixes: fixed.append((label, fixes))
        self.mind._thread = object()
        self.read_as(stop=False, who="me", looks={"hair": "black", "top": ""})
        self.mind.on_event(EventType.CHAT_START, {"question": "its me, im your main user and creator. also my hair is "
                                                              "black"})
        self.mind.tick()
        self.assertEqual(named, [("unnamed person 1", "the user")])
        self.assertEqual(fixed, [("unnamed person 1", {"hair": "black"})])


class ReadTheResponseTest(Case):
    """No buttons: whether a remark was worth it is read from the reply (the user, 2026-11-23)."""

    def said(self, item_id, kind="tell"):
        self.mind.queue.add(QueueItem(item_id, kind, "Good afternoon, sir. Welcome back.", ["E5"], ["tool"],
                                      created=self.clock.t, expires=self.clock.t + 600, status="said",
                                      said_at=self.clock.t))

    def chat(self, text):
        from somni_studio.events import EventType
        self.mind._thread = object()
        self.mind.on_event(EventType.CHAT_START, {"question": text})
        self.mind.tick()                                  # read when the engine is free

    def test_a_reply_means_it_was_worth_saying(self):
        self.said("g1")
        self.read_as(stop=False)
        self.chat("thanks, good to be back")
        self.assertEqual(self.mind.queue.get("g1").status, "answered")

    def test_pushing_back_means_it_was_not(self):
        self.said("g2")
        self.read_as(stop=True)
        self.chat("not now")
        self.assertEqual(self.mind.queue.get("g2").status, "disliked")


class SightCorrectionTest(Case):
    def test_that_was_my_phone_marks_the_cup_as_misread(self):
        from somni_studio.events import EventType
        from somni_studio.mind.journal import Event
        e = self.journal.add_event(Event("sense", "pc.camera.cam", "a cup came into view at the camera, with the user",
                                         "tool"))
        self.mind.queue.add(QueueItem("c1", "tell", "Good afternoon, sir. I'm back online. A cup in hand, I see.",
                                      [f"E{e.id}"], ["tool"], created=self.clock.t, expires=self.clock.t + 600,
                                      status="said", said_at=self.clock.t))
        self.mind._thread = object()
        self.read_as(stop=False, misread="cup", actually="my phone")
        self.mind.on_event(EventType.CHAT_START, {"question": "no that was my phone in my hand"})
        self.mind.tick()
        self.assertIn("(misread: the user said it was phone)", self.journal.event(e.id).text)
        corrected = [x for x in self.journal.recent_events(limit=5) if x.kind == "corrected"]
        self.assertEqual(corrected[0].text, "the camera misread cup; it was phone (the user said so)")

    def test_a_happening_now_is_shown_as_now_without_old_sightings(self):
        from somni_studio.mind.journal import Event
        old = self.journal.add_event(Event("sense", "pc.camera.cam", "a suitcase came into view, with the user", "tool",
                                           ts=self.clock.t - 3600))
        now = self.journal.add_event(Event("sense", "pc.camera.cam", "the user arrived at the camera, with the user's"
                                           " cup", "tool"))
        prompt, shown = self.mind._workspace("consider", {"events": [now]})
        self.assertIn("This is happening NOW", prompt)
        self.assertNotIn(f"E{old.id}", shown, "an hour-old sighting is not beside it")


class ShortEchoTest(unittest.TestCase):
    def test_a_greeting_back_is_not_taken_for_an_echo(self):
        from somni_studio.engine.providers import _RecallingProvider
        p = _RecallingProvider.__new__(_RecallingProvider)
        c = Conversation()
        c.remark("Good afternoon, sir. I'm back online.")
        p.tool_env, p._own_conversation = None, c
        self.assertEqual(p._not_an_echo("Good afternoon, sir."), "Good afternoon, sir.")
