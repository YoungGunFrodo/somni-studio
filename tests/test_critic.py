"""The critic (mind/critic.py), the situations (mind/situations.py) and the replay set (mind/replay.py)."""
import json
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path

from somni_studio.mind import critic, replay
from somni_studio.mind.critic import Proposal
from somni_studio.mind.journal import Event
from somni_studio.mind.situations import SITUATIONS, situation_of

from .test_mind_full import Case


def done(value) -> Future:
    f = Future()
    f.set_result(value)
    return f


class SituationTest(unittest.TestCase):
    def kind(self, text, kind="sense"):
        return situation_of("consider", {"events": [Event(kind, "pc.camera.cam", text, "tool")]}).name

    def test_each_moment_gets_its_own_question(self):
        self.assertEqual(self.kind("the user arrived at the camera, in a blue top (back after 40 minutes)"), "arrival")
        self.assertEqual(self.kind("a face not seen before is at the camera; kept as unnamed person 2"), "stranger")
        self.assertEqual(self.kind("unnamed person 2 is at the camera, with grey hair"), "stranger")
        self.assertEqual(self.kind("a cup came into view at the camera, with the user"), "scene")
        self.assertEqual(self.kind("the front door opened at night (a safety matter)"), "safety")
        self.assertEqual(self.kind("sleep 1: awaiting review", "sleep"), "system")
        self.assertEqual(self.kind("connected: 33 entities", "connection"), "device")
        self.assertEqual(self.kind("the camera misread cup (the user said so)", "corrected"), "correction")
        self.assertEqual(self.kind("what time is it", "request"), "conversation")
        self.assertEqual(situation_of("look-back", {}).name, "look-back")

    def test_live_moments_cannot_note_theories(self):
        for name in ("arrival", "scene", "stranger"):
            self.assertTrue(SITUATIONS[name].live)
            self.assertNotIn("note", SITUATIONS[name].kinds, name)
            self.assertNotIn("conclude", SITUATIONS[name].kinds, name)


class CriticTest(Case):
    def sense(self, text):
        return self.journal.add_event(Event("sense", "pc.camera.cam", text, "tool"))

    def judge(self, kind, text, cites, seen="", situation="scene"):
        return critic.review(self.mind, Proposal(kind, text, cites, situation, seen=seen, live=True,
                                                 sensed=self.mind._from_senses(cites)))

    def test_a_guess_about_what_the_camera_saw_is_held(self):
        e = self.sense("the user is smiling")
        v = self.judge("tell", "You're smiling; perhaps something good happened.", [f"E{e.id}"], seen=e.text)
        self.assertEqual((v.status, v.check), ("invalid", "guessing"))
        self.assertEqual(self.judge("tell", "Good to see you smiling, sir.", [f"E{e.id}"], seen=e.text).status, "kept")

    def test_a_thing_nobody_saw_is_held(self):
        e = self.sense("a cup came into view at the camera, with the user")
        seen = e.text
        self.assertEqual(self.judge("tell", "Enjoy the coffee, sir.", [f"E{e.id}"], seen).check, "unseen_things")
        self.assertEqual(self.judge("tell", "A phone in hand, I see.", [f"E{e.id}"], seen).check, "unseen_things")
        self.assertEqual(self.judge("tell", "A cup in hand, I see.", [f"E{e.id}"], seen).status, "kept")
        self.assertEqual(self.judge("tell", "The blue suits you.", [f"E{e.id}"], seen).check, "unseen_things")

    def test_a_habit_needs_a_memory(self):
        e = self.sense("the user arrived at the camera, in a blue top")
        seen = e.text + " office lights pink"
        v = self.judge("tell", "The lights are pink, just as you like.", [f"E{e.id}"], seen, "arrival")
        self.assertEqual(v.check, "habits")
        self.assertEqual(self.judge("tell", "The lights are pink, just as you like.", [f"E{e.id}", "M1"], seen,
                                    "arrival").status, "kept")

    def test_every_check_names_the_cases_or_reason_for_it(self):
        names = [c.name for c in critic.TABLE]
        self.assertEqual(len(names), len(set(names)))
        cases = {c["id"] for c in replay.load_cases()}
        for c in critic.TABLE:
            self.assertTrue(c.stops)
            for cid in c.cases:
                self.assertIn(cid, cases, f"{c.name} cites a replay case that does not exist")

    def test_holds_are_counted_by_check(self):
        e = self.sense("the user is smiling")
        self.reply(do="tell", text="You're smiling; perhaps something good happened.", cites=[f"E{e.id}"])
        self.mind.journal.add_event(Event("x", "", "", "system"))
        t, _ = self.mind.check(self.replies.pop(), {f"E{e.id}"}, "consider",
                               situation=SITUATIONS["scene"], seen=e.text)
        self.mind.journal.add_thought(t)
        self.assertEqual(critic.stats(self.journal)["guessing"], 1)


class ReplayTest(unittest.TestCase):
    def test_the_cases_load_and_play_through_a_sandbox(self):
        cases = replay.load_cases()
        self.assertGreaterEqual(len(cases), 40)
        ids = [c["id"] for c in cases]
        self.assertEqual(len(ids), len(set(ids)))
        greet = next(c for c in cases if c["id"] == "arrive-first")

        def think(messages, max_new, should_stop):
            self.assertIn("greet them as a person would", messages[0]["content"])
            cite = next(w for w in messages[1]["content"].split() if w.startswith("E") and w[1:].isdigit())
            return done(json.dumps({"do": "tell", "text": "Good afternoon, sir.", "cites": [cite]}))
        r = replay.run_case(greet, think)
        self.assertTrue(r.passed, r.failures)
        self.assertEqual(r.said, ["Good afternoon, sir."])

    def test_a_guess_fails_any_case(self):
        fails = replay.score({"expect": {"ok": ["say"]}}, "tell", ["You are probably tired."], "", "", [])
        self.assertTrue(any(f.startswith("guess") for f in fails))

    def test_results_are_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = replay.Runner(lambda m, n, s: done('{"do": "drop", "text": "x"}'), Path(tmp))
            runner.state = {"running": True, "results": [], "done": 0, "label": "test"}
            runner._run(replay.load_cases()[:2])
            saved = list(Path(tmp).glob("*.json"))
            self.assertEqual(len(saved), 1)
            self.assertEqual(json.loads(saved[0].read_text(encoding="utf-8"))["summary"]["total"], 2)


class WorkspaceTest(Case):
    def test_a_thought_sees_what_was_said_lately_and_how_it_went(self):
        from somni_studio.mind.books import QueueItem
        e = self.journal.add_event(Event("request", "", "im going hiking tomorrow", "user", attention=1.0))
        self.mind.queue.add(QueueItem("q1", "ask", "All set for the hike, sir?", [f"E{e.id}"], ["tool"],
                                      created=self.clock.t - 3600, said_at=self.clock.t - 3600, status="liked",
                                      expires=self.clock.t + 86400))
        prompt, _ = self.mind._workspace("consider", {"events": [e]})
        self.assertIn("What you said or asked lately", prompt)
        self.assertIn("All set for the hike, sir?</data> (60 min ago; they replied)", prompt)

    def test_a_goal_whose_next_step_was_already_said_waits_on_the_user(self):
        from somni_studio.mind.books import QueueItem
        e = self.journal.add_event(Event("request", "", "what is your name", "user", attention=0.1))
        g = self.mind.goals.create("Clarify how the user likes to be addressed", "care", [f"E{e.id}"], ["user"], 0.5)
        self.mind.queue.add(QueueItem("q1", "tell", "I address you as sir; tell me if you prefer another name.",
                                      [f"E{e.id}"], ["tool"], goal_id=g.id, created=self.clock.t - 7200,
                                      said_at=self.clock.t - 7200, status="liked", expires=self.clock.t + 86400))
        self.reply(do="tell", text="I address you as sir; do tell me if you prefer another name.", cites=["G1"])
        t = self.mind._one("work", {"goal": self.mind.goals.get(g.id)})
        self.assertEqual(t.status, "repeat")
        self.assertEqual(self.mind.goals.get(g.id).status, "parked")


class SecondTryTest(Case):
    def test_a_grounding_slip_gets_one_more_try_and_the_journal_keeps_it(self):
        e = self.journal.add_event(Event("sense", "pc.camera.cam", "a dog came into view at the camera, with the user",
                                         "tool", attention=0.9))
        self.reply(do="tell", text="A dog, sir; perhaps it wants a walk.", cites=[f"E{e.id}"])
        self.reply(do="tell", text="A dog has joined you, sir.", cites=[f"E{e.id}"])
        t = self.mind._one("consider", {"events": [e]})
        self.assertEqual((t.status, t.text), ("kept", "A dog has joined you, sir."))
        self.assertIn("second try, after critic/guessing", t.reason)
        self.assertEqual(critic.stats(self.journal)["guessing corrected"], 1)

    def test_an_act_without_its_request_gets_one_more_try_saying_what_it_needs(self):
        e = self.journal.add_event(Event("request", "", "turn the office lights on at five", "user", attention=0.9))
        g = self.mind.goals.create("Turn the office lights on at five", "care", [f"E{e.id}"], ["user"], 0.5)
        self.reply(do="act", text="I will turn the office lights on.", cites=["G1"])
        self.reply(do="act", text="I will turn the office lights on.", request="turn on the office lights",
                   cites=["G1"])
        t = self.mind._one("work", {"goal": self.mind.goals.get(g.id)})
        self.assertEqual((t.status, t.intent), ("kept", "act"), t.reason)
        self.assertIn("second try, after no request to run", t.reason)
        self.assertIn('"request" written as the user would ask it', self.prompt[-1]["content"])


class AlreadyKnownTest(unittest.TestCase):
    def test_a_question_a_memory_answers_is_held(self):
        from types import SimpleNamespace

        from somni_studio.mind.critic import Proposal, already_known
        memories = [("user/favourite-food", "The user's favourite food is green curry.")]
        mind = SimpleNamespace(_recall=lambda text: memories)
        ask = Proposal("ask", "What is your favourite food, sir?", [])
        self.assertIn("user/favourite-food", already_known(mind, ask))
        other = Proposal("ask", "Would you like me to dim the lights for the film?", [])
        self.assertEqual(already_known(mind, other), "")
        tell = Proposal("tell", "Your favourite food place opens at six.", [])
        self.assertEqual(already_known(mind, tell), "", "only questions")


class DaydreamTest(Case):
    def test_daydream_thinks_without_waiting_for_quiet_and_stops(self):
        self.mind._last_user = self.clock.t                 # the user was just active
        self.assertTrue(self.mind.why_not().startswith("waiting: you were active"))
        self.mind.daydream(600)
        self.assertEqual(self.mind.why_not(), "")
        self.busy = "waiting: answering you"                # it still steps aside for the user and games
        self.assertEqual(self.mind.why_not(), "waiting: answering you")
        self.busy = ""
        self.mind.daydream(0)
        self.assertTrue(self.mind.why_not().startswith("waiting: you were active"))

    def test_daydream_ends_by_itself(self):
        self.mind._last_user = self.clock.t
        self.mind.daydream(60)
        self.clock.t += 61
        self.assertEqual(self.mind.daydreaming(), 0)


class NoEmptyThoughtsTest(Case):
    def test_a_thought_the_model_could_not_think_is_not_journalled(self):
        e = self.journal.add_event(Event("sense", "senses.devices", "I lost my microphone", "tool", attention=0.9))
        self.mind._think = lambda messages, max_tokens, stop: done(None)
        t = self.mind._one("consider", {"events": [e]})
        self.assertEqual(t.status, "stopped")
        self.assertEqual(self.journal.thoughts(10, "stopped"), [])


class SameGoalTest(Case):
    """A goal it already has in other words is held (2026-12-05: five camera goals filled the agenda)."""

    def test_the_same_aim_in_other_words_is_held_and_a_new_aim_is_not(self):
        from unittest import mock
        have = self.mind.goals.create("I will check the system logs to see why the camera fails.", "competence",
                                      [], ["self"], 0.5)
        same = "I will scan the error messages to find what breaks the webcam."
        new = "Build a small video game in my own folder."
        vec = {have.text: [1.0, 0.0], same: [0.9, 0.436], new: [0.5, 0.866]}     # cosines 0.90 and 0.50
        with mock.patch.object(critic, "_meaning", lambda texts: [vec[t] for t in texts]):
            self.assertIn(have.id, critic.same_goal(self.mind, Proposal("goal", same, [], "form")))
            self.assertEqual(critic.same_goal(self.mind, Proposal("goal", new, [], "form")), "")

    def test_without_the_embedder_the_word_check_still_runs(self):
        from unittest import mock
        have = self.mind.goals.create("Fix the camera and the microphone.", "care", [], ["self"], 0.5)
        with mock.patch.object(critic, "_meaning", lambda texts: None):
            self.assertIn(have.id, critic.same_goal(self.mind, Proposal("goal", "fix the camera and microphone",
                                                                        [], "form")))
            self.assertEqual(critic.same_goal(self.mind, Proposal("goal", "Learn to draw", [], "form")), "")


class FreeTimeAwayTest(Case):
    """Away from the PC, it has free time as in a daydream (the user, 2026-12-06: keep thinking until I get back)."""

    def test_away_is_free_time_and_at_the_pc_is_not(self):
        import dataclasses

        from somni_studio.mind.presence import Moment
        moment = {"m": Moment(idle_s=30)}
        self.mind.env = dataclasses.replace(self.mind.env, moment=lambda: moment["m"])
        self.assertFalse(self.mind.free_time())
        moment["m"] = Moment(idle_s=3600)
        self.assertTrue(self.mind.free_time())
        base = self.mind._settings()
        self.mind._settings = lambda: dataclasses.replace(base, free_time_when_away=False)
        self.assertFalse(self.mind.free_time())
        self.mind.daydream(60)
        self.assertTrue(self.mind.free_time())


class DaydreamLookBackTest(Case):
    def test_a_daydream_does_not_look_back_every_tick(self):
        from somni_studio.mind.journal import Event
        for i in range(4):
            self.journal.add_event(Event("request", "chat", f"something happened {i}", "user"))
        self.mind.daydream(600)
        self.mind._last_lookback = self.clock.t                 # it just looked back
        focus = self.mind._focus(True)
        self.assertNotEqual(focus and focus[0], "look-back")
        self.clock.t += 901
        focus = self.mind._focus(True)
        self.assertEqual(focus and focus[0] in ("look-back", "consider"), True)


class DaydreamUntilStoppedTest(unittest.TestCase):
    """The user, 2026-12-06: "dont make daydreaming automatically stop after 30 minutes"."""

    def test_runs_until_stopped(self):
        from somni_studio.api.routes.mind import _daydream_wire
        from somni_studio.mind.loop import DAYDREAM_S
        self.assertEqual(DAYDREAM_S, float("inf"))
        self.assertEqual(_daydream_wire(float("inf")), {"daydream_on": True, "daydream_s": None})
        self.assertEqual(_daydream_wire(0.0), {"daydream_on": False, "daydream_s": 0})
        self.assertEqual(_daydream_wire(90.4), {"daydream_on": True, "daydream_s": 90})
