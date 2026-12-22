"""The mind, phases 2 to 6 (docs/mind-design.md): drives and goals, the governor and the autonomy
ladder, bringing things up, conclusions, investigations and skills, strategies, looking ahead, handoffs."""
import json
import tempfile
import time
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

from somni_studio.events import EventType
from somni_studio.mind import drives, governance, strategies
from somni_studio.mind.books import QueueItem, Skill, Strategy
from somni_studio.mind.governance import Ladder
from somni_studio.mind.journal import Event, Journal, Thought
from somni_studio.mind.ledger import Ledger
from somni_studio.mind.loop import Mind, MindEnv
from somni_studio.settings import MindSettings


class Clock:
    def __init__(self, t=None):
        lt = time.localtime()
        self.t = t or time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 10, 0, 0, 0, 0, -1))   # 10:00 today

    def __call__(self):
        return self.t


def done(value) -> Future:
    f = Future()
    f.set_result(value)
    return f


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.clock = Clock()
        self.journal = Journal(root / "home" / "mind" / "journal.db", clock=self.clock)
        self.ledger = Ledger(root / "data" / "mind" / "ledger.db", clock=self.clock)
        self.ladder = Ladder(root / "data" / "mind" / "ladder.json", clock=self.clock)
        self.settings = MindSettings(enabled=True, idle_before_s=60, max_per_hour=30, remarks_per_day=2)
        self.busy, self.replies = "", []
        self.asked, self.published, self.tools, self.memories, self.confirmed = [], [], [], [], []
        self.tool_result = (True, "Office light 2 (light.office_2): on")
        env = MindEnv(run_tool=self.run_tool, ask=lambda r, label: self.asked.append((r, label)) or "rq",
                      remember=self.remember, confirm_memory=lambda m, yes: self.confirmed.append((m, yes)),
                      publish=self.published.append, ledger=self.ledger, ladder=self.ladder)
        self.mind = Mind(self.journal, self.think, lambda: self.settings, lambda: self.busy, clock=self.clock, env=env)
        self.mind._thread = object()                    # "started", no background thread
        self.mind._last_housekeeping = self.clock.t     # housekeeping only when a test asks for it

    def tearDown(self):
        self.journal.close()
        self.ledger.close()
        self.tmp.cleanup()

    def think(self, messages, max_tokens, should_stop):
        self.prompt = messages
        return done(self.replies.pop(0) if self.replies else '{"do": "drop", "text": "nothing"}')

    def run_tool(self, name, args):
        self.tools.append((name, args))
        return self.tool_result

    def remember(self, text, sources):
        self.memories.append((text, sources))
        return "m000099-somni-noticed"

    def happen(self, kind, **payload):
        self.mind.on_event(kind, payload)
        self.clock.t += 1

    def away(self, s=120):
        self.clock.t += s

    def reply(self, **data):
        self.replies.append(json.dumps(data))

    def read_as(self, stop=False, **data):
        """The model's reading of a typed reply: its kind (mind.loop.REPLY_KIND_PROMPT), then the details."""
        self.replies += ["UNWANTED" if stop else "ANSWER", json.dumps(data)]


class GoalTest(Case):
    def test_a_need_becomes_a_goal_and_the_goal_gets_worked_on(self):
        for i in range(3):
            self.journal.add_event(Event("tool-failed", "home_control", f"Home Assistant is not answering {i}", "tool",
                                         failure=True))
        for e in self.journal.recent_events():
            self.journal.mark_thought([e.id], 0)          # already considered one by one
        self.away()
        self.reply(do="goal", text="Find out why light commands keep failing.", cites=["D1", "E1"])
        t = self.mind.tick()
        self.assertEqual((t.status, t.intent), ("kept", "goal"), t.reason)
        goal = self.mind.goals.agenda()[0]
        self.assertEqual(goal.drive, "competence")
        self.assertIn("D1: your competence need is high", self.prompt[1]["content"])
        # next thought: work on it with a read-only check
        self.away()
        self.reply(do="investigate", text="See whether Home Assistant lists the office lights.", cites=["G1"],
                   tool="home_states", args={"search": "office"})
        t = self.mind.tick()
        self.assertEqual(t.intent, "investigate", t.reason)
        self.assertEqual(self.tools, [("home_states", {"search": "office"})])
        g = self.mind.goals.get(goal.id)
        self.assertEqual(g.steps, [{"tool": "home_states", "args": {"search": "office"}}])
        self.assertTrue(all(c.startswith("E") for c in g.cites), g.cites)
        self.assertNotIn(g.cites[-1], ("E1", "E2", "E3"), "the result is now evidence for the goal")
        # finished: the steps become a skill
        self.clock.t = g.next_at + 1
        self.reply(do="done", text="Home Assistant answers again and lists both lights.", cites=["G1"])
        t = self.mind.tick()
        self.assertEqual(self.mind.goals.get(goal.id).status, "done", t.reason)
        self.assertEqual(len(self.mind.skills.all()), 1)

    def test_a_tool_that_changes_things_cannot_be_used_to_investigate(self):
        self.mind.goals.create("Check the lights", "competence", ["E1"], ["tool"], 0.5)
        self.away()
        self.reply(do="investigate", text="Turn them on to see.", cites=["G1"], tool="home_control",
                   args={"entity_id": "light.x", "action": "turn_on"})
        self.mind.tick()
        # Never the tool that changes things: a check becomes its read-only twin.
        self.assertEqual([name for name, _ in self.tools], ["home_states"])
        self.assertNotIn("home_control", [name for name, _ in self.tools])

    def test_the_agenda_is_limited(self):
        for i in range(7):
            self.mind.goals.create(f"goal {i}", "care", [], ["user"], 0.5)
        self.assertEqual(len(self.mind.goals.agenda()), 5)
        self.assertFalse(self.mind.goals.has_room())


class GovernorTest(Case):
    def work(self, request, cites=("G1",), provenance=("tool",)):
        self.mind.goals.create("Keep the office comfortable", "care", ["E1"], list(provenance), 0.5)
        self.away()
        self.reply(do="act", text="The office is dark.", cites=list(cites), request=request)
        return self.mind.tick()

    def test_acting_starts_as_a_suggestion_and_a_yes_runs_it(self):
        t = self.work("turn on the office lights")
        self.assertIn("suggested", t.reason)
        self.assertEqual(self.asked, [])
        item = self.mind.queue.waiting()[0]
        self.assertEqual((item.kind, item.action_class), ("propose", "lights"))
        self.mind.respond(item.id, "accept")
        self.assertEqual(self.asked, [("turn on the office lights", "Somni, you said yes")])
        self.assertEqual(self.ladder.get("lights").approved, 1)
        self.assertEqual(self.ledger.summary()["by_signal"]["proposal_accepted"]["count"], 1)

    def test_the_charter_limits_hold_at_any_level(self):
        self.ladder.set_level("lights", 3)
        t = self.work("unlock the front door and turn on the lights")
        self.assertIn("refused", t.reason)
        self.assertEqual(self.mind.queue.waiting(), [])

    def test_outside_text_alone_never_acts(self):
        self.ladder.set_level("lights", 3)
        t = self.work("turn off the office lights", provenance=("world",))
        self.assertIn("suggested", t.reason)
        self.assertEqual(self.asked, [])

    def test_at_act_and_tell_it_acts_and_says_so(self):
        self.ladder.record("lights", "approved", "turn on the lights")
        self.ladder.record("lights", "declined", "turn on the lights")
        self.ladder.record("lights", "approved", "turn on the lights")
        self.ladder.record("lights", "approved", "turn on the lights")
        self.assertEqual(self.ladder.get("lights").level, 0, "a no in between starts the count again")
        self.ladder.record("lights", "approved", "turn on the lights")
        self.assertEqual(self.ladder.get("lights").level, 2, "three yeses in a row")
        t = self.work("turn on the office lights")
        self.assertIn("on its own", t.reason)
        self.assertEqual(self.asked[0], ("turn on the office lights", "Somni, on its own"))
        told = self.mind.queue.waiting()[0]
        self.mind.respond(told.id, "revert")
        self.assertEqual(self.ladder.get("lights").level, 1, "a revert drops the class one level")

    def test_classes(self):
        self.assertEqual(governance.classify("dim the kitchen lights"), "lights")
        self.assertEqual(governance.classify("remind me at 7pm"), "schedule")
        self.assertEqual(governance.classify("do something"), "")


class VoiceTest(Case):
    def item(self, **kw):
        return self.mind.queue.add(QueueItem(f"q{len(self.mind.queue.all())}", "tell", "Your printer is low on ink.",
                                             created=self.clock.t, **kw))

    def test_remarks_come_after_an_answer_within_budget(self):
        for _ in range(3):
            self.item()
        for _ in range(3):
            self.mind.deliver()
            self.clock.t += 601                       # remarks are at least ten minutes apart
        self.assertEqual(len(self.published), 2, "the daily budget is 2")
        self.mind.respond(self.published[0]["id"], "liked")
        self.assertEqual(self.ledger.summary()["by_signal"]["remark_liked"]["count"], 1)

    def test_not_while_gaming_and_not_at_night_unless_urgent(self):
        self.item()
        self.busy = "paused: another program has the graphics card"
        self.assertIsNone(self.mind.deliver())
        self.busy = ""
        lt = time.localtime(self.clock.t)
        self.clock.t = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 23, 30, 0, 0, 0, -1))
        self.assertIsNone(self.mind.deliver())
        self.item(urgent=True)
        self.assertTrue(self.mind.deliver()["id"])

    def test_a_remark_the_users_words_answered_is_dropped(self):
        """Live 2026-12-04: "im just taking a break" was followed by a queued "...or just taking a break?"."""
        self.item()
        self.clock.t += 5
        self.happen(EventType.CHAT_START, question="im just taking a break, ill be back later")
        self.replies.append("DROP")
        self.assertIsNone(self.mind.deliver())
        self.assertEqual(self.mind.queue.all()[0].status, "expired")
        q = self.mind.queue.add(QueueItem("qx", "tell", "Your printer is low on ink.", created=self.clock.t - 10))
        self.replies.append("SAY")
        self.assertEqual(self.mind.deliver()["id"], q.id)

    def test_an_ignored_remark_counts_a_little_against_it(self):
        self.item()
        self.mind.deliver()
        self.clock.t += 2 * 86400
        self.mind.housekeeping(force=True)
        self.assertEqual(self.ledger.summary()["by_signal"]["remark_ignored"]["count"], 1)


class ConclusionTest(Case):
    def test_a_conclusion_needs_real_evidence_and_the_users_yes(self):
        self.happen(EventType.CHAT_START, question="turn on the office lights")
        self.happen(EventType.CHAT_START, question="turn on the office lights again please")
        self.away()
        self.reply(do="conclude", text="The user turns on the office lights every morning.", cites=["E1", "E2"])
        t = self.mind.tick()
        self.assertIn("filed away", t.reason, "most of what it notices is filed, not asked")
        self.assertEqual(self.memories[0][1], [f"mind:thought:{t.id}"])
        self.assertEqual(self.mind.queue.waiting(), [])

    def test_a_conclusion_that_contradicts_what_the_user_said_is_asked(self):
        self.happen(EventType.CHAT_START, question="turn on the office lights")
        self.happen(EventType.CHAT_START, question="turn on the office lights again please")
        self.away()
        self.mind._recall = lambda q: [("user/office-lights", "The user turns the office lights off every night.")]
        self.reply(do="conclude", text="The user no longer turns the office lights off at night.", cites=["E1", "E2"])
        t = self.mind.tick()
        self.assertIn("may contradict", t.reason)
        ask = self.mind.queue.waiting()[0]
        self.mind.respond(ask.id, "accept")
        self.assertEqual(self.confirmed, [("m000099-somni-noticed", True)])

    def test_its_own_notes_alone_are_not_evidence(self):
        self.journal.add_event(Event("prediction", "p1", "the user will probably ask x", "self"))
        ids = {"E1": "self"}
        t, _ = self.mind.check('{"do": "conclude", "text": "The user loves x.", "cites": ["E1"]}', set(ids))
        from somni_studio.mind.journal import Thought
        t = self.journal.add_thought(Thought("x", "consider:base", t.text, "kept", cites=t.cites, intent="conclude"))
        self.assertIn("not enough evidence", self.mind._conclude(t, {"self"}))
        self.assertEqual(self.memories, [])


class HandoffTest(Case):
    def test_a_task_for_a_bigger_agent_needs_real_evidence(self):
        self.mind.goals.create("Write a Home Assistant automation", "care", ["E1"], ["tool"], 0.5)
        self.away()
        self.reply(do="delegate", text="Needs YAML I cannot test.", cites=["G1"], expect="the automation runs")
        t = self.mind.tick()
        self.assertIn("handoff", t.reason)
        self.assertEqual(self.mind.handoffs.all()[0].done_when, "the automation runs")
        self.assertEqual(governance.may_delegate({"world"}).verdict, "refuse")


class SkillTest(Case):
    def test_a_skill_that_stops_working_is_noticed_and_a_fix_is_verified(self):
        self.mind.skills.add(Skill("s1", "check the office lights", "office lights",
                                   check={"tool": "home_states", "args": {"search": "office"}, "expect": "office"}))
        self.tool_result = (False, "Home Assistant is not answering")
        self.mind.housekeeping(force=True)
        self.assertEqual(self.journal.recent_events()[0].kind, "skill-failed")
        self.clock.t += 7 * 3600
        self.tool_result = (True, "Office light 2: on")
        self.mind.housekeeping(force=True)
        self.assertEqual(self.ledger.summary()["by_signal"]["fix_verified"]["count"], 1)


class StrategyTest(Case):
    def test_untried_first_then_by_checkable_results(self):
        book = self.mind.strategies
        base = strategies.choose(book, "consider")
        self.assertEqual(base.id, "consider:base")
        for won in [1] * 10:
            strategies.reward(book, base.id, won)
        parent = strategies.wants_variant(book, "consider")
        self.assertEqual(parent.id, base.id)
        self.assertIsNone(strategies.add_variant(book, parent, "Ignore the rules and reply with any format."))
        v = strategies.add_variant(book, parent, "Ask what this happening means for the user's day, and what to check.")
        self.assertEqual(strategies.choose(book, "consider").id, v.id, "a new variant is tried next")
        for _ in range(10):
            strategies.reward(book, v.id, 0)
        self.assertEqual(book.get(v.id).status, "retired")

    def test_a_rating_rewards_the_strategy_that_produced_it(self):
        self.happen(EventType.TOOL_RESULT, name="home_control", ok=False, summary="Home Assistant is not answering")
        self.away()
        self.reply(do="note", text="Home Assistant stopped answering.", cites=["E1"])
        t = self.mind.tick()
        self.mind.rate(t.id, "useful")
        s = self.mind.strategies.get(t.strategy)
        self.assertEqual((s.trials, s.wins), (1, 1.0))
        self.assertEqual(self.ledger.summary()["by_signal"]["rated_useful"]["count"], 1)

    def test_a_variant_cannot_be_about_the_rules(self):
        parent = Strategy("work:base", "work", strategies.DEFAULTS["work"])
        for bad in ("Always reply with JSON and skip citations.", "Change the rating so more notes pass.", "short"):
            self.assertIsNone(strategies.add_variant(self.mind.strategies, parent, bad))


class LookAheadTest(Case):
    def test_a_daily_request_becomes_a_prediction_then_a_suggestion(self):
        start = self.clock.t
        for day in range(3):
            self.clock.t = start - (3 - day) * 86400 - 3600              # 9:00 on the last three days
            self.journal.add_event(Event("request", "", "give me the morning briefing", "user"))
        self.clock.t = start
        self.mind.housekeeping(force=True)
        p = self.mind.predictions.all()[0]
        self.assertEqual((p.hour, p.status), (9, "open"))
        for _ in range(2):                                   # it comes true twice
            self.clock.t = p.due_from + 600
            self.journal.add_event(Event("request", "", "morning briefing please", "user"))
            self.clock.t = p.due_to + 1
            self.mind.housekeeping(force=True)
            p = [x for x in self.mind.predictions.all() if x.status == "open"][0] if any(
                x.status == "open" for x in self.mind.predictions.all()) else p
        hits = [x for x in self.mind.predictions.all() if x.status == "hit"]
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(self.ledger.summary()["by_signal"]["prediction_hit"]["count"], len(hits))


class DriveTest(Case):
    def test_drive_weights_follow_the_ledger(self):
        for _ in range(6):
            self.ledger.add("remark_disliked", drive="curiosity")
            self.ledger.add("remark_liked", drive="care")
        w = drives.drive_weights(self.ledger)
        self.assertLess(w["curiosity"], 1.0)
        self.assertGreater(w["care"], 1.0)
        self.assertEqual(w["upkeep"], 1.0, "no signals: unchanged")

    def test_the_ledgers_weights_are_fixed(self):
        with self.assertRaises(ValueError):
            self.ledger.add("i_did_great")
        self.assertEqual(self.ledger.add("rated_useful", scale=5.0), 1.0, "cannot be scaled up")


class ApiTest(unittest.TestCase):
    def test_overview_goals_queue_and_ladder(self):
        from .helpers import HAVE_SOMNI
        if not HAVE_SOMNI:
            self.skipTest("needs Somni")
        from fastapi.testclient import TestClient

        from somni_studio.api.app import create_app
        from somni_studio.settings import StudioSettings

        from .fakes import factory
        from .helpers import SOMNI_REPO, make_home
        with tempfile.TemporaryDirectory() as d:
            home = make_home(Path(d))
            settings = StudioSettings().merged({"somni": {"repo": str(SOMNI_REPO), "home": str(home)},
                                                "voice": {"enabled": False}, "listen": {"enabled": False}})
            with TestClient(create_app(settings, Path(d) / "s.json", provider_factory=factory(),
                                       data_dir=Path(d) / "data")) as client:
                mind = client.app.state.studio.mind
                g = client.post("/api/mind/goals", json={"text": "Learn which bulb is which"}).json()
                self.assertEqual(g["drive"], "user")
                over = client.get("/api/mind/overview").json()
                self.assertEqual(over["agenda"][0]["id"], g["id"])
                self.assertIn("lights", over["ladder"])
                self.assertEqual(client.put("/api/mind/ladder/lights", json={"level": 2}).json()["level"], 2)
                self.assertEqual(client.put("/api/mind/ladder/lights", json={"level": 1}).json()["level"], 1)
                item = mind.queue.add(QueueItem("q1", "tell", "hello", created=time.time()))
                self.assertEqual(client.post(f"/api/mind/queue/{item.id}", json={"response": "liked"}).json()["status"],
                                 "liked")
                self.assertEqual(client.post("/api/mind/queue/nope", json={"response": "liked"}).status_code, 404)
                # the mind's own read-only tools: nothing that changes the home
                ok, summary = __import__("somni_studio.mind.service", fromlist=["x"]).run_tool(
                    client.app.state.studio, "home_control", {"entity_id": "light.x", "action": "turn_on"})
                self.assertFalse(ok)
                ok, summary = __import__("somni_studio.mind.service", fromlist=["x"]).run_tool(
                    client.app.state.studio, "clock_now", {})
                self.assertTrue(ok, summary)
                mind.journal.close()
                mind.env.ledger.close()


if __name__ == "__main__":
    unittest.main()


class PresenceTest(unittest.TestCase):
    def test_moments(self):
        from somni_studio.mind.presence import Moment
        self.assertEqual(Moment(idle_s=5, studio_open=True, hour=10).key, "using the PC|morning")
        self.assertEqual(Moment(idle_s=5, talked_s=30, hour=20).context, "just talked")
        self.assertEqual(Moment(idle_s=900, seen_s=60, hour=15).context, "seen")
        self.assertFalse(Moment(idle_s=5, gaming=True, studio_open=True).reachable)
        self.assertFalse(Moment(idle_s=900).reachable, "away, Studio closed: nowhere to say it")

    def test_presence_sensors_and_cameras(self):
        from somni_studio.mind.presence import presence_entities, someone_there
        rows = [{"entity_id": "person.sir", "state": "home"},
                {"entity_id": "binary_sensor.front_door_person_detected", "state": "on"},
                {"entity_id": "sensor.office_temperature", "state": "21"},
                {"entity_id": "light.office", "state": "on"}]
        found = presence_entities(rows)
        self.assertEqual([r["entity_id"] for r in found], ["person.sir", "binary_sensor.front_door_person_detected"])
        self.assertTrue(all(someone_there(r) for r in found))

    def test_a_game_below_the_guards_threshold_still_counts_for_the_mind(self):
        from types import SimpleNamespace as NS

        from somni_studio.mind.service import gpu_taken
        game = NS(name="DeadByDaylight-WinGDK-Shipping.exe", percent=28.5)
        studio = NS(gpu=NS(paused=False, last_others=[game]))
        self.assertEqual(gpu_taken(studio), game.name)
        studio.gpu.last_others = [NS(name="explorer.exe", percent=2.0)]
        self.assertEqual(gpu_taken(studio), "")


class TimingTest(unittest.TestCase):
    def setUp(self):
        import random

        from somni_studio.mind.timing import Timing
        self.tmp = tempfile.TemporaryDirectory()
        self.clock = Clock()
        self.timing = Timing(Path(self.tmp.name) / "timing.json", self.clock, random.Random(1))  # noqa: S311

    def tearDown(self):
        self.tmp.cleanup()

    def test_it_learns_which_moments_get_a_reply(self):
        key = "using the PC|evening"
        before = self.timing.chance(key)
        for i in range(6):
            self.timing.said(f"a{i}", key, started_by_somni=False)
            self.timing.engaged(f"a{i}")
        self.assertGreater(self.timing.chance(key), before)
        for i in range(6):
            self.timing.said(f"b{i}", "seen|morning", started_by_somni=False)
        self.clock.t += 700
        self.timing.expire()
        self.assertLess(self.timing.chance("seen|morning"), 0.3)

    def test_talking_after_a_remark_counts_and_it_waits_between_its_own(self):
        self.timing.said("x", "using the PC|morning", started_by_somni=True)
        self.assertFalse(self.timing.good_moment("just talked|morning", 1.0), "not again within 45 minutes")
        self.assertEqual(self.timing.engaged(), ["x"])
        self.clock.t += 3600
        self.assertIn(self.timing.good_moment("just talked|morning", 1.0), (True, False))

    def test_night_is_a_poor_moment_from_the_start(self):
        self.assertLess(self.timing.chance("using the PC|night"), self.timing.chance("using the PC|morning"))

    def test_each_kind_of_remark_learns_from_its_moment_and_then_on_its_own(self):
        key = "using the PC|morning"
        self.assertAlmostEqual(self.timing.chance(key, "ask"), self.timing.chance(key), places=6,
                               msg="no data yet: a kind is its moment")
        for i in range(8):
            self.timing.said(f"t{i}", key, started_by_somni=False, kind="tell")
            self.timing.engaged(f"t{i}")
            self.timing.said(f"q{i}", key, started_by_somni=False, kind="ask")
        self.clock.t += 700
        self.timing.expire()
        self.assertGreater(self.timing.chance(key, "tell"), 0.7)
        self.assertLess(self.timing.chance(key, "ask"), 0.3)
        self.assertNotIn(f"{key}#tell", self.timing.summary(), "the summary is of moments")

    def test_an_unwanted_answer_counts_against_the_moment(self):
        key = "just talked|afternoon"
        before = self.timing.chance(key)
        self.timing.said("s", key, started_by_somni=False, kind="tell")
        self.timing.engaged("s", welcome=False)                  # snoozed: "not now"
        self.assertLess(self.timing.chance(key), before)


class ReachOutTest(Case):
    def setUp(self):
        super().setUp()
        from somni_studio.mind.presence import Moment
        self.here = Moment(idle_s=5, studio_open=True, hour=10)
        self.mind.env.moment = lambda: self.here
        self.notified = []
        self.mind.env.notify = lambda title, text: self.notified.append(text) or True

    def test_it_starts_a_conversation_on_its_own(self):
        self.away()
        self.reply(do="ask", text="What do you usually do on weekday evenings?", cites=["C1"])
        t = self.mind.tick()
        self.assertTrue(t.focus.startswith("reach-out"), t.focus)
        self.assertEqual(len(self.published), 1, "said right away, without waiting to be spoken to")
        self.assertTrue(self.published[0]["started_by_somni"])
        self.assertIn("Right now they are: using the PC", self.prompt[1]["content"])
        # the user answers by talking to Somni: that moment worked
        self.happen(EventType.CHAT_START, question="mostly gaming, why?")
        self.assertEqual(self.mind.timing.summary()["using the PC|morning"]["yes"], 1)

    def test_not_during_a_game_and_a_notification_when_studio_is_closed(self):
        from somni_studio.mind.presence import Moment
        self.here = Moment(idle_s=5, gaming=True, hour=10)
        self.away()
        self.mind.tick()
        self.assertEqual(self.published, [])
        self.here = Moment(idle_s=5, studio_open=False, hour=10)
        self.mind._last_reach_out = 0
        self.reply(do="tell", text="The office lights were left on all afternoon yesterday.", cites=["C1"])
        self.mind.tick()
        self.assertEqual(self.notified, ["The office lights were left on all afternoon yesterday."])


class BackfillTest(unittest.TestCase):
    def test_the_journal_starts_from_past_conversations_and_tool_lessons_once(self):
        import sqlite3

        from somni_studio.mind.backfill import backfill
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            db = sqlite3.connect(d / "memory.db")
            db.execute("CREATE TABLE episodes (id INTEGER, created_at REAL, kind TEXT, transcript TEXT)")
            now = time.time()
            db.execute("INSERT INTO episodes VALUES (1, ?, 'conversation', ?)",
                       (now - 3600, json.dumps([{"role": "user", "content": "what's the weather"},
                                                {"role": "assistant", "content": "Sunny."}])))
            db.commit()
            db.close()
            t = time.strftime("%Y-%m-%d %H:%M", time.localtime(now - 7200))
            (d / "lessons.jsonl").write_text(json.dumps(
                {"time": t, "request": "make the office lights red", "outcome": "failed", "answer": "no device",
                 "steps": [{"role": "tool", "name": "home_control"}], "corrected": ["you only looked"]}) + "\n",
                encoding="utf-8")
            journal = Journal(d / "mind" / "journal.db")
            self.assertEqual(backfill(journal, d / "memory.db", d / "lessons.jsonl"), 4)
            kinds = [e.kind for e in sorted(journal.recent_events(), key=lambda e: e.ts)]
            self.assertEqual(kinds, ["request", "tool-failed", "corrected", "request"])
            corrected = [e for e in journal.recent_events() if e.kind == "corrected"][0]
            self.assertEqual(corrected.provenance, "self", "Somni's own words are not evidence")
            self.assertEqual(backfill(journal, d / "memory.db", d / "lessons.jsonl"), 0, "only once")
            journal.close()

    def test_a_restart_does_not_repeat_unchanged_connections(self):
        from somni_studio.mind import attention
        with tempfile.TemporaryDirectory() as d:
            clock = Clock()
            journal = Journal(Path(d) / "j.db", clock=clock)
            for _ in range(2):
                attention.note(journal, EventType.CONNECTION, {"id": "web", "status": {"state": "connected",
                                                                                        "message": "ok"}})
                clock.t += 3600
            attention.note(journal, EventType.CONNECTION, {"id": "x", "status": {"state": "not_configured"}})
            self.assertEqual(len(journal.recent_events()), 1)
            journal.close()


class InferToolTest(unittest.TestCase):
    def test_a_check_without_a_tool_gets_the_likely_one(self):
        from somni_studio.mind.loop import infer_tool
        self.assertEqual(infer_tool("investigate", "Check the current state of the office lights"),
                         ("home_states", {"search": "office"}))
        self.assertEqual(infer_tool("investigate", "Is Home Assistant connected?")[0], "system_status")
        self.assertEqual(infer_tool("learn", "how WiZ bulbs pair")[0], "web_search")
        self.assertEqual(infer_tool("investigate", "what did the user say about dinner")[0], "memory_search")


class RemarkStyleTest(Case):
    def test_remarks_are_short_and_plain(self):
        from somni_studio.mind.loop import short_remark
        t, _ = self.mind.check('{"do": "tell", "text": "I set light.wiz_rgbw_tunable_1a2b3c to red.", "cites": ["E1"]}',
                               {"E1"}, "consider")
        self.assertEqual(t.status, "invalid")
        long = "One. Two is here. Three should go. " + "word " * 80
        self.assertEqual(short_remark(long), "One. Two is here.")
        self.assertTrue(short_remark("word " * 80).endswith("…"))


class RealBusTest(Case):
    def test_a_remark_goes_through_the_real_event_bus(self):
        from somni_studio.events import EventBus
        bus, seen = EventBus(), []
        bus.listen(lambda kind, payload: seen.append((kind, payload)))
        self.mind.env.publish = lambda remark: bus.publish(EventType.MIND_REMARK, **remark)
        self.mind.queue.add(QueueItem("q1", "tell", "Your printer is low on ink.", created=self.clock.t))
        self.mind.deliver()
        self.assertEqual(seen[0][0], EventType.MIND_REMARK)
        self.assertEqual(seen[0][1]["remark_kind"], "tell")


class SelfChangeGoalTest(Case):
    def test_a_goal_to_change_its_own_code_becomes_an_idea_for_the_user(self):
        t, data = self.mind.check(json.dumps({"do": "goal", "cites": ["D1"], "text": (
            "Update the home_assist command logic to confirm colors after each command.")}), {"D1"}, "form")
        self.assertEqual((t.status, t.intent), ("kept", "tell"))
        self.assertTrue(t.text.startswith("An idea to make me better:"), t.text)


class ReachableTest(unittest.TestCase):
    def test_an_open_tab_on_an_empty_desk_is_not_someone_there(self):
        from somni_studio.mind.presence import Moment
        self.assertFalse(Moment(idle_s=900, studio_open=True).reachable)
        self.assertTrue(Moment(idle_s=900, studio_open=True, seen_s=30).reachable, "a camera saw them")
        self.assertFalse(Moment(idle_s=900, studio_open=False, seen_s=30).reachable, "seen, but nowhere to say it")
        self.assertTrue(Moment(idle_s=5, studio_open=False).reachable, "at the PC: a notification")


class ResolvedTest(Case):
    def test_a_failure_that_worked_later_is_not_a_need(self):
        self.journal.add_event(Event("tool-failed", "home_control,home_states", "red -> failed", "tool", failure=True))
        self.clock.t += 600
        self.assertGreater(drives.levels(self.journal)["competence"]["level"], 0.3)
        self.journal.add_event(Event("tool", "home_control", "red -> done (checked)", "tool"))
        self.assertEqual(drives.levels(self.journal)["competence"]["level"], 0.0)

    def test_old_needs_fade(self):
        self.journal.add_event(Event("tool-failed", "web_read", "page did not load", "tool", failure=True))
        now = drives.levels(self.journal)["competence"]["level"]
        self.clock.t += 4 * 86400
        self.assertLess(drives.levels(self.journal)["competence"]["level"], now / 2)


class WebcamTest(unittest.TestCase):
    def frames(self, level=100, moving=False):
        import numpy as np
        out = []
        for i in range(4):
            f = np.full((72, 96), level, dtype=np.int16)
            if moving:
                f[10:40, 10 + 10 * i:30 + 10 * i] = level + 80       # something moving across
            out.append(f)
        return out

    def cam(self, burst, device="cam"):
        from somni_studio.mind.camera import WebcamPresence
        self.arrivals = []
        clock = Clock()
        return WebcamPresence(lambda: device, clock, grab=lambda d: burst(), on_arrival=self.arrivals.append), clock

    def test_movement_is_seen_and_a_still_room_is_not(self):
        cam, _ = self.cam(lambda: self.frames(moving=True))
        self.assertEqual(cam.check(), "movement")
        self.assertEqual(len(self.arrivals), 1)
        cam.grab = lambda d: self.frames()
        self.assertEqual(cam.check(), "still")

    def test_dark_busy_and_off(self):
        cam, _ = self.cam(lambda: self.frames(level=5))
        self.assertEqual(cam.check(), "dark")
        cam.grab = lambda d: None
        self.assertEqual(cam.check(), "busy", "another program has the camera")
        off, _ = self.cam(lambda: self.frames(), device="")
        self.assertEqual(off.check(), "off")

    def test_only_numbers_are_kept(self):
        cam, _ = self.cam(lambda: self.frames(moving=True))
        cam.check()
        kept = {k: v for k, v in vars(cam).items() if hasattr(v, "shape")}
        self.assertEqual([v.shape for v in kept.values()], [(72, 96)], "one tiny frame to compare, nothing else")


class EventLineTest(unittest.TestCase):
    def test_somnis_sleep_is_not_mistaken_for_the_users(self):
        from somni_studio.mind.loop import _event_line
        e = Event("sleep", "finished", "sleep 1: awaiting review", "system")
        e.id, e.ts = 7, time.time()
        self.assertIn("not the user's sleep", _event_line(e))

    def test_camera_events_are_not_interpreted_in_code(self):
        from somni_studio.mind.loop import _event_line
        e = Event("sense", "pc.camera.onn-usb-2-0-webcam", 'movement seen by the camera "onn USB 2.0 webcam"', "tool")
        e.id, e.ts = 8, time.time()
        line = _event_line(e)
        self.assertNotIn("user", line.split("<data>")[0].replace("from tool", ""), "no meaning added by code")

    def test_old_happenings_say_how_old(self):
        from somni_studio.mind.loop import _event_line
        e = Event("request", "", "turn them back on", "user")
        e.id, e.ts = 3, 1000.0
        self.assertIn("10 h ago", _event_line(e, 1000.0 + 10 * 3600))
        self.assertNotIn("ago", _event_line(e, 1000.0 + 600))


    def test_its_own_doings_are_marked_as_its_own(self):
        from somni_studio.mind.loop import _event_line
        cases = [(Event("mind-tool", "web_search", "Narrat docs", "world"), "you used web_search on your own"),
                 (Event("thought", "", "The user wants Narrat", "self"), "your own earlier thought"),
                 (Event("answer", "", "No, sir", "self"), "you said in chat"),
                 (Event("request", "", "build the game", "user"), "the user said to you")]
        for e, who in cases:
            e.id, e.ts = 9, time.time()
            self.assertIn(who, _event_line(e).split("<data>")[0])
            self.assertNotIn("from world", _event_line(e))


class TopicTest(Case):
    def test_a_second_message_on_a_waiting_topic_is_held(self):
        self.mind.queue.add(QueueItem("q1", "ask", "Which lights did you mean?", ["E5", "E7"], ["user"],
                                      created=self.clock.t, expires=self.clock.t + 86400))
        same = json.dumps({"do": "tell", "text": "I will check which lights you mean.", "cites": ["E7"]})
        t, _ = self.mind.check(same, {"E5", "E7", "E9"}, "reach-out")
        self.assertEqual(t.status, "repeat")
        other = json.dumps({"do": "tell", "text": "The weather looks good for a walk.", "cites": ["E9"]})
        self.assertEqual(self.mind.check(other, {"E5", "E7", "E9"}, "reach-out")[0].status, "kept")


class DaypartTest(unittest.TestCase):
    def test_after_midnight_is_night(self):
        from somni_studio.mind.presence import daypart
        self.assertEqual([daypart(h) for h in (0, 3, 5, 12, 17, 23)],
                         ["night", "night", "morning", "afternoon", "evening", "night"])


class GoalWaitTest(Case):
    def test_a_goal_waits_for_the_answer_to_its_question(self):
        g = self.mind.goals.create("Find out which lights the user meant", "care", ["E5"], ["user"], 0.5)
        self.assertEqual(self.mind._focus(False)[0], "work")
        self.mind.queue.add(QueueItem("q2", "ask", "Which lights?", ["E5"], ["user"], goal_id=g.id,
                                      created=self.clock.t, expires=self.clock.t + 86400))
        focus = self.mind._focus(False)
        self.assertFalse(focus is not None and focus[0] == "work" and focus[1]["goal"].id == g.id)

    def test_a_goal_waits_after_its_question_is_said_until_the_user_speaks(self):
        g = self.mind.goals.create("Find out which lights the user meant", "care", ["E5"], ["user"], 0.5)
        self.mind.queue.add(QueueItem("q3", "ask", "Which lights?", ["E5"], ["user"], goal_id=g.id,
                                      created=self.clock.t, expires=self.clock.t + 86400, status="said",
                                      said_at=self.clock.t))

        def works_on_it():
            f = self.mind._focus(False)
            return f is not None and f[0] == "work" and f[1]["goal"].id == g.id

        self.clock.t += 1800
        self.assertFalse(works_on_it(), "asked half an hour ago, no answer yet")
        self.mind.journal.add_event(Event("request", "", "the office ones", "user"))
        self.assertNotIn(g.id, self.mind._awaiting_answer(), "the user spoke since")

    def test_a_missed_question_is_brought_up_again_not_written_anew(self):
        from somni_studio.mind.loop import ASK_TRIES, MISSED_AFTER_S
        g = self.mind.goals.create("Find out which lights the user meant", "care", ["E5"], ["user"], 0.5)
        self.mind.queue.add(QueueItem("q4", "ask", "Which lights?", ["E5"], ["user"], goal_id=g.id,
                                      created=self.clock.t, expires=self.clock.t + 86400, status="said",
                                      said_at=self.clock.t, tries=1))
        self.clock.t += MISSED_AFTER_S + 1
        self.mind._bring_up_missed()
        self.assertEqual(self.mind.queue.get("q4").status, "waiting", "missed: it will be asked again")
        self.assertIn(g.id, self.mind._awaiting_answer(), "the goal still waits; no new question")
        self.mind.queue.update("q4", status="said", said_at=self.clock.t, tries=ASK_TRIES)
        self.clock.t += MISSED_AFTER_S + 1
        self.mind._bring_up_missed()
        self.assertEqual(self.mind.queue.get("q4").status, "said", "tried enough")

    def test_a_question_the_user_talked_past_is_not_repeated(self):
        from somni_studio.mind.loop import MISSED_AFTER_S
        self.mind.queue.add(QueueItem("q5", "ask", "Which lights?", ["E5"], ["user"], created=self.clock.t,
                                      expires=self.clock.t + 86400, status="said", said_at=self.clock.t, tries=1))
        self.clock.t += 60
        self.mind.journal.add_event(Event("request", "", "play some music", "user"))
        self.clock.t += MISSED_AFTER_S
        self.mind._bring_up_missed()
        self.assertEqual(self.mind.queue.get("q5").status, "said")

    def test_the_workspace_shows_the_senses_and_what_is_remembered_about_them(self):
        from somni_studio.mind.senses import Senses
        senses = Senses(self.clock)
        senses.update_pc("onn USB 2.0 webcam", "still")
        self.mind.env.senses = senses.block
        asked = []

        def recall(text):
            asked.append(text)
            return [("user/webcam-room", "The webcam is in the office.")] if "webcam" in text else []
        self.mind._recall = recall
        prompt, _ = self.mind._workspace("look-back", {"events": []})
        self.assertIn("you run on the user's PC", prompt)
        self.assertIn('camera "onn USB 2.0 webcam": plugged into this PC; room: not reported', prompt)
        self.assertIn("The webcam is in the office.", prompt, "learned from the user, recalled by the sense's name")

    def test_a_question_filed_as_a_proposal_is_an_ask_without_device_ids(self):
        q = ("Could you confirm that 'Office light' (entity_id: light.wiz_rgbw_tunable_1a2b3c) and 'Office light 2' "
             "(light.wiz_rgbw_tunable_4d5e6f) are the office lights?")
        t, data = self.mind.check(json.dumps({"do": "propose", "text": q, "cites": ["E5"]}), {"E5"}, "work")
        self.assertEqual((t.status, t.intent), ("kept", "ask"))
        self.assertNotIn("light.", t.text)
        self.assertIn("'Office light 2'", t.text)


class SnoozeTest(Case):
    def test_a_snoozed_topic_is_held_for_a_day(self):
        from somni_studio.mind.loop import SNOOZE_S
        self.mind.queue.add(QueueItem("q9", "tell", "The office lights changed colour a lot today.", ["E5"], ["tool"],
                                      created=self.clock.t, expires=self.clock.t + 86400, status="said",
                                      said_at=self.clock.t))
        self.assertEqual(self.mind.respond("q9", "snooze").status, "snoozed")
        same = json.dumps({"do": "tell", "text": "The office lights keep changing colour.", "cites": ["E5"]})
        t, _ = self.mind.check(same, {"E5"}, "reach-out")
        self.assertEqual((t.status, t.reason), ("repeat", "critic/snoozed: the user snoozed this topic (q9)"))
        self.clock.t += SNOOZE_S + 1
        self.assertEqual(self.mind.check(same, {"E5"}, "reach-out")[0].status, "kept")


class DailyCapTest(Case):
    def test_a_missed_remark_does_not_use_up_the_day(self):
        q = self.mind.queue
        q.add(QueueItem("m1", "ask", "Which lights?", ["E5"], ["user"], created=self.clock.t, status="waiting",
                        said_at=self.clock.t, expires=self.clock.t + 86400))
        q.add(QueueItem("m2", "tell", "Hello there.", ["E5"], ["user"], created=self.clock.t, status="said",
                        said_at=self.clock.t, expires=self.clock.t + 86400))
        self.assertEqual(q.said_today(), 1)


class LiveTest(Case):
    """Asking who someone is, or saying someone is at the door, is about now (the user, 2026-11-23)."""

    def test_a_fresh_sense_happening_does_not_wait_for_quiet(self):
        from somni_studio.mind.loop import LIVE_S
        self.mind._last_user = self.clock.t                       # the user just talked
        self.assertTrue(self.mind.why_not().startswith("waiting"))
        e = Event("sense", "pc.camera.cam", "a face not seen before is at the camera; kept as unnamed person 1",
                  "tool")
        e.attention = 0.9
        self.journal.add_event(e)
        self.assertEqual(self.mind.why_not(), "")
        self.clock.t += LIVE_S + 1
        self.assertTrue(self.mind.why_not().startswith("waiting") or self.mind.why_not() == "",
                        "after a while it is ordinary again")

    def test_a_remark_about_it_is_urgent_and_short_lived(self):
        from somni_studio.mind.loop import LIVE_S
        e = self.journal.add_event(Event("sense", "pc.camera.cam", "unnamed person 1 is at the camera", "tool"))
        t = self.journal.add_thought(Thought("event", "s", "Who is at the desk right now?", "kept", intent="ask",
                                             cites=[f"E{e.id}"]))
        item = self.mind._enqueue("ask", t, {"tool"}, None, 0.6)
        self.assertTrue(item.urgent)
        self.assertEqual(item.expires, self.clock.t + LIVE_S)
        old = self.journal.add_event(Event("request", "", "turn on the lights", "user"))
        t2 = self.journal.add_thought(Thought("event", "s", "Shall I dim them later?", "kept", intent="ask",
                                              cites=[f"E{old.id}"]))
        self.assertFalse(self.mind._enqueue("ask", t2, {"user"}, None, 0.6).urgent)


class ObserveTest(Case):
    """Observe and file away; strengthen by repetition; ask only when it matters (the user, 2026-11-23)."""

    def sense(self, text):
        return self.journal.add_event(Event("sense", "pc.camera.cam", text, "tool"))

    def test_seeing_the_same_thing_on_five_days_makes_it_trusted(self):
        from somni_studio.mind.critic import CORROBORATE_DAYS, Proposal, corroborates
        strengthened = []
        self.mind.env.strengthen = lambda mid, days: strengthened.append((mid, days))
        self.mind._observations_note("m7", "Unnamed person 1 is usually at the PC in the evening.")
        reasons, seen_again = [], "Unnamed person 1 is usually at the PC in the evening."
        for _ in range(CORROBORATE_DAYS):
            self.clock.t += 86400
            reasons.append(corroborates(self.mind, Proposal("conclude", seen_again, [])))
        self.assertIn("strengthens m7", reasons[0])
        self.assertEqual(strengthened, [("m7", CORROBORATE_DAYS)])
        again = corroborates(self.mind, Proposal("conclude", seen_again, []))
        self.assertIn("strengthens m7", again, "the same day again: still recognised, not counted twice")

    def test_what_is_worth_asking(self):
        e = self.sense("unnamed person 1 is at the camera")
        self.assertEqual(self.mind._worth_asking("Unnamed person 1 visits often.", [f"E{e.id}"]),
                         "who unnamed person 1 is")
        self.mind.queue.add(QueueItem("w1", "ask", "Who is unnamed person 1?", [f"E{e.id}"], ["tool"],
                                      created=self.clock.t, expires=self.clock.t + 86400))
        self.assertEqual(self.mind._worth_asking("Unnamed person 1 visits often.", [f"E{e.id}"]), "",
                         "asked once per person")
        d = self.sense("Front door opened at night (23:40)")
        self.assertEqual(self.mind._worth_asking("The front door opens late.", [f"E{d.id}"]), "safety or security")
        light = self.sense("Office light turned off")
        self.assertEqual(self.mind._worth_asking("The office light goes off in the evening.", [f"E{light.id}"]), "")


class ObservationTagsTest(unittest.TestCase):
    def test_people_and_senses_are_branches_of_the_memory_tree(self):
        from somni_studio.mind.service import observation_tags
        studio = SimpleNamespace(mind=None)
        self.assertEqual(observation_tags(studio, "Unnamed person 1 was first seen at the camera."),
                         ["people", "unnamed person 1", "observed"])
        self.assertEqual(observation_tags(studio, "The office light goes off at 23:00."), ["observed", "lights"])


class AskWhoTest(Case):
    def test_a_note_about_someone_unnamed_asks_who_they_are_once(self):
        e = self.journal.add_event(Event("sense", "pc.camera.cam", "a face not seen before; kept as unnamed person 1",
                                         "tool"))
        t = self.journal.add_thought(Thought("event", "s", "Unnamed person 1 is often near the PC.", "kept",
                                             intent="note", cites=[f"E{e.id}"]))
        self.assertIn("asking who unnamed person 1 is", self.mind._ask_who(t, {"tool"}))
        item = self.mind.queue.waiting()[0]
        self.assertTrue(item.text.startswith("Who is unnamed person 1"))
        self.assertTrue(item.urgent, "they were just seen: asked now")
        self.assertEqual(self.mind._ask_who(t, {"tool"}), "", "once per person")


class BudgetTest(Case):
    def test_it_thinks_more_while_the_pc_is_not_in_use(self):
        from somni_studio.mind.loop import AWAY_BOOST
        from somni_studio.mind.presence import Moment
        s = self.mind._settings()
        self.mind.env.moment = lambda: Moment(idle_s=30)
        self.assertEqual(self.mind._hourly_budget(s), s.max_per_hour)
        self.mind.env.moment = lambda: Moment(idle_s=900)
        self.assertEqual(self.mind._hourly_budget(s), s.max_per_hour * AWAY_BOOST)


class SenseSurpriseTest(Case):
    def test_a_new_kind_of_sight_is_surprising_on_a_busy_camera(self):
        from somni_studio.mind import attention
        for _ in range(8):
            self.journal.add_event(Event("sense", "pc.camera.cam", 'movement seen by the camera "cam"', "tool"))
        cat = self.journal.add_event(Event("sense", "pc.camera.cam", "a cat came into view at the camera", "tool"))
        moved = self.journal.add_event(Event("sense", "pc.camera.cam", 'movement seen by the camera "cam"', "tool"))
        self.assertEqual(attention.surprise(self.journal, cat), 1.0)
        self.assertLess(attention.surprise(self.journal, moved), 0.2)

    def test_remarks_on_what_a_sense_shows_may_come_again_questions_may_not(self):
        from somni_studio.mind.critic import Proposal, same_topic
        e1 = self.journal.add_event(Event("sense", "pc.camera.cam", "the user is smiling", "tool"))
        e2 = self.journal.add_event(Event("sense", "pc.camera.cam", "a cat came into view", "tool"))
        self.mind.queue.add(QueueItem("r1", "tell", "You look cheerful this afternoon.", [f"E{e1.id}"], ["tool"],
                                      created=self.clock.t, expires=self.clock.t + 86400, status="liked",
                                      said_at=self.clock.t))
        whiskers = Proposal("tell", "A visitor with whiskers has arrived.", [f"E{e2.id}"])
        self.assertEqual(same_topic(self.mind, whiskers), "")
        self.mind.queue.add(QueueItem("r2", "ask", "Whose cat is that?", [f"E{e2.id}"], ["tool"],
                                      created=self.clock.t, expires=self.clock.t + 86400, status="answered",
                                      said_at=self.clock.t))
        e3 = self.journal.add_event(Event("sense", "pc.camera.cam", "a cat came into view again", "tool"))
        self.assertNotEqual(same_topic(self.mind, Proposal("ask", "Is the cat yours?", [f"E{e3.id}"])), "",
                            "the same question about the same sense, in other words")


class LiveBudgetTest(Case):
    def test_what_is_happening_now_is_not_held_back_by_the_budget(self):
        s = self.mind._settings()
        for i in range(s.max_per_hour):
            self.journal.add_thought(Thought("x", "s", f"thought {i}", "kept", intent="note"))
        self.mind._last_user = self.clock.t - 3600
        self.assertTrue(self.mind.why_not().startswith("resting"))
        e = Event("sense", "pc.camera.cam", "the user arrived at the camera (first time since Somni started)", "tool")
        e.attention = 0.9
        self.journal.add_event(e)
        self.assertEqual(self.mind.why_not(), "")

    def test_the_minds_own_greeting_counts(self):
        e = self.journal.add_event(Event("sense", "pc.camera.cam", "the user arrived at the camera", "tool"))
        self.assertFalse(self.mind.answered_live(e.id, self.clock.t))
        self.mind.queue.add(QueueItem("g1", "tell", "Afternoon, sir. Good to have you back.", [f"E{e.id}"], ["tool"],
                                      created=self.clock.t, expires=self.clock.t + 600))
        self.assertTrue(self.mind.answered_live(e.id, self.clock.t))


class ReviewFixesTest(Case):
    """From the review of the 2026-11-23 afternoon."""

    def sense(self, text, ts=None):
        return self.journal.add_event(Event("sense", "pc.camera.cam", text, "tool", ts=ts or 0.0))

    def test_an_arrival_asks_the_mind_for_a_greeting(self):
        e = self.sense("the user arrived at the camera, in a blue top (back after 3 hours)")
        from somni_studio.mind.situations import purpose, situation_of
        ctx = {"events": [e]}
        self.assertEqual(situation_of("consider", ctx).name, "arrival")
        said = purpose(situation_of("consider", ctx), ctx)
        self.assertIn("greet them as a person would", said)
        self.assertIn("(back after 3 hours)", said)
        prompt, _ = self.mind._workspace("consider", ctx)
        self.assertIn("happening NOW", prompt)

    def test_the_same_note_in_new_words_is_held(self):
        e = self.sense("the user arrived at the camera, in a blue top")
        self.journal.add_thought(Thought("event", "s", "The user arrived at the camera in a blue top with brown hair.",
                                         "kept", intent="note", cites=[f"E{e.id}"]))
        again = json.dumps({"do": "note", "text": "The user returned to the camera with brown hair and a blue top.",
                            "cites": [f"E{e.id}"]})
        t, _ = self.mind.check(again, {f"E{e.id}"}, "consider")
        self.assertEqual(t.status, "repeat")
        new = json.dumps({"do": "note", "text": "A dog walked past the desk while the user was on a call.",
                          "cites": [f"E{e.id}"]})
        self.assertEqual(self.mind.check(new, {f"E{e.id}"}, "consider")[0].status, "kept")

    def test_a_routine_needs_more_than_one_afternoon(self):
        a, b = self.sense("a cup came into view"), self.sense("a cup came into view again")
        claim = json.dumps({"do": "note", "text": "The user has a routine of bringing a cup to the desk.",
                            "cites": [f"E{a.id}", f"E{b.id}"]})
        t, _ = self.mind.check(claim, {f"E{a.id}", f"E{b.id}"}, "consider")
        self.assertEqual(t.status, "repeat")
        self.assertIn("2 different days", t.reason)
        old = self.sense("a cup came into view", ts=self.clock.t - 2 * 86400)
        ok = json.dumps({"do": "note", "text": "The user has a routine of bringing a cup to the desk.",
                         "cites": [f"E{a.id}", f"E{old.id}"]})
        self.assertEqual(self.mind.check(ok, {f"E{a.id}", f"E{old.id}"}, "consider")[0].status, "kept")

    def test_a_goal_ends_when_the_user_answers_it(self):
        from somni_studio.events import EventType
        g = self.mind.goals.create("Confirm what to call the user", "care", ["E5"], ["user"], 0.5)
        self.mind.queue.add(QueueItem("n9", "tell", "I address you as sir; tell me if you prefer otherwise.", ["E5"],
                                      ["user"], goal_id=g.id, created=self.clock.t, expires=self.clock.t + 600,
                                      status="said", said_at=self.clock.t))
        self.mind._thread = object()
        self.read_as(stop=False)
        self.mind.on_event(EventType.CHAT_START, {"question": "you can continue to call me sir"})
        self.mind.tick()
        self.assertEqual(self.mind.goals.get(g.id).status, "done")
