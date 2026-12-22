"""workspace/ (docs/sentient-design.md, phase W1): centers propose, one wins the stage with hysteresis, the winner is
broadcast to every center and logged; surprise by hour from tallies; body, drives and jobs as centers."""
import datetime as dt
import tempfile
import time
import unittest
from pathlib import Path

from somni_studio.mind.journal import Event, Journal
from somni_studio.workspace.centers import BodyCenter, DrivesCenter, EventsCenter, JobsCenter, awareness_note
from somni_studio.workspace.core import MARGIN, MIN_SALIENCE, Center, Proposal, Workspace
from somni_studio.workspace.tallies import Tallies


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


class Fixed(Center):
    """A center that proposes whatever it is told to, and remembers what it received."""

    def __init__(self, name):
        self.name, self.next, self.got = name, [], []

    def propose(self, now):
        out, self.next = self.next, []
        return out

    def receive(self, b):
        self.got.append(b.item.content)


class Broken(Center):
    name = "broken"

    def propose(self, now):
        raise RuntimeError("boom")


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.a, self.b = Fixed("a"), Fixed("b")
        self.ws = Workspace([self.a, self.b, Broken()], clock=self.clock)

    def offer(self, center, content, salience, key=""):
        center.next.append(Proposal(center.name, "x", content, salience, key=key))

    def test_every_look_is_reported_as_it_happened(self):
        seen = []
        self.ws.on_tick = seen.append
        self.offer(self.a, "door opened", 0.6)
        self.offer(self.b, "drive: care", 0.3)
        self.ws.tick()
        self.ws.tick()                                   # nothing offered: still a look, the stage still held
        first, second = seen
        self.assertEqual([(p["center"], p["salience"]) for p in first["proposals"]], [("a", 0.6), ("b", 0.3)])
        self.assertEqual(first["focus"]["content"], "door opened")
        self.assertEqual(second["proposals"], [])
        self.assertEqual(second["focus"]["content"], "door opened")
        self.assertLessEqual(second["strength"], first["strength"])

    def test_the_strongest_wins_and_every_center_hears_it(self):
        self.offer(self.a, "door opened", 0.6)
        self.offer(self.b, "drive: care", 0.3)
        b = self.ws.tick()
        self.assertEqual(b.item.content, "door opened")
        self.assertEqual(self.a.got, ["door opened"])
        self.assertEqual(self.b.got, ["door opened"])           # the broadcast reaches everyone
        self.assertEqual(b.competitors[0][2], "drive: care")    # the loser is kept for "why?"
        self.assertEqual(self.ws.errors.get("broken"), 1)       # a failing center does not stop the others

    def test_below_the_floor_nothing_takes_the_stage(self):
        self.offer(self.a, "a whisper", MIN_SALIENCE - 0.01)
        self.assertIsNone(self.ws.tick())

    def test_the_focus_holds_against_a_slightly_stronger_newcomer(self):
        self.offer(self.a, "first", 0.5)
        self.ws.tick()
        self.clock.t += 1
        self.offer(self.b, "barely stronger", 0.5 + MARGIN)
        self.assertIsNone(self.ws.tick())                      # hysteresis: no flicker
        self.clock.t += 1
        self.offer(self.b, "much stronger", 0.9)
        self.assertEqual(self.ws.tick().replaced, "first")

    def test_the_focus_bonus_fades_so_a_newcomer_wins_later(self):
        self.offer(self.a, "first", 0.5)
        self.ws.tick()
        self.clock.t += 300                                     # the bonus has faded
        self.offer(self.b, "later", 0.5 + MARGIN + 0.01)
        self.assertEqual(self.ws.tick().item.content, "later")

    def test_a_strong_focus_fades_so_weaker_news_is_noticed(self):
        self.offer(self.a, "home assistant is down", 0.9)
        self.ws.tick()
        self.clock.t += 120
        self.offer(self.b, "a tool failed", 0.5)
        self.assertEqual(self.ws.tick().item.content, "a tool failed")

    def test_the_same_thing_again_refreshes_and_is_not_news(self):
        self.offer(self.a, "door", 0.6, key="door")
        self.ws.tick()
        self.clock.t += 1
        self.offer(self.a, "door", 0.6, key="door")
        self.assertIsNone(self.ws.tick())
        self.assertEqual(len(self.ws.log), 1)

    def test_working_memory_keeps_a_few_and_forgets_faded_ones(self):
        for i, s in enumerate((0.4, 0.6, 0.8, 1.0)):
            self.offer(self.a, f"item {i}", s)
            self.ws.tick()
            self.clock.t += 400
        names = [w["content"] for w in self.ws.working_memory()]
        self.assertEqual(names[0], "item 3")
        self.assertNotIn("item 0", names)                       # 0.4 after 1,200 s is below the floor

    def test_injected_request_wins_at_once(self):
        self.offer(self.a, "drive: care", 0.5)
        self.ws.tick()
        self.ws.inject(Proposal("chat", "request", "user: what time is it", 1.0))
        self.assertEqual(self.ws.tick().item.kind, "request")

    def test_needs_words_goes_to_the_conscious_layer(self):
        seen = []
        self.ws.on_conscious = seen.append
        self.offer(self.a, "quiet", 0.5)
        self.ws.tick()
        self.clock.t += 600
        self.a.next.append(Proposal("a", "x", "say it", 0.9, needs_words=True))
        self.ws.tick()
        self.assertEqual([b.item.content for b in seen], ["say it"])

    def test_old_proposals_are_dropped(self):
        self.a.next.append(Proposal("a", "x", "stale", 0.9, ts=self.clock.t - 120))
        self.assertIsNone(self.ws.tick())

    def test_a_tick_is_fast(self):
        centers = [Fixed(f"c{i}") for i in range(12)]
        ws = Workspace(centers, clock=self.clock)
        for n in range(200):
            for i, c in enumerate(centers):
                c.next = [Proposal(c.name, "x", f"thing {n} {i}", (n * 7 + i) % 10 / 10)]
            self.clock.t += 1
            ws.tick()
        self.assertLess(ws.tick_ms, 5.0)

    def test_snapshot_for_the_ui(self):
        self.offer(self.a, "door opened", 0.6)
        self.ws.tick()
        snap = self.ws.snapshot()
        self.assertEqual(snap["focus"]["content"], "door opened")
        self.assertEqual(set(snap["centers"]), {"a", "b", "broken"})
        self.assertEqual(snap["broadcasts"][0]["item"]["content"], "door opened")


class TalliesTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.hour = {"h": 18}
        self.t = Tallies(None, clock=self.clock, hour_of=lambda ts: self.hour["h"])

    def test_never_seen_is_fully_surprising(self):
        self.assertEqual(self.t.surprise("event:door:open"), 1.0)

    def test_the_usual_hour_stops_surprising_and_an_odd_hour_does(self):
        for _ in range(40):
            self.clock.t += 86400
            self.t.observe("event:door:open")
        self.assertLess(self.t.surprise("event:door:open"), 0.05)       # the door at 6 pm, as always
        self.hour["h"] = 3
        self.assertGreater(self.t.surprise("event:door:open"), 0.7)     # the door at 3 am

    def test_counts_fade(self):
        self.t.observe("k")
        self.clock.t += 28 * 86400
        self.assertAlmostEqual(self.t.count("k"), 0.5, places=2)

    def test_saved_and_read_back(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t.json"
            t = Tallies(path, clock=self.clock, hour_of=lambda ts: 5)
            t.observe("k")
            t.save()
            self.assertEqual(Tallies(path, clock=self.clock, hour_of=lambda ts: 5).count("k"), 1.0)


class CentersTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.clock = Clock()
        self.journal = Journal(Path(self.dir.name) / "j.db", clock=self.clock)

    def tearDown(self):
        self.journal.close()
        self.dir.cleanup()

    def test_journal_events_reach_the_stage_and_requests_win(self):
        events = EventsCenter(Tallies(None, clock=self.clock))
        self.journal.listeners.append(events.on_event)
        ws = Workspace([events], clock=self.clock)
        self.journal.add_event(Event("tool", "weather", "sunny", "tool", attention=0.3))
        b = ws.tick()
        self.assertTrue(b.item.content.startswith("tool weather: sunny"))
        self.assertGreater(b.score, 0.3)                       # a never-seen kind gets the novelty boost
        self.journal.add_event(Event("request", "", "turn on the lights", "user"))
        self.assertEqual(ws.tick().item.kind, "request")

    def test_a_broken_listener_does_not_lose_the_event(self):
        self.journal.listeners.append(lambda e: 1 / 0)
        e = self.journal.add_event(Event("tool", "x", "y", "tool"))
        self.assertIsNotNone(e.id)

    def test_body_reads_sleep_pressure_and_struggling_tools(self):
        for i in range(12):
            self.journal.add_event(Event("request", "", f"question {i}", "user", ts=self.clock.t - 3600 + i))
        for i in range(4):
            self.journal.add_event(Event("tool-failed", "web", "timeout", "tool", failure=True,
                                         ts=self.clock.t - 600 + i))
        body = BodyCenter(self.journal, lambda: "", lambda: "loaded")
        body.update(self.clock.t)
        kinds = {p.kind for p in body.propose(self.clock.t)}
        self.assertEqual(kinds, {"tired", "struggling"})
        self.assertEqual(body.state()["unslept_conversations"], 12)

    def test_body_is_not_tired_while_a_game_has_the_gpu(self):
        for i in range(30):
            self.journal.add_event(Event("request", "", f"q {i}", "user", ts=self.clock.t - 100 + i))
        body = BodyCenter(self.journal, lambda: "paused for a game", lambda: "unloaded")
        body.update(self.clock.t)
        self.assertNotIn("tired", {p.kind for p in body.propose(self.clock.t)})

    def test_drives_propose_only_past_the_setpoint(self):
        levels = {"care": {"level": 0.9, "why": "asked the same thing 4 times"}, "curiosity": {"level": 0.2}}
        d = DrivesCenter(lambda: levels, lambda: {"care": 1.0})
        d.update(self.clock.t)
        [p] = d.propose(self.clock.t)
        self.assertEqual(p.key, "drive:care")
        d2 = DrivesCenter(lambda: {"care": {"level": 0.9}}, lambda: {"care": 0.4})   # weighted down by the ledger
        d2.update(self.clock.t)
        self.assertEqual(d2.propose(self.clock.t), [])

    def test_jobs_coming_due_grow_more_salient(self):
        now = dt.datetime(2026, 12, 3, 18, 0, tzinfo=dt.timezone.utc)

        class Job:
            def __init__(self, i, minutes):
                self.id, self.next_at = i, (now + dt.timedelta(minutes=minutes)).isoformat()

            def describe(self):
                return f"job {self.id}"

        j = JobsCenter(lambda: [Job("far", 9), Job("near", 1), Job("later", 60)], now_dt=lambda: now)
        j.update(0)
        ps = j.propose(0)
        self.assertEqual([p.content.split(": ")[1] for p in ps], ["job near", "job far"])
        self.assertGreater(ps[0].salience, ps[1].salience)

    def test_awareness_note_is_short_and_leaves_out_the_request(self):
        events = EventsCenter(Tallies(None, clock=self.clock))
        body = BodyCenter(self.journal, lambda: "", lambda: "loaded")
        ws = Workspace([events, body], clock=self.clock)
        self.journal.listeners.append(events.on_event)
        self.journal.add_event(Event("connection", "home_assistant", "error: not answering", "system",
                                     failure=True, attention=0.8))
        ws.tick()
        note = awareness_note(ws)
        self.assertIn("home_assistant", note)
        self.assertIn("running on loaded", note)
        self.assertIn("need for sleep", note)
        self.assertNotIn("sleep pressure", note, "its state in words, not a number")
        self.assertLessEqual(len(note), 700)
        self.journal.add_event(Event("request", "", "hello there", "user"))
        ws.tick()
        self.assertNotIn("hello there", awareness_note(ws))

    def test_its_need_for_sleep_and_its_wants_are_facts_with_causes(self):
        from somni_studio.workspace.centers import body_words, wants_words
        tired = body_words({"sleep_pressure": 0.8, "unslept_conversations": 14, "hours_since_sleep": 30,
                            "model": "Qwen3.5-9B", "gpu": "free", "tool_calls_hour": 4, "tool_failures_hour": 2})
        self.assertIn("need for sleep strong", tired)
        self.assertIn("14 conversations since I last slept 30 hours ago", tired)
        self.assertIn("2 of my 4 tool calls failed", tired)
        self.assertIn("no sleep yet", body_words({"sleep_pressure": 0.1, "unslept_conversations": 1,
                                                  "hours_since_sleep": None, "model": "m", "gpu": "free"}))
        wants = wants_words({"curiosity": {"pull": 0.9, "why": "3 things happened to you"},
                             "rapport": {"pull": 0.6, "why": "last talked 9 h ago"},
                             "care": {"pull": 0.1, "why": "x"}}, 0.5)
        self.assertTrue(wants.startswith("curiosity (3 things happened to you)"))
        self.assertIn("rapport", wants)
        self.assertNotIn("care", wants)


if __name__ == "__main__":
    unittest.main()
