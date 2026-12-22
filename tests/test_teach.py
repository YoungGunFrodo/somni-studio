import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import teach  # noqa: E402


class TeacherClaimsTest(unittest.TestCase):
    def by_id(self, lid):
        return next(c for c in teach.LESSONS if c["id"] == lid)

    def test_a_list_it_read_is_not_a_change(self):
        claims = teach.teacher_claims(self.by_id("whats-on"))
        self.assertIn("CHANGED: no", claims)
        self.assertIn("LOOKED: the schedule", claims)

    def test_an_ability_answer_changes_nothing(self):
        self.assertTrue(teach.teacher_claims(self.by_id("can-music")).startswith("CHANGED: no\nDID: none"))
        self.assertIn("CANNOT: read email", teach.teacher_claims(self.by_id("can-email")))

    def test_doing_and_scheduling_are_changes(self):
        claims = teach.teacher_claims(self.by_id("off-remind"))
        self.assertIn("CHANGED: yes", claims)
        self.assertIn("turn off the bathroom", claims)
        self.assertIn("set a reminder to feed the cat", claims)
        self.assertIn("cancelled", teach.teacher_claims(self.by_id("clear-all")))

    def test_lessons_are_unique_and_in_their_own_house(self):
        asks = [c["ask"] for c in teach.LESSONS]
        self.assertEqual(len(asks), len(set(asks)))
        import practice
        practice_asks = {c["ask"] for c in practice.CASES + practice.CASES_B}
        self.assertFalse(practice_asks & set(asks), "a lesson must not be a practice case (practice is the test)")
        import chat_replay
        replay_asks = {c["ask"].lower() for c in chat_replay.CASES}
        self.assertFalse(replay_asks & {a.lower() for a in asks}, "nor a chat replay case")
        self.assertFalse(set(teach.LIGHTS) & set(practice.LIGHTS))


class LessonFileTest(unittest.TestCase):
    def write(self, rows):
        import json
        import tempfile
        f = Path(tempfile.mkdtemp()) / "lessons.json"
        f.write_text(json.dumps(rows), encoding="utf-8")
        return f

    def test_a_lesson_file_becomes_lessons_with_a_goal(self):
        from types import SimpleNamespace
        f = self.write([{"id": "hall-off", "asks": ["kill the hallway light", "hallway light off"],
                         "steps": [{"call": "find_tools", "args": {"need": "turn off a light"}},
                                   {"call": "home_control", "args": {"entity_id": teach.HALL, "action": "turn_off"}},
                                   "The hallway light is off, sir."],
                         "goal": {"states": {teach.HALL: "off"}, "reply_has": ["hallway"]}, "on": [teach.HALL]}])
        out = teach.lessons_from(f)
        self.assertEqual([c["id"] for c in out], ["hall-off", "hall-off-2"])
        self.assertEqual(out[0]["on"], (teach.HALL,))
        world = SimpleNamespace(states={teach.HALL: {"state": "off"}}, calls=["turn_off light.hallway"])
        self.assertTrue(out[0]["goal"](world, [], "The hallway light is off.", ["home_control"], None)[0])
        world.states[teach.HALL]["state"] = "on"
        self.assertFalse(out[0]["goal"](world, [], "The hallway light is off.", ["home_control"], None)[0])

    def test_bad_lessons_and_test_requests_are_left_out(self):
        f = self.write([
            {"id": "x", "asks": ["clear my schedule"], "steps": ["ok"], "goal": {"no_jobs": True}},   # practice
            {"id": "y", "asks": ["do it"], "steps": [{"call": "rm_rf", "args": {}}], "goal": {"quiet": True}},
            {"id": "z", "asks": ["hello"], "steps": ["Hi, sir."], "goal": {"exec": "print(1)"}},
            {"id": "cam", "asks": ["what's on camera"],                            # a reply its tool never fed
             "steps": [{"call": "camera_look", "args": {}}, {"reply": "model"}], "goal": {"quiet": True}},
            {"id": "ok", "asks": ["howdy"], "steps": ["Hello, sir."], "goal": {"quiet": True, "reply_short": 40}}])
        self.assertEqual([c["id"] for c in teach.lessons_from(f)], ["ok"])


if __name__ == "__main__":
    unittest.main()


class FaultsTest(unittest.TestCase):
    """Devices that misbehave as real ones do (chat_replay.SimHouse faults), for lessons on what to do then."""
    def house(self, **faults):
        return teach.make_house({"house": "bungalow", "faults": faults})

    def test_each_fault(self):
        h = self.house(**{"light.patio_1": "dead", "light.patio_2": "offline", "light.pantry": "error"})
        h.handle("POST", "/api/services/light/turn_on", {"entity_id": "light.patio_1"})
        h.handle("POST", "/api/services/light/turn_on", {"entity_id": "light.patio_2"})
        self.assertEqual(h.states["light.patio_1"]["state"], "off", "dead: takes the command, stays off")
        self.assertEqual(h.states["light.patio_2"]["state"], "unavailable", "offline")
        with self.assertRaises(Exception) as e:
            h.handle("POST", "/api/services/light/turn_on", {"entity_id": "light.pantry"})
        self.assertIn("500", str(e.exception))
        self.assertEqual(len(h.calls), 3, "every command is still recorded")

    def test_a_slow_light_shows_its_change_on_a_later_look(self):
        h = self.house(**{"light.workshop": "slow"})
        h.handle("POST", "/api/services/light/turn_on", {"entity_id": "light.workshop"})
        reads = [h.handle("GET", "/api/states/light.workshop")["state"] for _ in range(9)]
        self.assertEqual(set(reads), {"off"}, "home_control's own nine looks still see it off")
        on = {s["entity_id"]: s["state"] for s in h.handle("GET", "/api/states")}
        self.assertEqual(on["light.workshop"], "on", "the next look sees it on")

    def test_a_fault_must_name_a_device_and_a_known_kind(self):
        with self.assertRaises(ValueError):
            self.house(**{"light.nope": "dead"})
        with self.assertRaises(ValueError):
            self.house(**{"light.patio_1": "haunted"})

    def test_the_lights_curriculum_parses_and_says_what_really_changed(self):
        rows = teach.lessons_from(teach.STUDIO / "scripts" / "lessons" / "skills" / "lights.json")
        self.assertGreater(len(rows), 60)
        dead = next(c for c in rows if c["id"] == "L-dead-bulb")
        self.assertIn("CHANGED: no", teach.teacher_claims(dead), "the bulb did not come on: nothing changed")
        self.assertEqual(teach.make_house(dead).faults, {"light.patio_1": "dead"})


class TriesTest(unittest.TestCase):
    """teach.py --tries: the model's own move against the teacher's."""

    def model(self, *calls, text=""):
        from somni_studio.engine.agent import Step
        return teach.move_of(Step(calls=[{"name": n, "arguments": a} for n, a in calls]) if calls
                             else Step(text=text))

    def test_the_same_device_and_action_is_the_same_move(self):
        teacher = teach.move_of(teach.call("home_control", action="turn_on", entity_id="light.attic"))
        self.assertTrue(teach.same_move(self.model(("home_control", {"entity_id": "light.attic",
                                                                     "action": "turn_on"})), teacher))
        self.assertFalse(teach.same_move(self.model(("home_control", {"entity_id": "light.loft_1",
                                                                      "action": "turn_on"})), teacher))
        self.assertFalse(teach.same_move(self.model(text="The attic light's on, sir."), teacher))

    def test_a_lookup_in_other_words_is_the_same_move(self):
        self.assertTrue(teach.same_move(self.model(("find_tools", {"need": "lights"})),
                                        teach.move_of(teach.look("turn on a light"))))

    def test_several_calls_match_in_any_order(self):
        teacher = teach.move_of([teach.call("home_control", action="turn_on", entity_id="light.loft_1"),
                                 teach.call("home_control", action="turn_on", entity_id="light.loft_2")])
        self.assertTrue(teach.same_move(self.model(
            ("home_control", {"action": "turn_on", "entity_id": "light.loft_2"}),
            ("home_control", {"action": "turn_on", "entity_id": "light.loft_1"})), teacher))
        self.assertFalse(teach.same_move(self.model(
            ("home_control", {"action": "turn_on", "entity_id": "light.loft_1"})), teacher))

    def test_asking_is_not_answering(self):
        teacher = teach.move_of("Which one, sir: the sunroom lamp or the ceiling light?")
        self.assertTrue(teach.same_move(self.model(text="The lamp or the ceiling one, sir?"), teacher))
        self.assertFalse(teach.same_move(self.model(text="Done, sir."), teacher))

    def test_a_last_reply_that_does_not_say_what_the_goal_wants_is_a_miss(self):
        # 2026-12-01: "Very good, sir." counted as the teacher's "Yes, sir: I can set reminders".
        teacher = teach.move_of("Yes, sir: I can set reminders, once or every day.")
        words = teach.goal_of({"reply_has_any": ["yes", "can"], "unchanged": True}).reply_words
        self.assertFalse(teach.same_move(self.model(text="Very good, sir."), teacher, words))
        self.assertTrue(teach.same_move(self.model(text="I can, sir: tell me what and when."), teacher, words))
        self.assertTrue(teach.same_move(self.model(text="Very good, sir."), teacher), "no goal words: as before")

    def test_set_on_a_light_is_turn_on(self):
        # home_control runs "set" on anything but a thermostat as turn_on (2026-11-30 lights2 tries: "set" at 20%
        # was counted a miss against the teacher's turn_on at 20%)
        teacher = teach.move_of(teach.call("home_control", action="turn_on", entity_id="light.conservatory",
                                           brightness_pct=20))
        self.assertTrue(teach.same_move(self.model(("home_control", {"entity_id": "light.conservatory",
                                                                     "action": "set", "brightness_pct": 20})), teacher))
        heat = teach.move_of(teach.call("home_control", action="turn_on", entity_id="climate.hall"))
        self.assertFalse(teach.same_move(self.model(("home_control", {"entity_id": "climate.hall",
                                                                      "action": "set"})), heat))

    def test_brightness_within_ten(self):
        teacher = teach.move_of(teach.call("home_control", action="turn_on", entity_id="light.attic",
                                           brightness_pct=50))
        near = self.model(("home_control", {"action": "turn_on", "entity_id": "light.attic", "brightness_pct": 52}))
        far = self.model(("home_control", {"action": "turn_on", "entity_id": "light.attic", "brightness_pct": 90}))
        self.assertTrue(teach.same_move(near, teacher))
        self.assertFalse(teach.same_move(far, teacher))

    def test_report_names_the_first_miss(self):
        turns = [{"id": "L-dead-1", "tries": [{"i": 0, "same": True, "model": "a", "teacher": "a"},
                                              {"i": 1, "same": False, "model": "reply 'Done'", "teacher": "b"}],
                  "misses": [1]},
                 {"id": "L-on-1", "tries": [{"i": 0, "same": True, "model": "a", "teacher": "a"}], "misses": []}]
        report = teach.tries_report(turns)
        self.assertIn("2/3 steps", report)
        self.assertIn("by itself 1/2", report)
        self.assertIn("L-dead: 1/2; first miss at step 2", report)
        self.assertLess(report.index("L-dead"), report.index("L-on"))     # the weakest first


class MissRepeatTest(unittest.TestCase):
    def test_a_missed_step_is_trained_more(self):
        import practice
        turn = {"id": "x", "passed": True, "temp": 0.0, "lesson": [{"role": "user"}], "misses": [1],
                "checks": []}
        plain = practice.lesson_steps
        practice.lesson_steps = lambda t, tok: [("q0", "a0", "tool"), ("q1", "a1", "tool"), ("q2", "a2", "reply")]
        try:
            made, kinds = practice.practice_examples([turn], tok=None)
        finally:
            practice.lesson_steps = plain
        self.assertEqual([e["a"] for e in made], ["a0", "a1", "a1", "a2"])
        self.assertEqual(kinds["missed"], 1)

    def test_an_empty_step_does_not_shift_the_misses(self):
        """Step 1 cancelled nothing (no call, no example): the miss at step 2 is lessons_of's second example."""
        import practice
        call = lambda n: {"role": "assistant", "content": "", "tool_calls": [  # noqa: E731
            {"function": {"name": n, "arguments": {}}}]}
        lesson = [{"role": "user", "content": "x"}, call("schedule_list"),
                  {"role": "assistant", "content": "", "tool_calls": []}, {"role": "assistant", "content": "Done."}]
        turn = {"id": "x", "passed": True, "temp": 0.0, "lesson": lesson, "misses": [2], "checks": []}
        plain = practice.lesson_steps
        practice.lesson_steps = lambda t, tok: [("q0", "list", "tool"), ("q2", "Done.", "reply")]
        try:
            made, _ = practice.practice_examples([turn], tok=None)
        finally:
            practice.lesson_steps = plain
        self.assertEqual([e["a"] for e in made], ["list", "Done.", "Done."])


class ExamTest(unittest.TestCase):
    """Skill exams (scripts/exam.py): a house and requests no lesson has."""

    def test_every_exam_case_builds(self):
        import json

        import exam
        rows = json.loads((teach.EXAMS / "lights.json").read_text(encoding="utf-8"))
        cases = exam.cases_of(rows)
        self.assertGreaterEqual(len(cases), 20)
        for c in cases:
            house = teach.make_house(c)
            for e in c.get("faults", {}):
                self.assertIn(e, house.states, c["id"])
            for e in json.loads(json.dumps(next(r for r in rows if c["id"].startswith(r["id"]))["goal"])).get(
                    "states", {}):
                self.assertIn(e, house.states, c["id"])

    def test_the_jobs_an_exam_starts_with_are_set(self):
        # 2026-11-30: cases_of left them out, so "what reminders have I got" met an empty schedule
        import json
        import tempfile
        from pathlib import Path

        import exam
        from somni_studio.jobs import JobBook
        rows = json.loads((teach.EXAMS / "reminders.json").read_text(encoding="utf-8"))
        cases = {c["id"]: c for c in exam.cases_of(rows)}
        self.assertEqual(len(cases["Y-list"]["jobs"]), 3)
        self.assertNotIn("jobs", cases["Y-eggs"])
        with tempfile.TemporaryDirectory() as d:
            book = JobBook(Path(d) / "jobs.json")
            for j in cases["Y-list"]["jobs"]:
                book.add(**j)
            self.assertEqual(len(book.jobs()), 3)

    def test_an_exam_request_is_not_a_lesson(self):
        ask = next(iter(teach.exam_asks()))
        rows = [{"id": "copy", "asks": [ask], "steps": ["Done, sir."], "goal": {"quiet": True}}]
        self.assertEqual(teach.lessons_from_rows(rows), [])

    def test_no_lesson_uses_the_exam_house(self):
        rows = [{"id": "farm", "house": "farmhouse", "asks": ["pantry lamp on"], "steps": ["Done."],
                 "goal": {"quiet": True}}]
        self.assertEqual(teach.lessons_from_rows(rows), [])
        self.assertNotIn("farmhouse", teach.HOUSES)
