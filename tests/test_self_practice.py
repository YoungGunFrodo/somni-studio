"""scripts/self_practice.py: Somni's own variations of a lesson, kept only when they ask the same thing."""
import unittest

import self_practice as sp

PATIO = {"id": "L-dead-bulb", "house": "bungalow", "asks": ["turn on the patio light", "patio light on, please"],
         "steps": ["x"], "goal": {"states": {"light.patio_1": "off"}}, "faults": {"light.patio_1": "dead"},
         "form": "fails"}
SNOOZE = {"id": "R-snooze", "asks": ["remind me again in 10 minutes"], "steps": ["x"],
          "goal": {"job": {"word": "washing", "kind": "say", "lo": 8, "hi": 12}},
          "history": [{"role": "assistant", "content": "Reminder, sir: check the washing.", "did": []}],
          "form": "followup"}


class VariantTest(unittest.TestCase):
    def test_numbering_and_quotes_come_off(self):
        self.assertEqual(sp.parse_variants('1. "switch the patio light on"\n- patio light on\n\n2) could you'),
                         ["switch the patio light on", "patio light on", "could you"])

    def test_a_variation_keeps_the_device_and_the_numbers(self):
        self.assertTrue(sp.keeps_meaning("turn on the patio light", "could you put the patio light on", "bungalow"))
        self.assertFalse(sp.keeps_meaning("turn on the patio light", "could you put the light on", "bungalow"))
        self.assertTrue(sp.keeps_meaning("remind me again in 10 minutes", "ten more minutes then remind me", "teach"))
        self.assertFalse(sp.keeps_meaning("remind me again in 10 minutes", "remind me again in a bit", "teach"))
        self.assertFalse(sp.keeps_meaning("turn on the patio light", "patio", "bungalow"))      # too short

    def test_a_variation_keeps_what_the_goal_looks_for(self):
        # 2026-11-30: "water the tomatoes" became "water the plants", and no try could meet the goal
        goal = {"job": {"word": "tomatoes", "kind": "say", "at": "08:00"}}
        ask = "tomorrow at 8am remind me to water the tomatoes"
        self.assertFalse(sp.keeps_meaning(ask, "water the plants at 8 am tomorrow remind me", "teach", goal))
        self.assertTrue(sp.keeps_meaning(ask, "at 8 am tomorrow give me a nudge to water the tomatoes", "teach", goal))

    def test_lessons_tests_and_the_exam_stay_out(self):
        seen = {"turn on the patio light", "patio light on, please"}
        unseen = ["could you switch the patio light on for me tonight"]
        kept = sp.kept_variants(PATIO, ["turn on the patio light", "could you switch the patio light on for me",
                                        "patio light on now please", "patio light on now please"], seen, unseen)
        self.assertEqual(kept, ["patio light on now please"])

    def test_a_variation_is_practised_in_the_lesson_s_world(self):
        cases = sp.cases_for(PATIO, ["patio light on now please", "put the patio light on"])
        self.assertEqual([c["id"] for c in cases], ["L-dead-bulb~1", "L-dead-bulb~2"])
        self.assertEqual(cases[0]["house"], "bungalow")
        self.assertEqual(cases[0]["faults"], {"light.patio_1": "dead"})
        self.assertEqual(cases[1]["original"], "turn on the patio light")
        snooze = sp.cases_for(SNOOZE, ["ten more minutes then remind me"])[0]
        self.assertEqual(snooze["house"], "teach")
        self.assertEqual(len(snooze["history"]), 1)

    def test_what_it_could_not_do_goes_to_the_teacher(self):
        case = sp.cases_for(PATIO, ["patio light on now please"])[0]
        entry = sp.inbox_entry("lights", case, [{"reply": "Done, sir.", "calls": ["home_control"], "passed": False}])
        self.assertEqual(entry["lesson"], "L-dead-bulb")
        self.assertEqual(entry["status"], "open")
        self.assertEqual(entry["tried"], [{"reply": "Done, sir.", "calls": ["home_control"]}])


if __name__ == "__main__":
    unittest.main()
