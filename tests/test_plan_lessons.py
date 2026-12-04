"""scripts/plan_lessons.py: lessons become planner training pairs, kept only when the goal holds in the house."""
import json
import tempfile
import unittest
from pathlib import Path

import plan_lessons

LESSON = {"id": "L-dining-on", "house": "teach", "asks": ["dining room lights on please"], "form": "do",
          "steps": [{"call": "find_tools", "args": {"need": "turn on a light"}},
                    [{"call": "home_control", "args": {"entity_id": "light.dining_1", "action": "turn_on"}},
                     {"call": "home_control", "args": {"entity_id": "light.dining_2", "action": "turn_on"}}],
                    "The dining lights are on, sir."],
          "goal": {"states": {"light.dining_1": "on", "light.dining_2": "on"}}}


class PlanLessonsTest(unittest.TestCase):
    def test_the_look_is_left_out_and_cancel_each_uses_the_schedule_shown(self):
        plan, reply = plan_lessons.plan_for(LESSON, [])
        self.assertEqual([s["tool"] for s in plan["steps"]], ["home_control", "home_control"])
        self.assertEqual(reply, "The dining lights are on, sir.")
        cancel = {"steps": [{"cancel_each": "pills"}, "Cancelled, sir."], "form": "do"}
        plan, _ = plan_lessons.plan_for(cancel, [{"id": "j1", "job": "say take your pills"}, {"id": "j2", "job": "bins"}])
        self.assertEqual(plan["steps"], [{"tool": "schedule_cancel", "args": {"which": "j1"}}])
        plan, _ = plan_lessons.plan_for({"steps": ["Which lamp, sir?"], "form": "ask"}, [])
        self.assertEqual(plan["ask"], "Which lamp, sir?")

    def test_a_lesson_played_through_the_planner_in_the_house(self):
        pair = plan_lessons.play(LESSON, LESSON["asks"][0], Path(tempfile.mkdtemp()))
        self.assertIsNotNone(pair, "the goal holds after the planner ran the plan")
        self.assertIn("The user said: dining room lights on please", pair["prompt"])
        self.assertIn("light.dining_1", pair["prompt"], "the agent's own look at the house is in the prompt")
        self.assertEqual(len(pair["plan"]["steps"]), 2)

    def test_a_plan_that_does_not_reach_the_goal_is_not_kept(self):
        wrong = json.loads(json.dumps(LESSON))
        # the wrong light (one of the two alone would not do: home_control lights the room for a plural request)
        wrong["steps"][1] = [{"call": "home_control", "args": {"entity_id": "light.hallway", "action": "turn_on"}}]
        self.assertIsNone(plan_lessons.play(wrong, wrong["asks"][0], Path(tempfile.mkdtemp())))


if __name__ == "__main__":
    unittest.main()
