"""sleep/hooks.py: an application extends a night at fixed points, without wrapping the framework's functions.
(Added in Somni Studio's copy of the framework, 2026-12-02.)"""
import unittest

from sleepai.models.base import TrainingExample
from sleepai.sleep.hooks import SleepHooks
from sleepai.sleep.pipeline import run_sleep
from tests.helpers import TempDirCase, toy_system


class Recorder(SleepHooks):
    def __init__(self, extra=()):
        self.events, self.extra, self.after = [], list(extra), None

    def on_stage(self, phase, state, **details):
        self.events.append((phase, state, details))

    def before_formation(self, system, day):
        self.events.append(("before", day, {}))

    def after_formation(self, system, result, day):
        self.events.append(("after", len(result.created), {}))

    def extra_examples(self, system, day):
        return self.extra

    def after_sleep(self, system, data):
        self.after = data


class HooksTest(TempDirCase):
    def setUp(self):
        super().setUp()
        self.system, _ = toy_system(self.tmp / "home")
        self.store = self.system.store

    def test_each_stage_is_announced_in_order(self):
        self.system.hooks = hooks = Recorder()
        self.system.orchestrator().tell("The port of server orion is 8042.")
        data = run_sleep(self.system, day=0)
        stages = [(p, s) for p, s, _d in hooks.events]
        self.assertIn(("formation", "progress"), stages, "each conversation read is reported")
        stages = [x for x in stages if x[1] != "progress"]
        self.assertEqual(stages[:4], [("before", 0), ("formation", "start"), ("after", 1), ("formation", "end")])
        self.assertIn(("training", "end"), stages)
        self.assertIn(("evaluation", "end"), stages)
        ended = dict(((p, s), d) for p, s, d in hooks.events)
        self.assertEqual(ended[("formation", "end")]["created"], data["formation"]["created"])
        self.assertIs(hooks.after, data)

    def test_a_night_of_extra_examples_alone_makes_a_candidate(self):
        # Somni Studio's skills-only nights were "nothing to learn": the framework judged a night by new memories.
        self.system.hooks = Recorder([TrainingExample("<|im_start|>user\nlights off<|im_end|>", "Done.",
                                                      origin="practice", formatted=True)] * 3)
        data = run_sleep(self.system, day=0)
        self.assertEqual(data["consolidation"]["new_memories"], [])
        self.assertEqual(data["consolidation"]["extra_examples"], 3)
        self.assertIsNotNone(data["candidate"], "trained, so judged by the gates")
        self.assertIn("application's own examples", open(data["report"], encoding="utf-8").read())

    def test_no_hooks_and_no_memories_is_still_nothing_to_learn(self):
        data = run_sleep(self.system, day=0)
        self.assertEqual(data["status"], "nothing to learn")
        self.assertEqual(data["consolidation"]["extra_examples"], 0)

    def test_a_failing_hook_does_not_break_the_night(self):
        class Broken(Recorder):
            def before_formation(self, system, day):
                raise RuntimeError("the application's bug")
        self.system.hooks = hooks = Broken()
        self.system.orchestrator().tell("The port of server orion is 8042.")
        data = run_sleep(self.system, day=0)
        self.assertIsNotNone(data["candidate"])
        self.assertIn(("hooks", "before_formation-failed"), [(p, s) for p, s, _d in hooks.events])

    def test_formation_reports_each_conversation(self):
        self.system.hooks = hooks = Recorder()
        self.system.orchestrator().tell("The port of server orion is 8042.")
        self.system.orchestrator().tell("The owner of server orion is alice.")
        run_sleep(self.system, day=0)
        steps = [(d["step"], d["total"]) for p, s, d in hooks.events if s == "progress"]
        self.assertEqual(steps, [(1, 2), (2, 2)])


if __name__ == "__main__":
    unittest.main()
