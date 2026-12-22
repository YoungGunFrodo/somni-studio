"""A whole night of the real framework (its toy brain: no GPU) run the way Studio runs it, sleep_entry.run_night with
Studio's hooks (somni/hooks.py): every stage is narrated as the `[studio] {json}` lines the sleep view reads, dream
questions and their results included. Since 2026-12-02 nothing is wrapped at runtime: the framework calls the hooks."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from .helpers import require_somni


class RunNightTest(unittest.TestCase):
    def test_a_night_is_narrated_through_the_hooks(self):
        require_somni(self)
        from sleepai.config import Config
        from sleepai.system import open_system

        from somni_studio.somni import practice_night, sleep_entry
        home = Path(tempfile.mkdtemp()) / "home"
        home.mkdir()
        Config(home=str(home), backend="toy").save(home / "config.json")
        system = open_system(home)
        system.orchestrator().tell("The port of server orion is 8042.")
        system.orchestrator().tell("The owner of server orion is alice.")
        system.store.db.close()
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch.object(practice_night, "practice_on", lambda: False), \
                mock.patch.object(practice_night, "skills_on", lambda: False):
            result = sleep_entry.run_night(str(home))
        marks = [json.loads(line[len("[studio] "):]) for line in out.getvalue().splitlines()
                 if line.startswith("[studio] ")]
        seen = [(m["phase"], m["state"]) for m in marks]
        for stage in ("formation", "training", "evaluation"):
            self.assertIn((stage, "start"), seen)
            self.assertIn((stage, "end"), seen)
        self.assertIn(("formation", "progress"), seen, "each conversation read")
        self.assertLess(seen.index(("formation", "end")), seen.index(("training", "start")))
        formed = next(m for m in marks if (m["phase"], m["state"]) == ("formation", "end"))
        self.assertEqual(formed["created"], result["formation"]["created"])
        self.assertIn(("checking", "end"), seen, "the memories just formed were checked")
        self.assertIn(("dreaming", "asking"), seen)
        asking = next(m for m in marks if m["state"] == "asking")
        checked = next(m for m in marks if m["state"] == "checked")
        self.assertEqual(checked["questions"], asking["questions"])
        self.assertEqual(len(checked["results"]), checked["questions"])
        self.assertTrue(set(r[0] for r in checked["results"]) <= set(asking["memories"]))
        self.assertIsNotNone(result["candidate"])


class StudioSettingsTest(unittest.TestCase):
    def test_every_setting_lands_on_the_frameworks_real_classes(self):
        # Settings, not wrappers: if the framework renamed one, this fails instead of a night silently going without.
        require_somni(self)
        from types import SimpleNamespace

        from sleepai.config import GateConfig, SleepConfig
        from sleepai.models.experts import ExpertTrainer
        from sleepai.models.llm import LLMTeacher
        from sleepai.sleep.evaluation import ProbeCache

        from somni_studio.somni import sleep_entry
        system = SimpleNamespace(trainer=ExpertTrainer("base", tempfile.mkdtemp()), teacher=LLMTeacher(url="x"),
                                 probe_cache=ProbeCache(None),
                                 config=SimpleNamespace(sleep=SleepConfig(), gates=GateConfig()))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            on = sleep_entry.studio_settings(system, tempfile.mkdtemp())
        self.assertEqual(set(on), {"roomy-training", "saves-often", "fair-dreams", "sentence-dreams", "kept-dreams",
                                   "mixed-dreams", "mixed-practice", "lookup-reading", "fair-probes", "second-look",
                                   "styled-questions", "per-person-memory", "split-details", "partial-adoption",
                                   "skill-floor"})
        self.assertTrue(system.config.sleep.split_details)
        self.assertEqual((system.config.gates.partial_adoption, system.config.gates.skill_floor_tolerance), (True, 0.10))
        self.assertEqual((system.trainer.vram_fraction, system.trainer.save_every_s, system.trainer.min_free_gb),
                         (0.8, 300, 5.0))
        self.assertTrue(system.probe_cache.fair and system.teacher.second_look and system.teacher.pair_styles)
        self.assertEqual(system.config.sleep.dream_grading, "coverage")
        self.assertIn('"state": "settings"', out.getvalue(), "one setup line names what was on")


if __name__ == "__main__":
    unittest.main()
