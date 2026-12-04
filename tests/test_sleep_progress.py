"""The sleep's progress bar: how far along, how long is left, learned from the last sleep."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from somni_studio.somni.sleep_progress import FILE, SleepProgress


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class ProgressTest(unittest.TestCase):
    def test_it_moves_forward_and_counts_down(self):
        clock = Clock()
        p = SleepProgress(None, clock)
        p.begin("formation")
        p.progress("formation", 0, 10)
        first = p.estimate()
        clock.t += 100
        p.progress("formation", 5, 10)
        half = p.estimate()
        self.assertGreater(half["fraction"], first["fraction"])
        self.assertEqual(half["stage"], "formation")
        clock.t += 100
        p.progress("formation", 10, 10)
        p.begin("training")                           # tagging and lessons skipped: fine
        p.progress("training", 600, 1200)
        clock.t += 600
        p.progress("training", 1200, 1200)
        late = p.estimate()
        self.assertGreater(late["fraction"], half["fraction"])
        self.assertLess(late["left_s"], first["left_s"])
        self.assertLess(late["fraction"], 1.0)

    def test_the_next_sleep_learns_how_long_stages_take(self):
        with tempfile.TemporaryDirectory() as home:
            clock = Clock()
            p = SleepProgress(Path(home), clock)
            p.begin("formation")
            p.progress("formation", 40, 40)
            clock.t += 400                                # 10 s a conversation
            p.begin("dreaming")
            clock.t += 300
            p.end("dreaming")
            p.save()
            times = json.loads((Path(home) / FILE).read_text(encoding="utf-8"))
            self.assertAlmostEqual(times["formation_per_item"], (12.0 + 10.0) / 2)
            self.assertAlmostEqual(times["dreaming"], (900 + 300) / 2)
            again = SleepProgress(Path(home), clock)
            self.assertEqual(again.times["dreaming"], 600)


class FormationProgressTest(unittest.TestCase):
    def test_formation_progress_is_narrated(self):
        # The framework reports each conversation it reads (run_formation's progress, through hooks.on_stage;
        # framework/tests/test_hooks.py); Studio narrates it as the sleep view's progress lines.
        from unittest import mock

        from somni_studio.somni import hooks
        lines = []
        with mock.patch.object(hooks, "mark", lambda **payload: lines.append(payload)):
            night = hooks.StudioHooks("home")
            night.on_stage("formation", "progress", step=1, total=2)
            night.on_stage("formation", "end", created=[f"m{i}" for i in range(500)])
        self.assertEqual(lines[0], {"phase": "formation", "state": "progress", "step": 1, "total": 2})
        self.assertEqual(len(lines[1]["created"]), hooks.MAX_IDS, "long lists are cut for the sleep view")


class VramCapTest(unittest.TestCase):
    """Training may use up to 80% of the card (still only what is free, minus 1 GB): a plain setting Studio puts on
    the framework's trainer when it opens the system (sleep_entry.studio_settings); one model at a time on a small
    card and the teacher's fast dtype are the framework's own now (framework/tests/test_hf_cache.py)."""

    def test_the_cap_is_raised_never_lowered(self):
        from types import SimpleNamespace

        from somni_studio.somni import sleep_entry
        for before, after in ((0.7, 0.8), (0.9, 0.9)):
            system = SimpleNamespace(trainer=SimpleNamespace(vram_fraction=before))
            sleep_entry.studio_settings(system)
            self.assertEqual(system.trainer.vram_fraction, after)
        sleep_entry.studio_settings(SimpleNamespace(trainer=None))         # the toy brain: nothing to set


class PaceTest(unittest.TestCase):
    def test_setup_before_the_first_step_is_not_counted_as_step_time(self):
        clock = [0.0]
        p = SleepProgress(None, clock=lambda: clock[0])
        p.begin("training")
        clock[0] = 600.0 + 650.0              # ten minutes of setup, then 100 steps at 6.5 s
        p.progress("training", 100, 3720)
        clock[0] += 650.0
        p.progress("training", 200, 3720)
        left = p.estimate()["left_s"]
        self.assertAlmostEqual(left, 6.5 * 3520 + p._expected("dreaming") + p._expected("evaluation"), delta=60)
        p._close()
        self.assertAlmostEqual(p.done["training"]["paced"], 6.5)
        self.assertAlmostEqual(p.done["training"]["setup"], 600.0)
