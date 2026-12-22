"""somni/resumable.py: Studio's values for the framework trainer's saving and memory floor, the memory wait before a
step, and the night runner pausing for a game or a memory stop."""
import tempfile
import unittest
from pathlib import Path


class MemoryTest(unittest.TestCase):
    def test_studio_values_on_the_framework_trainer(self):
        # Saving often, the stop file and the memory floor are the framework trainer's own since 2026-12-02
        # (framework/tests/test_trainer_resume.py trains a tiny model to check them); Studio sets its values.
        from types import SimpleNamespace

        from somni_studio.somni.resumable import make_resumable
        t = SimpleNamespace(save_every_s=None, stop_file=None, min_free_gb=3.0, max_ram_gb=None)
        make_resumable(t, stop_file=Path("x/STOP"))
        self.assertEqual((t.save_every_s, t.stop_file, t.min_free_gb, t.max_ram_gb), (300, Path("x/STOP"), 5.0, 6.0))
        t = SimpleNamespace(save_every_s=None, stop_file=None, min_free_gb=8.0, max_ram_gb=20.0)
        make_resumable(t)
        self.assertEqual((t.min_free_gb, t.max_ram_gb), (8.0, 6.0), "the stricter of the two")
        old = SimpleNamespace(vram_fraction=0.7)
        self.assertIs(make_resumable(old), old, "a trainer without the settings is left as it is")

    def test_a_step_waits_for_free_memory_before_it_starts(self):
        import somni_studio.somni.resumable as r
        sleeps = []                                          # free memory comes back after two waits
        saved = r.free_ram_gb
        r.free_ram_gb = lambda: 6.0 if len(sleeps) >= 2 else 2.0
        try:
            waited = r.wait_for_ram(5.0, log=lambda *a, **k: None, check_s=60, sleep=sleeps.append)
        finally:
            r.free_ram_gb = saved
        self.assertEqual(waited, 120)

    def test_training_stopped_for_memory_is_run_again_and_resumes(self):
        import sys
        import somni_studio.somni.resumable as r
        from somni_studio.lab import jobs as tn
        out = Path(tempfile.mkdtemp()) / "step.log"
        flag = out.with_suffix(".once")
        code = (f"import pathlib; f = pathlib.Path(r'{flag}')\n"
                "if f.exists(): print('resumed to the end')\n"
                "else: f.write_text('x'); print('ResumableStop: PC stayed low on memory; progress saved')")
        saved = (tn.game_running, tn.time.sleep, tn.log, r.free_ram_gb)
        tn.game_running, tn.time.sleep, tn.log, r.free_ram_gb = (lambda samples=10, own=None: None), (lambda s: None), \
            (lambda *a: None), (lambda: 99.0)
        try:
            text = tn.run([sys.executable, "-c", code], out)
        finally:
            tn.game_running, tn.time.sleep, tn.log, r.free_ram_gb = saved
        self.assertIn("low on memory", text)
        self.assertTrue(text.rstrip().endswith("resumed to the end"))


class PauseForAGameTest(unittest.TestCase):
    def setUp(self):
        import somni_studio.somni.resumable as r
        self.r, self.free = r, r.free_ram_gb
        r.free_ram_gb = lambda: 99.0

    def tearDown(self):
        self.r.free_ram_gb = self.free

    def test_a_game_pauses_the_step_and_it_runs_again_after(self):
        import sys
        from somni_studio.lab import jobs as tn
        seen = iter(["game.exe"])
        waited = []
        saved = (tn.game_running, tn.wait_for_gpu, tn.time.sleep, tn.log)
        tn.game_running = lambda samples=10, own=None: next(seen, None)
        tn.wait_for_gpu = lambda hours=6.0: waited.append(hours)
        tn.time.sleep, tn.log = (lambda s: None), (lambda *a: None)
        try:
            out = Path(tempfile.mkdtemp()) / "step.log"
            text = tn.run([sys.executable, "-c", "import time; print('ran'); time.sleep(0.5)"], out)
        finally:
            tn.game_running, tn.wait_for_gpu, tn.time.sleep, tn.log = saved
        self.assertEqual(waited, [6.0])
        self.assertIn("[paused] game.exe", text)
        self.assertTrue(text.rstrip().endswith("ran"), "run again after the game, to the end")


if __name__ == "__main__":
    unittest.main()


class OwnTrainerIsNotAGameTest(unittest.TestCase):
    """2026-12-12: the Vulkan trainer, started by the step, was taken for a game: the step paused itself."""

    def test_the_steps_own_children_are_ignored(self):
        import os
        from types import SimpleNamespace
        from somni_studio.lab import jobs as tn
        me = os.getpid()

        class Mon:
            available = True
            def __init__(self, users): self.users = users
            def sample(self): return self.users

        saved = (tn._monitor, tn.time.sleep, tn.own_tree, tn.paused)
        try:
            tn.time.sleep, tn.paused = (lambda s: None), (lambda: False)
            tn.own_tree = lambda pid: {me, 4242} if pid == me else set()
            trainer = SimpleNamespace(pid=4242, name="llama-finetune-lora.exe", percent=99.0)
            tn._monitor = Mon([trainer])
            self.assertIsNone(tn.game_running(samples=3, own=me))            # its own trainer: not a game
            self.assertEqual(tn.game_running(samples=3), "llama-finetune-lora.exe")   # someone else's: busy
            game = SimpleNamespace(pid=777, name="SlayTheSpire2.exe", percent=90.0)
            tn._monitor = Mon([trainer, game])
            self.assertEqual(tn.game_running(samples=3, own=me), "SlayTheSpire2.exe")
        finally:
            tn._monitor, tn.time.sleep, tn.own_tree, tn.paused = saved
