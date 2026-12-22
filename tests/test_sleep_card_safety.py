"""The sleep's card safety (2026-12-17: the card dropped out after 10 h of nonstop Vulkan training, with no rests,
no watchdog, and Studio's chat model reloading 3 s later)."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import psutil

from sleepai.models import llamacpp_trainer as lt
from somni_studio.somni import sleep_runner


class HoldTest(unittest.TestCase):
    def test_suspends_then_resumes(self):
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            seen = []

            def done():
                seen.append(psutil.Process(proc.pid).status())
                return len(seen) >= 2

            lt.hold(proc, done, "[gpu] test", sleep=lambda s: None)
            self.assertEqual(seen[0], psutil.STATUS_STOPPED)
            self.assertNotEqual(psutil.Process(proc.pid).status(), psutil.STATUS_STOPPED)
        finally:
            proc.kill()
            proc.wait()


class RunTrainerTest(unittest.TestCase):
    def trainer(self):
        t = lt.LlamaCppTrainer.__new__(lt.LlamaCppTrainer)
        t.stop_file, t.pause_file, t.rest_every_s, t.rest_s = None, None, 0.0, 0.0
        return t

    def run_it(self, t, seconds=7):
        held = []
        real = lt.hold
        lt.hold = lambda proc, done, why, f=None, **k: (held.append(why), real(proc, done, why, f, sleep=time.sleep,
                                                                                 poll_s=0.2))
        try:
            with tempfile.TemporaryDirectory() as d:
                code = t._run_trainer([sys.executable, "-c", f"import time; time.sleep({seconds})"], None,
                                      Path(d) / "log.txt", Path(d))
                log = (Path(d) / "log.txt").read_text(encoding="utf-8")
        finally:
            lt.hold = real
        return code, held, log

    def test_rests(self):
        t = self.trainer()
        t.rest_every_s, t.rest_s = 2.0, 1.0
        code, held, log = self.run_it(t)
        self.assertEqual(code, 0)
        self.assertTrue(held and all("resting" in h for h in held), held)
        self.assertIn("resting", log)

    def test_no_rests_when_off(self):
        code, held, _ = self.run_it(self.trainer(), seconds=3)
        self.assertEqual((code, held), (0, []))

    def test_waits_while_paused(self):
        with tempfile.TemporaryDirectory() as d:
            pause = Path(d) / "PAUSE"
            pause.touch()
            t = self.trainer()
            t.pause_file = pause
            import threading
            threading.Timer(1.5, pause.unlink).start()
            t0 = time.monotonic()
            code, held, _ = self.run_it(t, seconds=2)
        self.assertEqual(code, 0)
        self.assertTrue(held and "paused" in held[0], held)
        self.assertGreater(time.monotonic() - t0, 3.0)


class PieceTest(unittest.TestCase):
    def test_pieces_of_256(self):
        # 512 at context 1536 filled the card (15.9 GB of 16, 2026-12-17); 256 peaked at 13.7 GB
        t = lt.LlamaCppTrainer.__new__(lt.LlamaCppTrainer)
        t.ubatch = 256
        self.assertEqual([t.piece(c) for c in (128, 512, 1536, 3072)], [128, 256, 256, 256])
        t.ubatch = 512
        self.assertEqual(t.piece(1536), 256)


class SleepRunnerTest(unittest.TestCase):
    def test_gpu_fault_seen(self):
        self.assertTrue(sleep_runner.gpu_fault(["x", "598.40 E ggml_vulkan: device lost on Vulkan0"]))
        self.assertTrue(sleep_runner.gpu_fault(["RuntimeError: llama.cpp trainer failed (3221226505); see log"]))
        self.assertFalse(sleep_runner.gpu_fault(["RuntimeError: nothing to train"]))

    def test_watchdog_script_exists(self):
        self.assertTrue(sleep_runner.WATCHDOG.exists())
        self.assertLess(sleep_runner.WATCHDOG_LIMIT_GB, 16)


if __name__ == "__main__":
    unittest.main()


class ReuseOnceTest(unittest.TestCase):
    def test_reuses_the_named_adapter_once(self):
        import tempfile
        from pathlib import Path
        from sleepai.models.llamacpp_trainer import LlamaCppTrainer
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            (home / "old").mkdir()
            (home / "old" / "lora.gguf").write_bytes(b"weights")
            (home / "reuse_adapter.txt").write_text(str(home / "old"), encoding="utf-8")
            t = LlamaCppTrainer.__new__(LlamaCppTrainer)
            t.out_root, t.runs = home / "adapters", 0
            new = home / "adapters" / "x" / "adapter"
            new.mkdir(parents=True)

            class S:
                adapter_dir = None
            s = S()
            r = t._reuse_once(new, s)
            self.assertEqual((new / "lora.gguf").read_bytes(), b"weights")
            self.assertEqual(s.adapter_dir, str(new))
            self.assertFalse((home / "reuse_adapter.txt").exists())
            self.assertEqual(r["examples"], 0)
            self.assertIsNone(t._reuse_once(new, s))      # once only
