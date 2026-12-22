"""2026-12-16: the first real sleep failed. A question waiting behind the sleep's unload loaded the chat model before
Studio marked the sleep running; the model (9 GB) stayed on the card, and the trainer ran out of memory."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from somni_studio.engine.worker import EngineWorker, GraphicsCardTaken
from somni_studio.events import EventBus
from somni_studio.settings import StudioSettings
from sleepai.models import llamacpp_trainer


class LoadRaceTest(unittest.TestCase):
    def test_a_load_that_ends_after_a_sleep_began_lets_go(self):
        sleeping = {"now": False}
        provider = mock.Mock()

        def load():
            sleeping["now"] = True                  # the sleep starts while the model loads
        provider.load.side_effect = load
        e = EngineWorker(EventBus(), StudioSettings(), lambda _s: provider)
        e.gpu_taken = lambda: "a sleep is using the graphics card to learn" if sleeping["now"] else ""
        with self.assertRaises(GraphicsCardTaken):
            e._ensure_loaded()
        provider.close.assert_called_once()
        self.assertIsNone(e._provider)
        self.assertEqual(e.status()["state"], "unloaded")


class TrainerWaitsForRoomTest(unittest.TestCase):
    def test_short_of_vram_is_recognised(self):
        self.assertTrue(llamacpp_trainer.short_of_vram("ggml_vulkan: vmaCreateBuffer failed: ErrorOutOfDeviceMemory"))
        self.assertFalse(llamacpp_trainer.short_of_vram("GGML_ASSERT(x) failed"))

    def test_waits_until_a_gigabyte_is_freed(self):
        seq = iter([12 * 2**30, 11.8 * 2**30, 10.5 * 2**30])
        t = {"now": 0.0}
        llamacpp_trainer.wait_for_vram(log=lambda m: None, clock=lambda: t["now"],
                                       sleep=lambda s: t.__setitem__("now", t["now"] + s), used=lambda: next(seq))
        self.assertEqual(t["now"], 60)               # two looks, 30 s apart

    def test_retries_the_trainer_after_running_short(self):
        tr = llamacpp_trainer.LlamaCppTrainer.__new__(llamacpp_trainer.LlamaCppTrainer)
        out = Path(tempfile.mkdtemp())
        log = out / "train.log"
        runs = []

        def run(cmd, env, log_, out_):
            runs.append(1)
            text = "ErrorOutOfDeviceMemory" if len(runs) == 1 else "done"
            with open(log_, "a", encoding="utf-8") as f:
                f.write(f"\n=== start\n{text}\n")
            return 3221226505 if len(runs) == 1 else 0
        tr._run_trainer = run
        tr.stop_file = None
        with mock.patch.object(llamacpp_trainer, "wait_for_vram") as wait:
            code, tries = None, 0
            while True:                              # the loop in train(), on its own
                code = tr._run_trainer([], {}, log, out)
                last = log.read_text(encoding="utf-8")
                last = last[last.rfind("\n=== "):]
                if code == 0 or not llamacpp_trainer.short_of_vram(last) or tries >= llamacpp_trainer.VRAM_RETRIES:
                    break
                tries += 1
                llamacpp_trainer.wait_for_vram()
        self.assertEqual(code, 0)
        self.assertEqual(len(runs), 2)
        wait.assert_called_once()


if __name__ == "__main__":
    unittest.main()
