"""models/experts.py ExpertTrainer, on a tiny random model (CPU, seconds): progress saved every few seconds, a stop
file stops it cleanly, and running it again goes on from the save (added in Somni Studio's copy, 2026-12-02)."""
import contextlib
import io
import os
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path

TOKENIZER = os.environ.get("SOMNI_TEST_TOKENIZER", "Qwen/Qwen3-0.6B")


def tiny_model(folder: Path) -> str | None:
    """A 2-layer Qwen3 with random weights and the real tokenizer, saved where ExpertTrainer can load it."""
    try:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
        cfg = AutoConfig.from_pretrained(TOKENIZER, local_files_only=True)
    except Exception:  # noqa: BLE001 - no local tokenizer: skipped
        return None
    cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size = 2, 64, 128
    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim = 2, 1, 32
    cfg.max_window_layers = 2
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = cfg.layer_types[:2]
    AutoModelForCausalLM.from_config(cfg).save_pretrained(folder)
    tok.save_pretrained(folder)
    return str(folder)


def ignore_pc_load(test: unittest.TestCase) -> None:
    """The trainer pauses while the real PC is short on memory (ResourceGovernor.wait_if_pc_busy); a test must not
    depend on what else this PC is doing (it waited forever while a sleep was training, 2026-12-22)."""
    from unittest import mock
    from sleepai.resources import ResourceGovernor
    patcher = mock.patch.object(ResourceGovernor, "wait_if_pc_busy", lambda self: None)
    patcher.start()
    test.addCleanup(patcher.stop)


class ResumeTest(unittest.TestCase):
    def setUp(self):
        ignore_pc_load(self)
        self.dir = Path(tempfile.mkdtemp(prefix="sleepai-resume-"))
        self.base = tiny_model(self.dir / "base")
        if self.base is None:
            self.skipTest("no local Qwen3 tokenizer")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def train(self, out: Path, **settings):
        from sleepai.models.base import TrainingExample
        from sleepai.models.experts import ExpertTrainer

        class Student:
            adapter_dir = None
        trainer = ExpertTrainer(self.base, str(out), gated=False, route=False, max_len=64, batch_size=2, seed=1)
        for k, v in settings.items():
            setattr(trainer, k, v)
        examples = [TrainingExample(f"what is item {i}?", f"item {i} is {i * 7}.") for i in range(120)]
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            try:
                trainer.train(Student(), examples, epochs=1, from_base=True, out_name="t")
                stopped = None
            except Exception as exc:  # noqa: BLE001 - ResumableStop is what a stop raises
                stopped = exc
        return printed.getvalue(), stopped

    def test_saves_often_stops_on_request_and_resumes(self):
        from sleepai.resources import ResumableStop
        out = self.dir / "out"
        stop = self.dir / "STOP"
        log, stopped = self.train(out, save_every_s=1e-9, stop_file=stop)
        self.assertIsNone(stopped, log[-500:])
        self.assertIn("[resumable] progress saved at step 20", log)
        stop.write_text("x")
        log, stopped = self.train(self.dir / "out2", stop_file=stop)
        self.assertIsInstance(stopped, ResumableStop)
        self.assertIn("asked to stop", log)
        self.assertTrue(any((self.dir / "out2").rglob("resume.pt")), "progress saved before stopping")
        stop.unlink()
        log, stopped = self.train(self.dir / "out2", stop_file=stop)
        self.assertIsNone(stopped)
        self.assertIn("[train] resumed at step 0/", log)

    def test_finish_ends_early_with_an_adapter_and_the_rest_goes_on_later(self):
        from sleepai.resources import ResumableStop
        out = self.dir / "early"
        stop = self.dir / "STOP"
        stop.write_text("x")                                    # paused at its first check, progress saved
        log, stopped = self.train(out, stop_file=stop, save_every_s=1e-9)
        self.assertIsInstance(stopped, ResumableStop, log[-500:])
        stop.unlink()
        (self.dir / "FINISH").write_text("x")                   # finish asked for while it was paused: kept
        log, stopped = self.train(out, stop_file=stop)
        self.assertIsNone(stopped, log[-500:])
        self.assertIn("asked to finish", log)
        self.assertTrue(any(out.rglob("continue.pt")), "the place to go on from is kept")
        self.assertFalse((self.dir / "FINISH").exists(), "FINISH is used up, so the next run trains the rest")
        log, stopped = self.train(out, stop_file=stop)
        self.assertIsNone(stopped, log[-500:])
        self.assertIn("going on with a run that was finished early", log)
        self.assertFalse(any(out.rglob("continue.pt")), "the rest is trained: nothing left to go on with")

    def test_a_finish_left_from_before_is_not_for_a_new_run(self):
        (self.dir / "FINISH").write_text("x")
        log, stopped = self.train(self.dir / "fresh", stop_file=self.dir / "STOP")
        self.assertIsNone(stopped, log[-500:])
        self.assertIn("left from before this run: removed", log)
        self.assertNotIn("asked to finish", log)

    def test_the_gpu_rests_now_and_then(self):
        log, stopped = self.train(self.dir / "rest", rest_every_s=1e-9, rest_s=0.01)
        self.assertIsNone(stopped, log[-500:])
        self.assertIn("resting the GPU", log)

    def test_a_rest_still_sees_a_pause(self):
        stop = self.dir / "STOP"
        timer = threading.Timer(2.0, lambda: stop.write_text("x"))     # the pause comes during the rest
        timer.start()
        t0 = time.time()
        try:
            log, stopped = self.train(self.dir / "restpause", stop_file=stop, rest_every_s=1e-9, rest_s=60)
        finally:
            timer.cancel()
            timer.join()
        self.assertIsNotNone(stopped, log[-500:])
        self.assertLess(time.time() - t0, 50, "the 60 s rest did not wait out the pause")

    def test_the_rest_setting_is_read_safely(self):
        try:                                                    # a Studio setting: only where Studio is
            from somni_studio.somni.resumable import rest_setting, REST
        except ImportError:
            self.skipTest("somni_studio is not importable here")
        default = tuple(float(x) for x in REST.split(":"))
        for raw, want in (("0", (0.0, 0.0)), ("0:0", (0.0, 0.0)), ("600:30", (600.0, 30.0)),
                          ("", default), ("1:2:3", default), ("x", default)):
            os.environ["SOMNI_TRAIN_REST"] = raw
            try:
                self.assertEqual(rest_setting(), want, raw)
            finally:
                del os.environ["SOMNI_TRAIN_REST"]

    def test_the_trained_model_is_released_when_training_ends(self):
        # On the GPU a dropped model stayed allocated (reference cycles; 2026-12-03 a night ran out of VRAM at the
        # evaluation). A tiny CPU model is collected anyway, so what is checked is that training ends by releasing
        # its model, and that a released model holds no real weights.
        from sleepai.models import experts
        seen = []
        plain = experts.release

        def spy(model):
            plain(model)
            seen.append(all(p.device.type == "meta" for p in model.parameters()))
        experts.release = spy
        try:
            log, stopped = self.train(self.dir / "freed")
        finally:
            experts.release = plain
        self.assertIsNone(stopped, log[-500:])
        self.assertEqual(seen, [True])

    def test_the_defaults_are_as_before(self):
        from sleepai.models.experts import ExpertTrainer
        t = ExpertTrainer(self.base, str(self.dir / "o"))
        self.assertEqual((t.save_every_s, t.stop_file, t.min_free_gb), (None, None, 3.0))


if __name__ == "__main__":
    unittest.main()
