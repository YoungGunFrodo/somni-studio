"""models/experts.py ExpertTrainer, on a tiny random model (CPU, seconds): progress saved every few seconds, a stop
file stops it cleanly, and running it again goes on from the save (added in Somni Studio's copy, 2026-12-02)."""
import contextlib
import io
import os
import shutil
import tempfile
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


class ResumeTest(unittest.TestCase):
    def setUp(self):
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
