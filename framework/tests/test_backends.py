"""Training backends: the sleep picks the one that suits the machine (sleepai/models/backends.py)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from sleepai.config import Config
from sleepai.models import backends
from sleepai.models.backends import Hardware, choose


def cfg(tmp, **kw):
    c = Config(home=str(tmp), trainer="auto", base_model=str(Path(tmp) / "model"))
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def llamacpp_files(tmp):
    paths = {}
    for k in ("llamacpp_trainer", "llamacpp_server", "gguf_model"):
        p = Path(tmp) / f"{k}.bin"
        p.write_text("x")
        paths[k] = str(p)
    return paths


class ChooseTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        (Path(self.tmp) / "model").mkdir()
        (Path(self.tmp) / "model" / "config.json").write_text(json.dumps({"layer_types": ["full_attention"]}))
        self.torch = mock.patch.object(backends, "_torch_available", return_value=(True, ""))
        self.torch.start()
        for b in backends.REGISTRY.values():           # registered with the original function
            if b.name in ("experts", "peft"):
                b.available = backends._torch_available

    def tearDown(self):
        self.torch.stop()
        for b in backends.REGISTRY.values():
            if b.name in ("experts", "peft"):
                b.available = backends._torch_available

    def linear(self):
        (Path(self.tmp) / "model" / "config.json").write_text(json.dumps(
            {"layer_types": ["linear_attention", "full_attention"]}))

    def test_nvidia_takes_pytorch_experts(self):
        hw = Hardware("Windows", ["NVIDIA GeForce RTX 3090"], "cuda", "sm_86")
        b, why = choose(cfg(self.tmp, **llamacpp_files(self.tmp)), hw)
        self.assertEqual(b.name, "experts")
        self.assertIn("llamacpp 60", why)

    def test_amd_windows_linear_attention_takes_vulkan(self):
        self.linear()
        hw = Hardware("Windows", ["AMD Radeon RX 6800"], "rocm", "gfx1030")
        b, why = choose(cfg(self.tmp, **llamacpp_files(self.tmp)), hw)
        self.assertEqual(b.name, "llamacpp")
        self.assertIn("experts 0", why)

    def test_amd_windows_without_vulkan_trainer_refuses_the_crashing_combination(self):
        self.linear()
        hw = Hardware("Windows", ["AMD Radeon RX 6800"], "rocm", "gfx1030")
        with self.assertRaises(RuntimeError) as e:
            choose(cfg(self.tmp), hw)
        self.assertIn("not set up", str(e.exception))

    def test_amd_linux_prefers_vulkan_then_pytorch(self):
        self.linear()
        hw = Hardware("Linux", ["AMD Radeon RX 6800"], "rocm", "gfx1030")
        b, _ = choose(cfg(self.tmp, **llamacpp_files(self.tmp)), hw)
        self.assertEqual(b.name, "llamacpp")             # Vulkan 95 vs ROCm on Linux 90: both work, Vulkan first
        hw = Hardware("Linux", ["AMD Radeon RX 6800"], "rocm", "gfx1030")
        b, _ = choose(cfg(self.tmp), hw)                 # no Vulkan trainer set up: PyTorch
        self.assertEqual(b.name, "experts")

    def test_named_trainer_is_used_as_asked(self):
        hw = Hardware("Windows", ["AMD Radeon RX 6800"], "rocm", "gfx1030")
        b, why = choose(cfg(self.tmp, trainer="peft"), hw)
        self.assertEqual((b.name, why), ("peft", "peft: named in the config"))
        with self.assertRaises(ValueError):
            choose(cfg(self.tmp, trainer="nope"), hw)

    def test_a_fork_can_add_a_backend(self):
        hw = Hardware("Linux", ["Some NPU"], "", "")
        mine = backends.TrainingBackend("mine", lambda c: (True, ""), lambda h, c: (200, "best here"),
                                        lambda c: ("trainer", lambda: "student"))
        backends.register(mine)
        try:
            b, _ = choose(cfg(self.tmp), hw)
            self.assertEqual(b.name, "mine")
        finally:
            backends.REGISTRY.pop("mine")

    def test_vendor(self):
        self.assertEqual(Hardware("Windows", ["AMD Radeon RX 6800", "AMD Radeon(TM) Graphics"]).vendor, "amd")
        self.assertEqual(Hardware("Linux", ["Intel Arc A770"]).vendor, "intel")
        self.assertEqual(Hardware("Linux", []).vendor, "")


class ExpertScheduleTest(unittest.TestCase):
    def test_always_on_experts_get_the_gentle_recipe_gated_ones_keep_theirs(self):
        from sleepai.models import backends, experts
        made = []

        class FakeTrainer:
            def __init__(self, *a, **k):
                self.lr, self.schedule = 2e-4, None
                made.append(self)
        with mock.patch.object(experts, "ExpertTrainer", FakeTrainer), \
                mock.patch("sleepai.models.hf.HFStudent", object):
            tmp = tempfile.mkdtemp()
            backends._build_experts(cfg(tmp))
            backends._build_experts(cfg(tmp, expert_gate=True))
        self.assertEqual((made[0].lr, made[0].schedule), (1e-4, ("linear", 0.05)))
        self.assertEqual((made[1].lr, made[1].schedule), (2e-4, None))

    def test_lr_at(self):
        from sleepai.models.experts import ExpertTrainer
        t = ExpertTrainer.__new__(ExpertTrainer)
        t.lr, t.schedule = 1e-4, None
        self.assertEqual(t.lr_at(50, 100), 1e-4)
        t.schedule = ("linear", 0.05)
        self.assertAlmostEqual(t.lr_at(0, 100), 1e-4 / 5)          # warming up over 5 steps
        self.assertAlmostEqual(t.lr_at(4, 100), 1e-4)
        self.assertAlmostEqual(t.lr_at(5, 100), 1e-4)              # then down linearly
        self.assertAlmostEqual(t.lr_at(99, 100), 1e-4 / 95)


class LlamaCppTrainerTest(unittest.TestCase):
    def test_command_weights_and_result(self):
        from sleepai.models.base import TrainingExample
        from sleepai.models.llamacpp_trainer import LlamaCppTrainer
        tmp = tempfile.mkdtemp()
        c = cfg(tmp, llamacpp_device="Vulkan0", **llamacpp_files(tmp))
        t = LlamaCppTrainer(c)

        class Tok:
            eos_token = "<eos>"

            def __call__(self, text, add_special_tokens=False):
                return mock.Mock(input_ids=text.split())
        t._tok = Tok()
        seen = {}

        class Proc:
            def __init__(self, cmd, stdout, stderr, env):
                seen["cmd"], seen["env"] = cmd, env
                out = Path(cmd[cmd.index("--output-adapter") + 1])
                out.write_text("gguf")
                stdout.write("train: [1/1] data=2/2 loss=0.5\n")
                self.returncode, self.pid = 0, 1

            def poll(self):
                return 0

        prev = Path(tmp) / "prev"
        prev.mkdir()
        (prev / "lora.gguf").write_text("old")
        student = mock.Mock(adapter_dir=str(prev))
        examples = [TrainingExample("q one", "a", weight=1.0), TrainingExample("q two", "b", weight=-0.5)]
        with mock.patch("sleepai.models.peft_trainer.fit_context", lambda tok, ex, n: ex.question + " "), \
                mock.patch("subprocess.Popen", Proc), mock.patch("sleepai.gpu.acquire"):
            res = t.train(student, examples, epochs=1)
        cmd = seen["cmd"]
        self.assertEqual(cmd[cmd.index("--lora") + 1], str(prev / "lora.gguf"))     # goes on from last night
        self.assertEqual(cmd[cmd.index("-dev") + 1], "Vulkan0")
        self.assertEqual(seen["env"]["SOMNI_VAL_SPLIT"], "0")
        # The always-on facts recipe (llamacpp_trainer.py): lr 1e-4, linear decay, 5% warmup, 4-example steps.
        self.assertEqual(cmd[cmd.index("--learning-rate") + 1], "0.0001")
        self.assertEqual(cmd[cmd.index("--lr-scheduler") + 1], "linear")
        self.assertEqual(cmd[cmd.index("--warmup-ratio") + 1], "0.05")
        self.assertEqual(seen["env"]["SOMNI_ACCUM"], "4")
        rows = [json.loads(x) for x in Path(cmd[cmd.index("-f") + 1]).read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["weight"] for r in rows], [1.0, -0.5])
        self.assertTrue(rows[0]["completion"].endswith("<eos>"))
        self.assertEqual(res["loss"], 0.5)
        self.assertEqual(student.adapter_dir, res["adapter"])
        # A rebuild starts from the base model: no --lora.
        with mock.patch("sleepai.models.peft_trainer.fit_context", lambda tok, ex, n: ex.question + " "), \
                mock.patch("subprocess.Popen", Proc), mock.patch("sleepai.gpu.acquire"):
            t.train(mock.Mock(adapter_dir=str(prev)), examples, epochs=1, from_base=True)
        self.assertNotIn("--lora", seen["cmd"])

class ProcessorTrainingTest(unittest.TestCase):
    """No GPU for PyTorch: a real model is never trained on the processor (2026-12-20)."""

    def _suit(self, gb):
        from types import SimpleNamespace
        from unittest import mock
        from sleepai.models import backends
        hw = backends.Hardware("Windows", ["NVIDIA GeForce RTX 3060"], "", "")
        with mock.patch.object(backends, "weights_gb", return_value=gb):
            return backends._experts_suit(hw, SimpleNamespace(base_model="some/model"))

    def test_a_real_model_is_ruled_out(self):
        score, why = self._suit(18.0)
        self.assertEqual(score, 0)
        self.assertIn("too big", why)

    def test_a_small_or_unknown_model_may_use_it(self):
        self.assertEqual(self._suit(0.5)[0], 5)
        self.assertEqual(self._suit(None)[0], 5)

    def test_weights_of_a_local_folder(self):
        import tempfile
        from pathlib import Path
        from sleepai.models.backends import weights_gb
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "model.safetensors").write_bytes(b"0" * 1000)
            self.assertAlmostEqual(weights_gb(d), 1e-6)


if __name__ == "__main__":
    unittest.main()


class ShuffledPassesTest(unittest.TestCase):
    def test_each_pass_has_every_example_in_its_own_order(self):
        from sleepai.models.llamacpp_trainer import shuffled_passes
        lines = [f"{i}\n" for i in range(40)]
        out = shuffled_passes(lines, 4, "run")
        self.assertEqual(len(out), 160)
        passes = [out[i * 40:(i + 1) * 40] for i in range(4)]
        for p in passes:
            self.assertEqual(sorted(p), sorted(lines))
        self.assertNotEqual(passes[0], lines)
        self.assertNotEqual(passes[0], passes[1])

    def test_same_data_same_file(self):
        from sleepai.models.llamacpp_trainer import shuffled_passes
        lines = [f"{i}\n" for i in range(20)]
        self.assertEqual(shuffled_passes(lines, 2, "a"), shuffled_passes(list(lines), 2, "a"))
