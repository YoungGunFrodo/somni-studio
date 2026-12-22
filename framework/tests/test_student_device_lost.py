"""The student's server start retries a Vulkan lost device, and only that."""
import tempfile, unittest
from pathlib import Path
from unittest import mock

from sleepai.models import llamacpp_student as ls


class _Proc:
    def __init__(self, code): self.code = code
    def poll(self): return self.code


def _student(home):
    s = ls.LlamaCppStudent.__new__(ls.LlamaCppStudent)
    s.config = mock.Mock(home_path=home, llamacpp_server="srv", gguf_model="m.gguf", llamacpp_device="")
    s.adapter_dir, s._proc, s._served, s._gpu_name = None, None, None, "t"
    return s


class DeviceLostTest(unittest.TestCase):
    def run_starts(self, outputs):
        home = tempfile.mkdtemp()
        log = Path(home) / "llamacpp-student.log"
        calls = []

        def popen(cmd, stdout, stderr):
            text = outputs[len(calls)]
            calls.append(cmd)
            stdout.write(text); stdout.flush()
            return _Proc(1 if text else None)

        class _Ok:
            status = 200
            def __enter__(self): return self
            def __exit__(self, *a): return False

        s = _student(home)
        with mock.patch.object(ls.subprocess, "Popen", popen), \
             mock.patch.object(ls.urllib.request, "urlopen", lambda *a, **k: _Ok()), \
             mock.patch.object(ls.time, "sleep", lambda *_: None), \
             mock.patch("sleepai.gpu.acquire"), mock.patch.object(s, "stop"):
            try:
                s._start()
                return len(calls), None
            except RuntimeError as e:
                return len(calls), e

    def test_lost_device_is_retried(self):
        n, err = self.run_starts(["E vk::PhysicalDevice::createDevice: ErrorDeviceLost\n", ""])
        self.assertIsNone(err); self.assertEqual(n, 2)

    def test_gives_up_after_retries(self):
        n, err = self.run_starts(["ErrorDeviceLost\n"] * (ls.DEVICE_LOST_RETRIES + 1))
        self.assertIsInstance(err, ls.DeviceLost); self.assertEqual(n, ls.DEVICE_LOST_RETRIES + 1)

    def test_other_failures_are_not_retried(self):
        n, err = self.run_starts(["error loading model: file not found\n", ""])
        self.assertIsInstance(err, RuntimeError); self.assertNotIsInstance(err, ls.DeviceLost); self.assertEqual(n, 1)


if __name__ == "__main__":
    unittest.main()
