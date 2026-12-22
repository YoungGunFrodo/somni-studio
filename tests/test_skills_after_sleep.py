"""The skills step after a sleep: the sleep's models let go first, and a failed facts adapter is never built on."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock


class ReleaseTest(unittest.TestCase):
    def test_release_all_stops_every_holder(self):
        from sleepai import gpu
        stopped = []
        with mock.patch.dict(gpu._release, {"a": lambda: stopped.append("a"), "b": lambda: stopped.append("b")},
                             clear=True):
            gpu.acquire("a")
            stopped.clear()             # acquiring "a" released "b"
            gpu.release_all()
            self.assertEqual(sorted(stopped), ["a", "b"])
            self.assertIsNone(gpu.owner())

    def test_skills_step_releases_before_it_starts(self):
        from somni_studio.somni import practice_night
        order = []

        class Done:
            returncode, stdout, stderr = 0, "", ""
        with mock.patch("sleepai.gpu.release_all", lambda: order.append("release")), \
                mock.patch.object(practice_night, "mark", lambda **k: None):
            practice_night.skills_after_sleep("x", run=lambda *a, **k: order.append("run") or Done())
        self.assertEqual(order, ["release", "run"])


class FactsAdapterTest(unittest.TestCase):
    def test_failed_candidate_is_skipped(self):
        import sys
        sys.path.insert(0, "scripts")
        from skills_night import facts_adapter
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            for cid in ("ckpt-0001", "ckpt-0002"):
                (home / "checkpoints" / cid / "adapter").mkdir(parents=True)
                (home / "checkpoints" / cid / "adapter" / "lora.gguf").write_bytes(b"x")
            reg = {"active": "ckpt-0001", "candidates": {
                "ckpt-0001": {"status": "adopted", "passed": True},
                "ckpt-0002": {"status": "awaiting review", "passed": False}}}
            (home / "checkpoints" / "registry.json").write_text(json.dumps(reg), encoding="utf-8")
            self.assertIn("ckpt-0001", facts_adapter(home))
            reg["candidates"]["ckpt-0002"]["passed"] = True
            (home / "checkpoints" / "registry.json").write_text(json.dumps(reg), encoding="utf-8")
            self.assertIn("ckpt-0002", facts_adapter(home))



class FactsFailedTest(unittest.TestCase):
    def _home(self, cands):
        import json, tempfile
        d = Path(tempfile.mkdtemp())
        (d / "checkpoints").mkdir()
        (d / "checkpoints" / "registry.json").write_text(json.dumps({"active": "ckpt-0001", "candidates": cands}))
        return str(d)

    def test_failed_new_facts_skip_skills(self):
        from somni_studio.somni import practice_night as pn
        home = self._home({"ckpt-0001": {"status": "adopted", "passed": True, "created_at": 1},
                           "ckpt-0002": {"status": "awaiting review", "passed": False, "created_at": 2}})
        ran = []
        self.assertFalse(pn.skills_after_sleep(home, run=lambda *a, **k: ran.append(1)))
        self.assertEqual(ran, [])

    def test_passed_or_no_new_facts_run_skills(self):
        from somni_studio.somni import practice_night as pn
        for cands in ({"ckpt-0002": {"status": "awaiting review", "passed": True, "created_at": 2}},
                      {"ckpt-0001": {"status": "adopted", "passed": True, "created_at": 1},
                       "ckpt-0002": {"status": "rejected", "passed": False, "created_at": 2}}):
            self.assertFalse(pn.facts_failed_tonight(self._home(cands)))

if __name__ == "__main__":
    unittest.main()
