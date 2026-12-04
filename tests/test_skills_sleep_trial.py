"""scripts/skills_sleep_trial.py: the trial sleeps on a copy of the home that names only itself."""
import json
import tempfile
import unittest
from pathlib import Path

import skills_sleep_trial as trial


class CopyTest(unittest.TestCase):
    def test_the_copy_names_itself_and_the_real_home_is_untouched(self):
        root = Path(tempfile.mkdtemp())
        home, copy = root / "data" / "home", root / "data" / "trial" / "home"
        (home / "checkpoints" / "ckpt-0001" / "adapter").mkdir(parents=True)
        config = {"home": str(home), "base_model": "D:\models\base", "sleep": {"epochs": 4}}
        registry = {"active": "ckpt-0001", "history": [{"id": "ckpt-0001", "dir": str(home / "checkpoints" / "ckpt-0001")}]}
        (home / "config.json").write_text(json.dumps(config), encoding="utf-8")
        (home / "checkpoints" / "registry.json").write_text(json.dumps(registry), encoding="utf-8")
        (home / "llama-server.log").write_text("big log")
        changed = trial.make_copy(home, copy)
        self.assertEqual(len(changed), 2)
        c = json.loads((copy / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(c["home"], str(copy))
        self.assertEqual(c["base_model"], "D:\models\base", "only the home's own paths move")
        reg = json.loads((copy / "checkpoints" / "registry.json").read_text(encoding="utf-8"))
        self.assertTrue(reg["history"][0]["dir"].startswith(str(copy)))
        self.assertFalse((copy / "llama-server.log").exists())
        self.assertEqual(json.loads((home / "config.json").read_text(encoding="utf-8")), config, "the real home as it was")
        self.assertEqual(trial.make_copy(home, copy), [], "run again: nothing left to change")


if __name__ == "__main__":
    unittest.main()


class StudioUnloadedTest(unittest.TestCase):
    def test_waits_until_studio_says_unloaded(self):
        states = iter(["loading", "ready", "unloaded"])
        calls = []

        def api(path, method="GET"):
            calls.append((path, method))
            return {} if method == "POST" else {"state": next(states)}
        self.assertTrue(trial.studio_unloaded(api=api, sleep=lambda s: None))
        self.assertEqual(calls[0], ("/engine/unload", "POST"))
        self.assertEqual(len([c for c in calls if c[0] == "/engine"]), 3)

    def test_no_studio_is_nothing_on_the_card(self):
        def api(path, method="GET"):
            raise OSError("refused")
        self.assertTrue(trial.studio_unloaded(api=api, sleep=lambda s: None))


class NightTest(unittest.TestCase):
    def test_the_night_window_from_the_copy_config(self):
        copy = Path(tempfile.mkdtemp())
        (copy / "config.json").write_text(json.dumps({"sleep": {"nightly_start_hour": 1, "nightly_end_hour": 7}}))
        saved, trial.COPY = trial.COPY, copy
        try:
            self.assertEqual([h for h in range(24) if trial.in_night(h)], [1, 2, 3, 4])
        finally:
            trial.COPY = saved
