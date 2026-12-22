"""sim_days rounds mode (2026-12-12): same requests every round, did-it-take from the next round's tries, resumable."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import sim_days


def tries(ids_rates, n=4):
    out = []
    for i, wins in ids_rates.items():
        for k in range(n):
            ok = k < wins
            out.append({"id": i, "passed": ok, "kept": ok, "calls": ["find_tools", "file_read"] if ok else ["find_tools"]})
    return out


class RoundsTest(unittest.TestCase):
    def test_tool_use_counts_names_and_dicts(self):
        t = [{"id": "a", "passed": 1, "calls": ["find_tools", "file_read"]}, {"id": "b", "passed": 0, "calls": ["find_tools"]},
             {"id": "c", "passed": 0, "calls": [{"name": "web_search"}]}, {"id": "d", "passed": 0, "calls": []}]
        self.assertEqual(sim_days.table(t)["used_a_tool"], [2, 4])

    def test_rounds(self):
        tmp = Path(tempfile.mkdtemp())
        a = SimpleNamespace(name="t", rounds=2, round_tries=4, work=str(tmp), lr=1e-4, ctx=3072, skip_pad=True,
                            model="m.gguf", method="reward")
        (tmp / "probe-validated.json").write_text("{}")
        r = {"before": {"all": [1, 2]}}
        practice_calls, trained = [], []
        per_round = [{"tf-a": 2, "tf-b": 4, "tf-c": 0}, {"tf-a": 4, "tf-b": 4, "tf-c": 1}]

        def practise(name, files, temps, only, lora, extra=()):
            if name.endswith("-retry"):                  # the retries: own tests (RetryTest)
                return []
            practice_calls.append((name, len(temps), only, lora))
            return tries(per_round[len(practice_calls) - 1])

        def measure(label, lora):
            return {"all": [3, 4], "tool": [1, 2], "plain": [1, 1], "cannot": [1, 1], "used_a_tool": [1, 4]}

        def run(cmd, log, **kw):
            text = " ".join(map(str, cmd))
            if "reward_dataset.py" in text:
                out = Path(cmd[cmd.index("--out") + 1])
                out.write_text(json.dumps({"prompt": "p", "completion": "c", "weight": 0.5}) + "\n" +
                               json.dumps({"prompt": "p", "completion": "d", "weight": -0.5}) + "\n")
            if "train_lora.py" in text:
                trained.append(cmd)
                out = Path(cmd[cmd.index("--out") + 1])
                out.mkdir(parents=True, exist_ok=True)
                (out / "lora.gguf").write_text("x")
                (out / "train.log").write_text("ok")
            if "probe_actions.py" in text:
                return "...\nPASS\n"
            return ""
        with mock.patch.object(sim_days.jobs, "run", run), mock.patch.object(sim_days.jobs, "wait_for_gpu"):
            sim_days.rounds(a, r, lambda: None, practise, measure, "base")
        self.assertEqual([c[2] for c in practice_calls], [[], []])           # every request, every round
        self.assertEqual(practice_calls[0][3], [])                           # round 1: the base model
        self.assertTrue(practice_calls[1][3][0].endswith("r1\\train\\lora.gguf") or
                        practice_calls[1][3][0].endswith("r1/train/lora.gguf"))
        self.assertIn("--from-adapter", trained[1])                          # round 2 goes on from round 1
        self.assertIn("--skip-pad", trained[0])
        self.assertEqual(r["rounds"]["2"]["took"], {"requests": 1, "before": [2, 4], "now": [4, 4]})
        # Resumable: a rerun does nothing more.
        n = len(practice_calls)
        with mock.patch.object(sim_days.jobs, "run", run), mock.patch.object(sim_days.jobs, "wait_for_gpu"):
            sim_days.rounds(a, r, lambda: None, practise, measure, "base")
        self.assertEqual(len(practice_calls), n)


class GatesTest(unittest.TestCase):
    """2026-12-12: checks are gates in the code, not intentions."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.a = SimpleNamespace(name="g", rounds=2, round_tries=4, work=str(self.tmp), lr=1e-4, ctx=3072,
                                 skip_pad=True, fwd_prompt=True, model="m.gguf", method="wins")
        self.r = {"before": {"all": [1, 2]}}
        self.trained, self.measured, self.data_cmds, self.practised = [], [], [], []
        self.probe_text = "...\nPASS\n"
        self.over_ctx = 0
        cov = mock.patch.object(sim_days, "MIN_COVERAGE", 0.0)   # the fakes write no tries files; gate tested below
        cov.start()
        self.addCleanup(cov.stop)

    def practise(self, name, files, temps, only, lora, extra=()):
        self.practised.append((name, only, list(extra)))
        return [] if name.endswith("-retry") else tries({"tf-a": 2, "tf-b": 4, "tf-c": 0})

    def measure(self, label, lora):
        self.measured.append(lora)
        return {"all": [3, 4], "tool": [1, 2], "plain": [1, 1], "cannot": [1, 1], "used_a_tool": [1, 4]}

    def fake_run(self, cmd, log, **kw):
        text = " ".join(map(str, cmd))
        if "reward_dataset.py" in text:
            self.data_cmds.append(cmd)
            out = Path(cmd[cmd.index("--out") + 1])
            out.write_text(json.dumps({"prompt": "p", "completion": "c", "weight": 1.0}) + "\n")
            out.with_suffix(".audit.json").write_text(json.dumps({"examples": 1, "over_ctx": self.over_ctx}))
        if "train_lora.py" in text:
            self.trained.append(cmd)
            out = Path(cmd[cmd.index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "lora.gguf").write_text("x")
            (out / "train.log").write_text("ok")
        if "probe_actions.py" in text:
            return self.probe_text
        return ""

    def go(self):
        with mock.patch.object(sim_days.jobs, "run", self.fake_run), mock.patch.object(sim_days.jobs, "wait_for_gpu"):
            sim_days.rounds(self.a, self.r, lambda: None, self.practise, self.measure, "base")

    def test_no_training_until_the_probe_is_validated(self):
        import skills_train
        with mock.patch.object(skills_train, "SHIPPED_VALIDATION", self.tmp / "none.json"):
            with self.assertRaises(SystemExit) as e:
                self.go()
            self.assertIn("not validated", str(e.exception))
            self.assertEqual(self.trained, [])
            # a validation of older rules does not count either
            (self.tmp / "probe-validated.json").write_text('{"rules": 0}')
            self.assertFalse(skills_train.probe_validated(self.tmp))
        self.assertTrue(skills_train.probe_validated(), "the validation shipped with Studio counts")

    def test_too_many_long_examples_stop_before_training(self):
        (self.tmp / "probe-validated.json").write_text("{}")
        self.over_ctx = 1
        with self.assertRaises(SystemExit) as e:
            self.go()
        self.assertIn("longer than", str(e.exception))
        self.assertEqual(self.trained, [])

    def test_a_broken_adapter_is_never_measured(self):
        (self.tmp / "probe-validated.json").write_text("{}")
        self.probe_text = "...\nFAIL\n"
        with self.assertRaises(SystemExit) as e:
            self.go()
        self.assertIn("broken", str(e.exception))
        self.assertEqual(len(self.trained), 1)
        self.assertEqual(self.measured, [])

    def test_too_few_distinct_wins_stop_before_training(self):
        (self.tmp / "probe-validated.json").write_text("{}")
        with mock.patch.object(sim_days, "MIN_COVERAGE", 0.5), \
                mock.patch.object(sim_days, "tries_of", lambda name: []):
            with self.assertRaises(SystemExit) as e:
                self.go()
        self.assertIn("unaided wins on only 0", str(e.exception))
        self.assertEqual(self.trained, [])

    def test_wins_recipe_from_the_original_model_every_round(self):
        (self.tmp / "probe-validated.json").write_text("{}")
        self.go()
        self.assertEqual(len(self.trained), 2)
        for cmd in self.trained:
            self.assertNotIn("--from-adapter", cmd)                          # STaR: from the original model
            self.assertIn("--fwd-prompt", cmd)
        r1, r2 = self.trained
        self.assertEqual(r1[r1.index("--lr") + 1], "4e-05")
        self.assertEqual(r1[r1.index("--accum") + 1], "8")
        self.assertEqual(r2[r2.index("--lr") + 1], "4e-05")                # STaR: the same settings every round
        self.assertEqual(r2[r2.index("--accum") + 1], "8")
        wins_cmds = [c for c in self.data_cmds if "wins" in c]
        d2 = wins_cmds[1]
        files = [f for f in d2[d2.index("--tries") + 1: d2.index("--ids-from")] if not f.endswith("-retry.partial.jsonl")]
        self.assertTrue(files[0].endswith("own-g-r2.partial.jsonl") and files[1].endswith("own-g-r1.partial.jsonl"))
        self.assertTrue(any(f.endswith("own-g-r1-retry.partial.jsonl") for f in d2))     # retried wins train too
        # failures are retried with the note, only the ones never solved
        retries = [p for p in self.practised if p[0].endswith("-retry")]
        self.assertEqual(retries[0][1], ["tf-c"])
        self.assertIn("--feedback", retries[0][2])
        # stage 2 built pairs from the round's tries (one pair here: below MIN_PAIRS, so the wins adapter is used)
        self.assertTrue(any("pairs" in c for c in self.data_cmds))
        self.assertIn("skipped", self.r["rounds"]["1"]["stage2"])
        self.assertEqual(len(self.measured), 2)


if __name__ == "__main__":
    unittest.main()
