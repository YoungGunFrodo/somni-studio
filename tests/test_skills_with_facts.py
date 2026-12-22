"""Skills on top of facts (2026-12-16): the first click on Sleep rebuilds the facts and then trains skills; the day's
failures loop runs when skill learning is on; the frozen facts adapter reaches every model the skills step loads."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import dpo_train
from somni_studio.somni import practice_night, sleep_entry


class SleepButtonTest(unittest.TestCase):
    def test_rebuild_night_then_skills(self):
        home = Path(tempfile.mkdtemp())
        (home / sleep_entry.REBUILD).write_text("why")
        with mock.patch.object(sleep_entry, "rebuild", return_value=0) as rb, \
                mock.patch.object(practice_night, "own_skills_on", return_value=True), \
                mock.patch.object(practice_night, "skills_after_sleep") as sk:
            sleep_entry.main(["--home", str(home)])
        rb.assert_called_once()
        sk.assert_called_once_with(str(home))

    def test_skills_learning_practises_the_days_failures(self):
        with mock.patch.object(practice_night, "practice_on", return_value=False), \
                mock.patch.object(practice_night, "own_skills_on", return_value=True), \
                mock.patch.object(practice_night, "skills_on", return_value=False), \
                mock.patch.object(practice_night, "practice_tonight") as pt:
            sleep_entry.prepare("h")
        pt.assert_called_once_with("h", failures=True)

    def test_practice_tonight_passes_failures(self):
        seen = {}

        def run(cmd, **kw):
            seen["cmd"] = cmd
            return mock.Mock(returncode=0, stdout="", stderr="")
        practice_night.practice_tonight("h", run=run, failures=True)
        self.assertIn("--failures", seen["cmd"])


class FrozenFactsTest(unittest.TestCase):
    def test_logprobs_load_the_facts_underneath(self):
        work = Path(tempfile.mkdtemp())
        seen = {}

        def fake_run(cmd, **kw):
            seen["cmd"] = cmd
            return mock.Mock(returncode=0, stdout=json.dumps({"i": 0, "logp": -1.0}) + "\n")
        with mock.patch.dict(os.environ, {"SOMNI_FROZEN_LORA": "facts.gguf"}), \
                mock.patch.object(dpo_train.subprocess, "run", fake_run):
            dpo_train.logprobs("m.gguf", "skills.gguf", [{"prompt": "p", "completion": "c"}], 512, work, "t")
        cmd = seen["cmd"]
        self.assertLess(cmd.index("facts.gguf"), cmd.index("skills.gguf"))   # facts underneath, skills on top


if __name__ == "__main__":
    unittest.main()


class FactsAdapterTest(unittest.TestCase):
    def test_newest_llamacpp_checkpoint_passed_waiting_or_adopted(self):
        import skills_night
        home = Path(tempfile.mkdtemp())
        ck = home / "checkpoints"
        for cid, f in (("ckpt-0001", "experts.pt"), ("ckpt-0002", "lora.gguf"), ("ckpt-0003", "lora.gguf")):
            (ck / cid / "adapter").mkdir(parents=True)
            (ck / cid / "adapter" / f).write_text("x")
        (ck / "registry.json").write_text(json.dumps({"active": "ckpt-0001", "candidates": {
            "ckpt-0001": {"status": "adopted"}, "ckpt-0002": {"status": "awaiting review", "passed": True},
            "ckpt-0003": {"status": "rejected"}}}))
        self.assertTrue(skills_night.facts_adapter(home).replace(chr(92), "/").endswith("ckpt-0002/adapter/lora.gguf"))


class NoLessonRulesTest(unittest.TestCase):
    def test_no_lesson_memories_with_skill_learning_on(self):
        from somni_studio.somni import hooks
        h = hooks.StudioHooks.__new__(hooks.StudioHooks)
        with mock.patch.object(practice_night, "own_skills_on", return_value=True), \
                mock.patch("somni_studio.engine.lessons.form") as form:
            h._lessons(mock.Mock(), mock.Mock(), 1)
        form.assert_not_called()


class NoTorchOnLlamaCppTest(unittest.TestCase):
    """2026-12-16 dry run: lookup reading answers fell back to loading the 9B in PyTorch on the RX 6800."""
    def test_reading_answers_use_the_backends_student(self):
        from sleepai.sleep import consolidation
        home = Path(tempfile.mkdtemp())
        student = mock.Mock()
        student.answer_many.return_value = [mock.Mock(text="It is 42.")]
        m = mock.Mock(value="42", key="thing/answer")
        e = mock.Mock(question="what is the answer?", context=[], answer="x")
        system = mock.Mock(home=home, student_factory=lambda: student)
        system.config.backend = "llamacpp"
        system.teacher = mock.Mock(base_reads=False)
        with mock.patch("sleepai.models.hf.HFStudent", side_effect=AssertionError("PyTorch load")), \
                mock.patch("sleepai.lookup.is_lookup", return_value=False):
            consolidation.base_reading_answers(system, [(e, m)])
        student.answer_many.assert_called_once()
        student.stop.assert_called_once()
