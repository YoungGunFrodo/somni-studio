"""models/hf.py use_answer_cache: a sleep stopped during its self-test gives the answers it already had again,
without the model, and asks the model only for the rest (the user, 2026-12-04: every step must be pausable)."""
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from tests.test_trainer_resume import tiny_model


class AnswerCacheTest(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
        self.dir = Path(tempfile.mkdtemp(prefix="sleepai-answers-"))
        self.base = tiny_model(self.dir / "base")
        if self.base is None:
            self.skipTest("no local Qwen3 tokenizer")

    def tearDown(self):
        from sleepai.models import hf
        hf.use_answer_cache(None)
        hf.clear_cache()
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_answers_survive_a_restart_and_only_new_questions_run(self):
        from sleepai.models import hf
        cache = self.dir / "answers.jsonl"
        hf.use_answer_cache(cache)
        student = hf.HFStudent(self.base, max_new_tokens=4, batch_size=2)
        first = [a.text for a in student.answer_many(["What is one?", "What is two?"])]
        self.assertEqual(len(cache.read_text(encoding="utf-8").splitlines()), 2)

        hf.use_answer_cache(cache)                       # the sleep is started again
        model, _ = hf._load(self.base, None)
        calls = []
        real = model.generate
        model.generate = lambda **kw: calls.append(kw["input_ids"].shape[0]) or real(**kw)
        try:
            again = [a.text for a in student.answer_many(["What is one?", "What is two?", "What is three?"])]
        finally:
            model.generate = real
        self.assertEqual(again[:2], first)
        self.assertEqual(calls, [1])                     # only the new question reached the model

    def test_another_adapter_is_another_model(self):
        from sleepai.models import hf
        a = self.dir / "a"
        a.mkdir()
        (a / "experts.pt").write_bytes(b"1")
        one = hf._model_identity(self.base, str(a))
        (a / "experts.pt").write_bytes(b"22")            # retrained
        self.assertNotEqual(one, hf._model_identity(self.base, str(a)))
        self.assertNotEqual(hf._answer_key(one, False, 8, "q"), hf._answer_key(one, True, 8, "q"))

    def test_a_cut_off_line_is_ignored(self):
        from sleepai.models import hf
        cache = self.dir / "answers.jsonl"
        cache.write_text('["k1", "one"]\n["k2", "tw', encoding="utf-8")
        hf.use_answer_cache(cache)
        self.assertEqual(hf._ANSWERS["known"], {"k1": "one"})


if __name__ == "__main__":
    unittest.main()
