"""The sleep journal: a stopped sleep resumes after its last finished stage, and only when it would
learn exactly the same thing."""
from unittest import mock

from sleepai.sleep import journal as J
from sleepai.sleep import pipeline
from sleepai.sleep.consolidation import ConsolidationResult
from sleepai.sleep.dreaming import DreamResult
from tests.helpers import TempDirCase, fact, toy_system


class Stop(Exception):
    """The GPU is wanted elsewhere: the sleep process is stopped mid-stage."""


class JournalTest(TempDirCase):
    def setUp(self):
        super().setUp()
        self.system, _ = toy_system(self.tmp, dreaming=True)
        self.ids = [self.system.store.insert(fact(f"server-n{i}/port", str(8000 + i))).id for i in range(3)]
        self.system.trainer.name_prefix = None        # a trainer whose folders are on disk
        self.system.trainer.runs, self.system.trainer._sleep_dirs = 0, set()
        self.adapter = self.tmp / "adapters" / "experts-x-000"
        self.adapter.mkdir(parents=True)
        self.calls = []

    def consolidation(self, system, sleep_no, rng, *a, **k):
        self.calls.append("consolidation")
        student = system.load_student(system.registry.active)
        student.adapter_dir = str(self.adapter)
        system.trainer.runs += 1
        system.trainer._sleep_dirs = {str(self.adapter)}
        return student, ConsolidationResult(new_memories=list(self.ids))

    def dreaming(self, fail=False):
        def run(system, student, learned, rng, day=0, **_kw):
            self.calls.append("dreaming")
            if fail:
                raise Stop()
            self.dreamt_with = (getattr(student, "adapter_dir", None), set(system.trainer._sleep_dirs),
                                system.trainer.runs)
            return DreamResult(attempts=4, passed=3)
        return run

    def sleep(self, dream_fails=False):
        with mock.patch.object(pipeline, "run_consolidation", self.consolidation), \
                mock.patch.object(pipeline, "run_dreaming", self.dreaming(dream_fails)):
            return pipeline.run_sleep(self.system, day=0)

    def test_a_stopped_sleep_skips_the_finished_training(self):
        with self.assertRaises(Stop):
            self.sleep(dream_fails=True)
        self.assertTrue((self.tmp / J.FILE).exists())
        data = self.sleep()
        self.assertEqual(self.calls, ["consolidation", "dreaming", "dreaming"])
        # dreaming continues tonight's expert, as if the sleep had never stopped
        self.assertEqual(self.dreamt_with, (str(self.adapter), {str(self.adapter)}, 1))
        self.assertEqual(data["consolidation"]["new_memories"], self.ids)
        self.assertEqual(data["dreaming"]["passed"], 3)
        self.assertFalse((self.tmp / J.FILE).exists(), "a finished sleep removes its journal")

    def test_evaluation_is_never_skipped(self):
        seen = []
        real = pipeline.evaluate

        def stop_in_evaluation(*a, **k):
            seen.append(1)
            if len(seen) == 1:
                raise Stop()
            return real(*a, **k)
        with mock.patch.object(pipeline, "evaluate", stop_in_evaluation):
            with self.assertRaises(Stop):
                self.sleep()
            self.sleep()
        self.assertEqual(self.calls, ["consolidation", "dreaming"])
        self.assertEqual(len(seen), 2)

    def test_an_application_can_answer_the_self_test_its_own_way(self):
        """system.judge_pair puts the application's students in evaluate()'s place, and its closer runs after."""
        got, closed = [], []

        class Closer:
            def stop(self):
                closed.append(1)

        def pair(current, candidate):
            got.append((current, candidate))
            return ("judge-current", "judge-candidate", Closer())
        seen = []
        real = pipeline.evaluate

        def record(system, current, candidate, *a, **k):
            seen.append((current, candidate))
            return real(system, system.load_student(system.registry.active),
                        system.load_student(system.registry.active), *a, **k)
        self.system.judge_pair = pair
        with mock.patch.object(pipeline, "evaluate", record):
            self.sleep()
        self.assertEqual(seen, [("judge-current", "judge-candidate")])
        self.assertEqual(len(got), 1)
        self.assertEqual(closed, [1])

    def test_a_new_memory_means_a_fresh_sleep(self):
        with self.assertRaises(Stop):
            self.sleep(dream_fails=True)
        self.ids.append(self.system.store.insert(fact("server-n9/port", "8009")).id)
        self.sleep()
        self.assertEqual(self.calls, ["consolidation", "dreaming", "consolidation", "dreaming"])

    def test_a_missing_expert_folder_means_training_again(self):
        with self.assertRaises(Stop):
            self.sleep(dream_fails=True)
        self.adapter.rmdir()
        self.sleep()
        self.assertEqual(self.calls.count("consolidation"), 2)

    def test_a_stale_journal_is_ignored(self):
        with self.assertRaises(Stop):
            self.sleep(dream_fails=True)
        later = J.Journal(self.tmp, "k", clock=lambda: 10.0)
        self.assertFalse(later.resumed)
        key = J.fingerprint(self.system, 0, False, False)
        import time
        old = J.Journal(self.tmp, key, clock=lambda: time.time() + J.MAX_AGE_S + 60)
        self.assertFalse(old.resumed)

    def test_the_toy_brain_keeps_no_journal(self):
        del self.system.trainer.name_prefix              # weights only in memory
        with self.assertRaises(Stop):
            self.sleep(dream_fails=True)
        self.assertFalse((self.tmp / J.FILE).exists())
