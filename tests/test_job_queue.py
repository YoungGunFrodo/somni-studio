"""somni_studio/lab/queue.py: a declared queue that runs in order, waits for dependencies, retries, and goes on
after a restart."""
import tempfile
import unittest
from pathlib import Path

from somni_studio.lab.queue import MAX_ATTEMPTS, JobQueue


class QueueTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.ran = []
        self.codes = {}

    def queue(self, alive=lambda pid: False):
        def launch(job, logfile):
            self.ran.append(job["name"])
            codes = self.codes.get(job["name"], [0])
            return codes.pop(0) if len(codes) > 1 else codes[0]
        return JobQueue(self.dir, launch=launch, alive=alive, sleep=lambda s: None)

    def test_jobs_run_in_order_after_what_they_wait_for(self):
        q = self.queue()
        q.add("train", ["python", "train.py"])
        q.add("measure", ["python", "measure.py"], after=["train"])
        self.assertEqual(q.run(), 0)
        self.assertEqual(self.ran, ["train", "measure"])
        self.assertEqual([j["state"] for j in q.jobs()], ["done", "done"])

    def test_a_failed_job_is_retried_and_the_next_waits_for_it(self):
        q = self.queue()
        q.add("train", ["x"])
        q.add("measure", ["y"], after=["train"])
        self.codes["train"] = [3, 0]
        self.assertEqual(q.run(), 0)
        self.assertEqual(self.ran, ["train", "train", "measure"])

    def test_a_job_that_keeps_failing_stops_and_its_followers_never_run(self):
        q = self.queue()
        q.add("train", ["x"])
        q.add("measure", ["y"], after=["train"])
        self.codes["train"] = [1]
        self.assertEqual(q.run(), 2)
        self.assertEqual(self.ran, ["train"] * MAX_ATTEMPTS)

    def test_after_a_restart_it_goes_on_where_it_was(self):
        q = self.queue()
        q.add("train", ["x"])
        q.add("measure", ["y"], after=["train"])
        jobs = q.jobs()
        jobs[0].update(state="done")
        jobs[1].update(state="running", attempts=1)        # the PC restarted while it ran
        q.save(jobs)
        q.run()
        self.assertEqual(self.ran, ["measure"])

    def test_one_runner_at_a_time(self):
        (self.dir / "runner.pid").write_text("4242")
        q = self.queue(alive=lambda pid: pid == 4242)
        q.add("train", ["x"])
        self.assertEqual(q.run(), -1)
        self.assertEqual(self.ran, [])

    def test_names_are_unique_and_dependencies_must_exist(self):
        q = self.queue()
        q.add("train", ["x"])
        with self.assertRaises(ValueError):
            q.add("train", ["x"])
        with self.assertRaises(ValueError):
            q.add("measure", ["y"], after=["nothing"])


class CliTest(unittest.TestCase):
    def test_options_before_the_command_and_the_command_after_the_dashes(self):
        from unittest import mock

        from somni_studio.lab import queue
        folder = Path(tempfile.mkdtemp())
        with mock.patch.object(queue, "QUEUE_DIR", folder):
            queue.main(["add", "a", "--", "python", "-u", "x.py", "--after", "literal"])
            queue.main(["add", "b", "--after", "a", "--", "python", "y.py"])
            jobs = queue.JobQueue(folder).jobs()
        self.assertEqual(jobs[0]["cmd"], ["python", "-u", "x.py", "--after", "literal"])
        self.assertEqual((jobs[1]["after"], jobs[1]["cmd"]), (["a"], ["python", "y.py"]))


if __name__ == "__main__":
    unittest.main()
