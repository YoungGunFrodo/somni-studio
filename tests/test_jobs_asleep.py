"""A scheduled request never runs the chat model while Somni sleeps (the sleep holds the GPU)."""
import unittest
from types import SimpleNamespace

from somni_studio.api import app


class JobsAsleepTest(unittest.TestCase):
    def run_job(self, sleeping):
        asked, published = [], []
        studio = SimpleNamespace(
            sleep=SimpleNamespace(running=sleeping),
            engine=SimpleNamespace(ask=lambda *a, **k: asked.append((a, k))),
            bus=SimpleNamespace(publish=lambda kind, **e: published.append(e)),
            jobs=SimpleNamespace(book=SimpleNamespace(note=lambda *a: None)))
        job = SimpleNamespace(name="turn them back on", do="turn them back on", say="", deliver="",
                              id="1", describe=lambda: "turn them back on, every day at 13:00",
                              context=[{"role": "user", "content": "turn the office lights off"}])
        app.run_job(studio, job)
        return asked, published

    def test_asleep_the_job_is_reported_missed_without_the_model(self):
        asked, published = self.run_job(True)
        self.assertEqual(asked, [])
        self.assertTrue(any("asleep" in e.get("text", "") for e in published))

    def test_awake_the_job_runs(self):
        asked, _ = self.run_job(False)
        self.assertEqual(len(asked), 1)
        self.assertEqual(asked[0][1]["history"], [{"role": "user", "content": "turn the office lights off"}],
                         "it runs with the conversation it was made in")


if __name__ == "__main__":
    unittest.main()
