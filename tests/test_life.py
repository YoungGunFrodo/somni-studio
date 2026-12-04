"""What happens to Somni itself, kept as its own experiences (mind/life.py)."""
import tempfile
import unittest
from pathlib import Path

from somni_studio.mind.life import Life, model_name

Q4 = "Qwen/Qwen3-4B-Instruct-2507"
Q9 = r"C:\Users\x\.cache\huggingface\hub\models--Qwen--Qwen3.5-9B\snapshots\abc123"


class FakeJournal:
    def __init__(self):
        self.events = []

    def add_event(self, e):
        self.events.append(e)
        return e


class LifeTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.t = [1_800_000_000.0]
        self.model = [Q4]

    def life(self):
        j = FakeJournal()
        return Life(self.dir / "life.json", j, lambda: self.model[0], now=lambda: self.t[0]), j

    def subjects(self, j):
        return [e.subject for e in j.events]

    def test_first_run_then_quick_clean_restart_is_quiet(self):
        a, j = self.life()
        a.wake()
        self.assertEqual(self.subjects(j), ["first-run"])
        a.stop()
        self.t[0] += 120
        b, j = self.life()
        b.wake()
        self.assertEqual(j.events, [])
        self.assertEqual(b.summary()["runs"], 2)

    def test_long_clean_shutdown_is_noticed(self):
        a, _ = self.life()
        a.wake()
        a.stop()
        self.t[0] += 9 * 3600
        b, j = self.life()
        b.wake()
        self.assertEqual(self.subjects(j), ["woke"])
        self.assertIn("about 9 hours", j.events[0].text)

    def test_sudden_end_is_noticed_from_the_last_heartbeat(self):
        a, _ = self.life()
        a.wake()
        self.t[0] += 600
        a.beat()                       # alive at +10 min, then the PC dies
        self.t[0] += 3 * 3600
        b, j = self.life()
        b.wake()
        self.assertEqual(self.subjects(j), ["ended-suddenly"])
        self.assertTrue(j.events[0].failure)
        self.assertIn("about 3 hours", j.events[0].text)
        self.assertEqual(b.summary()["runs_that_ended_suddenly"], 1)

    def test_new_model_at_start_and_while_running(self):
        a, _ = self.life()
        a.wake()
        a.stop()
        self.model[0] = Q9
        b, j = self.life()
        b.wake()
        self.assertEqual(self.subjects(j), ["brain-changed"])
        self.assertIn("Qwen3.5-9B", j.events[0].text)
        self.assertIn("Qwen3-4B-Instruct-2507", j.events[0].text)
        self.model[0] = Q4                 # swapped back while running
        b.beat()
        self.assertEqual(self.subjects(j), ["brain-changed", "brain-changed"])
        b.beat()                           # noticed once, not every minute
        self.assertEqual(len(j.events), 2)

    def test_model_name(self):
        self.assertEqual(model_name(Q9), "Qwen3.5-9B")
        self.assertEqual(model_name(Q4), "Qwen3-4B-Instruct-2507")


if __name__ == "__main__":
    unittest.main()
