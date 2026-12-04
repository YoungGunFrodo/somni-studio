"""engine/worker.py: an engine unloaded on purpose stays held across a restart of Studio (hold_file)."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from somni_studio.engine.worker import EngineWorker
from somni_studio.events import EventBus
from somni_studio.settings import StudioSettings


class HoldTest(unittest.TestCase):
    def engine(self, hold_file):
        return EngineWorker(EventBus(), StudioSettings(), mock.Mock(), hold_file=hold_file)

    def test_a_hold_survives_a_restart_and_a_question_ends_it(self):
        f = Path(tempfile.mkdtemp()) / "engine.held"
        first = self.engine(f)
        self.assertFalse(first.held)
        first.unload(hold=True).result(timeout=10)
        self.assertTrue(f.exists())
        again = self.engine(f)                       # Studio restarted
        self.assertTrue(again.held)
        self.assertIsNone(again.bring_back(), "nothing brings it back but a question or a load")
        again.held = False                           # what a question or load() does
        self.assertFalse(f.exists())
        self.assertFalse(self.engine(f).held)

    def test_without_a_file_it_is_as_before(self):
        e = self.engine(None)
        e.held = True
        self.assertTrue(e.held)


if __name__ == "__main__":
    unittest.main()
