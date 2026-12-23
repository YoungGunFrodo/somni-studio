"""engine/failures.py: Studio's own failures, kept where Somni can look (2026-12-23)."""
import logging
import tempfile
import unittest
from pathlib import Path

from somni_studio.engine import failures


class FailureLogTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.h = failures.install(self.home)
        self.log = logging.getLogger("somni_studio.test")

    def tearDown(self):
        logging.getLogger().removeHandler(self.h)
        self.tmp.cleanup()

    def test_an_exception_is_kept_with_its_error(self):
        try:
            {}["count"]
        except KeyError:
            self.log.exception("answering failed")
        got = failures.recent(self.home)
        self.assertEqual(len(got), 1)
        self.assertIn("answering failed: KeyError: 'count'", got[0]["what"])

    def test_the_same_failure_is_counted_not_repeated(self):
        for _ in range(3):
            self.log.error("the camera could not be read")
        got = failures.recent(self.home)
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]["times"], 3)

    def test_warnings_are_not_failures(self):
        self.log.warning("slow")
        self.assertEqual(failures.recent(self.home), [])


if __name__ == "__main__":
    unittest.main()
