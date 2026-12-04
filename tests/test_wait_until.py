"""scripts/wait_until.py: the next time of day, never one already past."""
import datetime as dt
import unittest

from wait_until import seconds_until


class WaitUntilTest(unittest.TestCase):
    def test_the_next_one(self):
        now = dt.datetime(2026, 12, 3, 3, 50)
        self.assertEqual(seconds_until("01:00", now), (21 * 60 + 10) * 60)
        self.assertEqual(seconds_until("04:00", now), 600)


if __name__ == "__main__":
    unittest.main()
