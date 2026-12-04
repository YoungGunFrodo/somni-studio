"""somni_studio/lab/night.py: lab GPU steps go after Studio's own sleep and only when they fit before morning."""
import datetime as dt
import unittest

from somni_studio.lab.night import hours_left, reason_to_wait

HOURS = (22, 5)


def at(day, hour, minute=0):
    return dt.datetime(2026, 12, day, hour, minute)


class NightSlotTest(unittest.TestCase):
    def test_hours_left_wraps_midnight(self):
        self.assertAlmostEqual(hours_left(at(3, 23), HOURS), 6.0)
        self.assertAlmostEqual(hours_left(at(4, 2, 30), HOURS), 2.5)
        self.assertEqual(hours_left(at(4, 9), HOURS), 0.0)

    def test_the_sleep_goes_first_then_a_step_that_fits(self):
        kw = dict(hours=HOURS, enabled=True, sleeping=False)
        self.assertIn("goes first", reason_to_wait(at(3, 22, 30), 3.0, record={}, **kw))
        slept = {"slept_night": "2026-12-03"}
        self.assertEqual(reason_to_wait(at(4, 0, 30), 3.0, record=slept, **kw), "")
        self.assertIn("needed", reason_to_wait(at(4, 2, 30), 3.0, record=slept, **kw))
        self.assertEqual(reason_to_wait(at(4, 3, 30), 1.0, record={}, **kw), "", "past the sleep's last start")
        self.assertIn("asleep", reason_to_wait(at(4, 0, 30), 1.0, record=slept, hours=HOURS, enabled=True,
                                               sleeping=True))
        self.assertEqual(reason_to_wait(at(3, 22, 30), 3.0, record={}, hours=HOURS, enabled=False, sleeping=False),
                         "", "nightly sleep off: nothing goes first")


if __name__ == "__main__":
    unittest.main()
