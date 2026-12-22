"""somni/nightly.py: one sleep a night by itself, only when the PC is free."""
import asyncio
import datetime as dt
import tempfile
import types
import unittest
from pathlib import Path

from somni_studio.somni.nightly import NightlySleep, in_hours, night_of, parse_hours, reason_not

FREE = dict(enabled=True, hours=(1, 6), last_night="", sleeping=False, answering=False, gpu_paused=False,
            gpu_users=[("msedgewebview2.exe", 3.0)], idle_s=3600.0)
AT_2 = dt.datetime(2026, 12, 3, 2, 0)


class ReasonTest(unittest.TestCase):
    def test_a_free_pc_in_the_night_sleeps(self):
        self.assertEqual(reason_not(AT_2, **FREE), "")

    def test_each_thing_that_stands_in_the_way(self):
        cases = {"off": dict(enabled=False), "outside the nightly hours": dict(hours=(3, 6)),
                 "already slept tonight": dict(last_night="2026-12-02"), "asleep": dict(sleeping=True),
                 "answering": dict(answering=True), "the GPU guard has paused Somni": dict(gpu_paused=True)}
        for expected, change in cases.items():
            self.assertEqual(reason_not(AT_2, **{**FREE, **change}), expected)
        self.assertIn("python.exe (99%)", reason_not(AT_2, **{**FREE, "gpu_users": [("python.exe", 99.2)]}),
                      "a lab job's training holds the card")
        self.assertIn("someone is at the PC", reason_not(AT_2, **{**FREE, "idle_s": 60.0}))

    def test_the_users_hours_start_from_ten_and_stop_starting_at_three(self):
        late = {**FREE, "hours": (22, 5)}
        self.assertEqual(reason_not(dt.datetime(2026, 12, 3, 22, 30), **late), "")
        self.assertEqual(reason_not(dt.datetime(2026, 12, 4, 2, 50), **late), "")
        self.assertEqual(reason_not(dt.datetime(2026, 12, 4, 3, 10), **late), "outside the nightly hours")
        self.assertEqual(reason_not(dt.datetime(2026, 12, 3, 21, 0), **late), "outside the nightly hours")
        self.assertIn("someone is at the PC", reason_not(AT_2, **{**FREE, "idle_s": 30 * 60.0, "idle_min": 35}))

    def test_the_night_and_the_hours(self):
        self.assertEqual(night_of(AT_2), "2026-12-02")
        self.assertEqual(night_of(dt.datetime(2026, 12, 2, 23, 0)), "2026-12-02")
        self.assertEqual(parse_hours("1-6"), (1, 6))
        self.assertTrue(in_hours(23, (22, 4)) and in_hours(2, (22, 4)) and not in_hours(12, (22, 4)))
        with self.assertRaises(ValueError):
            parse_hours("6")


class NightlySleepTest(unittest.TestCase):
    def studio(self, home):
        return types.SimpleNamespace(
            settings=types.SimpleNamespace(somni=types.SimpleNamespace(nightly_sleep=True, nightly_hours="1-6")),
            paths=types.SimpleNamespace(home=home), sleep=types.SimpleNamespace(running=False),
            engine=types.SimpleNamespace(busy=False), gpu=None)

    def test_it_starts_once_and_records_the_night(self):
        home = Path(tempfile.mkdtemp())
        began = []

        async def begin():
            began.append(1)
        n = NightlySleep(self.studio(home), begin, clock=lambda: AT_2, idle=lambda: 3600.0, gpu_users=lambda: [])
        self.assertTrue(asyncio.run(n.check()))
        self.assertFalse(asyncio.run(n.check()), "not twice a night")
        self.assertEqual(began, [1])
        self.assertEqual(n.record()["slept_night"], "2026-12-02")

    def test_a_reason_not_to_is_written_down_for_the_morning(self):
        home = Path(tempfile.mkdtemp())

        async def begin():
            raise AssertionError("must not start")
        n = NightlySleep(self.studio(home), begin, clock=lambda: AT_2, idle=lambda: 3600.0,
                         gpu_users=lambda: [("python.exe", 95.0)])
        self.assertFalse(asyncio.run(n.check()))
        self.assertIn("python.exe", n.record()["not_now"])


    def test_a_sleep_started_by_hand_in_the_night_counts(self):
        home = Path(tempfile.mkdtemp())
        studio = self.studio(home)
        by_hand = AT_2 - dt.timedelta(minutes=50)               # 01:10, inside the hours
        studio.sleep = types.SimpleNamespace(running=False, status=lambda: {"started_at": by_hand.timestamp()})

        async def begin():
            raise AssertionError("must not start: tonight was slept")
        n = NightlySleep(studio, begin, clock=lambda: AT_2, idle=lambda: 3600.0, gpu_users=lambda: [])
        self.assertFalse(asyncio.run(n.check()))
        self.assertEqual(n.record()["slept_night"], "2026-12-02")

    def test_a_daytime_sleep_does_not_spend_the_night(self):
        home = Path(tempfile.mkdtemp())
        studio = self.studio(home)
        noonish = dt.datetime(2026, 12, 2, 15, 0)
        studio.sleep = types.SimpleNamespace(running=False, status=lambda: {"started_at": noonish.timestamp()})
        began = []

        async def begin():
            began.append(1)
        n = NightlySleep(studio, begin, clock=lambda: AT_2, idle=lambda: 3600.0, gpu_users=lambda: [])
        self.assertTrue(asyncio.run(n.check()))
        self.assertEqual(began, [1])

if __name__ == "__main__":
    unittest.main()
