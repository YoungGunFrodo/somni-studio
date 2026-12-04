"""scripts/stop_when_idle.py: an experiment is working while its own python has a real child."""
import unittest

from stop_when_idle import descendants, working

ROWS = [{"ProcessId": 8816, "ParentProcessId": 1, "Name": "python.exe"},
        {"ProcessId": 24108, "ParentProcessId": 8816, "Name": "conhost.exe"},
        {"ProcessId": 13680, "ParentProcessId": 8816, "Name": "python.exe"}]


class IdleTest(unittest.TestCase):
    def test_a_sleep_below_it_is_work_a_console_host_is_not(self):
        self.assertFalse(working(13680, ROWS))
        busy = ROWS + [{"ProcessId": 42408, "ParentProcessId": 13680, "Name": "python.exe"}]
        self.assertTrue(working(13680, busy))
        self.assertEqual(sorted(descendants(8816, busy)), [13680, 24108, 42408])


if __name__ == "__main__":
    unittest.main()
