"""diagnose/fix_part reach the PC only through ctx.machine (2026-12-04): Studio hands in the real one; practice,
lessons and exams a made-up broken one or nothing, so no exam can restart the real Home Assistant VM."""
import unittest

from somni_studio.tools.base import ToolContext, ToolFailed
from somni_studio.tools.diagnose import SimMachine, _diagnose, _fix_part


def ctx(machine=None, look=None):
    return ToolContext(integration_config=lambda _id: {"url": "http://ha.local:8123", "vm": "Home Assistant"},
                       integration_ready=lambda _id: True, allowed_domains=frozenset(), machine=machine, look=look)


class MachineTest(unittest.TestCase):
    def test_no_machine_no_look_and_no_restart(self):
        with self.assertRaises(ToolFailed):
            _diagnose({"part": "all"}, ctx())
        with self.assertRaises(ToolFailed):
            _fix_part({"part": "home_assistant"}, ctx())

    def test_hung_home_assistant_seen_then_fixed(self):
        m = SimMachine({"home_assistant": "hung", "camera": "unplugged"})
        c = ctx(m, look=lambda: (False, "the camera did not answer (busy or unplugged)"))
        seen = _diagnose({"part": "all"}, c)
        ha = seen["home_assistant"]
        self.assertEqual(ha["virtual_machine"]["state"], "running")
        self.assertIn("does not answer", ha["address_check"])
        self.assertEqual(seen["camera"]["windows_sees"][0]["status"], "not plugged in now")
        self.assertTrue(seen["my_recent_errors"])
        self.assertIn("restarted", _fix_part({"part": "home_assistant"}, c)["done"])
        self.assertEqual(m.restarts, 1)
        self.assertIn("answers", _diagnose({"part": "home_assistant"}, c)["home_assistant"]["address_check"])
        self.assertNotIn("does not", _diagnose({"part": "home_assistant"}, c)["home_assistant"]["address_check"])

    def test_camera_cannot_be_restarted(self):
        with self.assertRaises(ToolFailed):
            _fix_part({"part": "camera"}, ctx(SimMachine({"camera": "unplugged"})))

    def test_unknown_fault_refused(self):
        with self.assertRaises(ValueError):
            SimMachine({"home_assistant": "on fire"})


if __name__ == "__main__":
    unittest.main()
