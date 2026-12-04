"""A change to Somni's own senses is its own situation (not "what the camera sees"), and a Home Assistant fix that
keeps being needed becomes a problem worth saying."""
import unittest

from somni_studio.integrations.ha_health import RECUR_TIMES, RecurringFixes
from somni_studio.mind.journal import Event
from somni_studio.mind.situations import situation_of


class SensesSituationTest(unittest.TestCase):
    def test_losing_a_camera_is_about_my_senses_and_may_ask_for_help(self):
        e = Event("sense", "senses.devices", 'I lost my camera: "onn USB 2.0 webcam" stopped working', "tool",
                  attention=0.9)
        s = situation_of("consider", {"events": [e]})
        self.assertEqual(s.name, "senses")
        self.assertIn("ask", s.kinds)
        self.assertIn("goal", s.kinds)
        seen = Event("sense", "pc.camera.onn", "movement seen by the camera", "tool")
        self.assertEqual(situation_of("consider", {"events": [seen]}).name, "scene", "what the camera sees: as before")


class RecurringFixesTest(unittest.TestCase):
    def test_said_once_when_it_keeps_coming_back(self):
        r = RecurringFixes()
        fix = "the VM's home-network link (enp0s3) had no address: replugged it"
        said = [r.add(fix, t) for t in (0, 400, 800, 1200, 1600)]
        self.assertEqual(said[:RECUR_TIMES - 1], [None] * (RECUR_TIMES - 1))
        self.assertIn("keeps coming back", said[RECUR_TIMES - 1])
        self.assertEqual(said[RECUR_TIMES:], [None, None], "said once, not every time")
        self.assertIsNone(RecurringFixes().add(fix, 0), "once is a fix, not a problem")


class ReadyCardTest(unittest.TestCase):
    def test_a_ready_card_with_an_empty_address_list_is_up(self):
        from somni_studio.integrations.ha_health import _has_ipv4
        seen = {"ipv4": {"method": "auto", "address": [], "nameservers": ["192.168.1.1"], "ready": True}}
        self.assertTrue(_has_ipv4(seen), "what the Supervisor showed for the working card, 2026-12-03")
        self.assertFalse(_has_ipv4({"ipv4": {"method": "auto", "address": [], "ready": False}}))
        self.assertTrue(_has_ipv4({"ipv4": {"address": ["192.168.1.25/24"]}}))


if __name__ == "__main__":
    unittest.main()
