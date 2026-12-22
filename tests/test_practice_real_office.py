"""scripts/nightly_practice.py on the real office (somni.practice_real_office, the user 2026-12-05): only requests
whose goal touches nothing but the office lights run for real; only office lights are changed in the real house,
and they are put back as they were."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import nightly_practice as np  # noqa: E402


def light(eid, state="on", **attrs):
    return {"entity_id": eid, "state": state, "attributes": {"friendly_name": eid, **attrs}}


class RealOfficeTest(unittest.TestCase):
    def setUp(self):
        self.sent = []
        np.REAL["call"] = lambda config, method, path, body=None: self.sent.append((path, body))
        self.rooms = {"light.office_1": "Office", "light.office_2": "office", "light.kitchen": "Kitchen",
                      "switch.office_fan": "Office"}

    def tearDown(self):
        np.REAL["call"] = None

    def test_only_office_lights(self):
        self.assertEqual(np.office_lights(self.rooms, "Office"), {"light.office_1", "light.office_2"})

    def test_a_request_is_real_only_if_its_goal_stays_in_the_office(self):
        office = np.office_lights(self.rooms, "Office")
        self.assertTrue(np.is_office_case({"devices": {"light.office_1": {"state": "on"}}}, office))
        self.assertTrue(np.is_office_case({"devices": {}}, office))
        self.assertFalse(np.is_office_case({"devices": {"light.kitchen": {"state": "on"}}}, office))
        self.assertFalse(np.is_office_case({"devices": {"light.office_1": {}}}, set()), "the setting off")

    def test_the_copy_changes_only_office_lights_for_real(self):
        states = {e: light(e) for e in ("light.office_1", "light.kitchen")}
        house = np.twin_class()(states, {"light.office_1": "Office", "light.kitchen": "Kitchen"})
        house.real = ({"url": "x"}, {"light.office_1"})
        house._apply("light.office_1", "turn_on", {"rgb_color": [0, 128, 128]})
        house._apply("light.kitchen", "turn_off", {})
        self.assertEqual(self.sent, [("/api/services/light/turn_on",
                                      {"entity_id": "light.office_1", "rgb_color": [0, 128, 128]})])

    def test_put_back_as_they_were(self):
        np.restore({"url": "x"}, {"light.office_1": light("light.office_1", brightness=200, rgb_color=[255, 0, 0],
                                                          color_mode="rgb"),
                                  "light.office_2": light("light.office_2", "off")})
        self.assertIn(("/api/services/light/turn_on", {"entity_id": "light.office_1", "brightness": 200,
                                                       "rgb_color": [255, 0, 0]}), self.sent)
        self.assertIn(("/api/services/light/turn_off", {"entity_id": "light.office_2"}), self.sent)


if __name__ == "__main__":
    unittest.main()
