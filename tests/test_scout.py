"""mind/scout.py: Somni keeps a camera and a microphone whatever port or name they come under, and says so."""
import tempfile
import unittest
from pathlib import Path

from somni_studio.mind.scout import DeviceScout, Found, parse

LISTING = '''[dshow @ 0] "Sonix Technology Co., Ltd." (video)
[dshow @ 0]   Alternative name "@device_pnp_\\\\?\\usb#vid_0c45&pid_636d&mi_00#9&1d08ff8c&0&0000#{65e8}\\global"
[dshow @ 0] "Twitch Virtual Cam" (video)
[dshow @ 0]   Alternative name "@device_sw_{860BB310}\\{870F5E88}"
[dshow @ 0] "Microphone (fifine Microphone)" (audio)
[dshow @ 0]   Alternative name "@device_cm_{33D9A762}\\wave_{7B85666D}"
'''
ONN = Found("onn USB 2.0 webcam", "video", "@device_pnp_usb#vid_0c45&pid_636d&mi_00", "0c45:636d")
SONIX = Found("Sonix Technology Co., Ltd.", "video", "@device_pnp_usb#vid_0c45&pid_636d&mi_00", "0c45:636d")
TWITCH = Found("Twitch Virtual Cam", "video", "@device_sw_{x}")
FIFINE = Found("Microphone (fifine Microphone)", "audio", "@device_cm_{y}")


class ParseTest(unittest.TestCase):
    def test_names_kinds_hardware_ids_and_virtual_devices(self):
        found = parse(LISTING)
        self.assertEqual([(d.name, d.kind, d.hw) for d in found],
                         [("Sonix Technology Co., Ltd.", "video", "0c45:636d"), ("Twitch Virtual Cam", "video", ""),
                          ("Microphone (fifine Microphone)", "audio", "")])
        self.assertEqual([d.virtual for d in found], [False, True, False])


class ScoutTest(unittest.TestCase):
    def setUp(self):
        self.store = Path(tempfile.mkdtemp()) / "devices.json"
        self.present = [ONN, FIFINE]
        self.works = {ONN.name, SONIX.name, FIFINE.name, TWITCH.name}
        self.told = []
        self.seek = True

    def scout(self):
        try_it = lambda name: name in self.works  # noqa: E731
        return DeviceScout(self.store, lambda: {"video": "onn USB 2.0 webcam", "audio": ""},
                           {"video": try_it, "audio": try_it}, tell=lambda text, a: self.told.append(text),
                           seek=lambda: self.seek, devices=lambda: list(self.present))

    def test_a_new_port_and_name_is_the_same_camera(self):
        s = self.scout()
        self.assertEqual(s.check()["video"], ONN.name)
        self.present = [SONIX, TWITCH, FIFINE]                 # moved to another port: renamed
        self.assertEqual(s.check()["video"], SONIX.name)
        self.assertIn("the same one under a new name", " ".join(self.told))
        self.assertEqual(s.microphone(), FIFINE.name, "a working microphone is taken when none is preferred")

    def test_a_camera_that_stops_working_is_lost_and_said(self):
        s = self.scout()
        s.check()
        self.works.discard(ONN.name)
        s.failed("video")
        self.assertEqual(s.camera(), "", "a virtual camera is never taken for the world")
        self.assertIn("I lost my camera", self.told[-1])
        self.works.add(ONN.name)
        s._bad.clear()
        s.check()
        self.assertEqual(s.camera(), ONN.name)
        self.assertIn("I can see again", self.told[-1])

    def test_without_seeking_only_the_settings_device(self):
        self.seek = False
        s = self.scout()
        self.present = [Found("Other cam", "video", "@device_pnp_usb#vid_1111&pid_2222", "1111:2222"), FIFINE]
        self.works.add("Other cam")
        s.check()
        self.assertEqual((s.camera(), s.microphone()), ("", ""))

    def test_new_devices_are_news_but_not_on_the_first_look(self):
        s = self.scout()
        s.check()
        self.assertFalse([t for t in self.told if "appeared" in t])
        self.present = [ONN, FIFINE, Found("USB Cam 2", "video", "@device_pnp_usb#vid_aaaa&pid_bbbb", "aaaa:bbbb")]
        s.check()
        self.assertIn('a new camera appeared: "USB Cam 2"', self.told)

    def test_what_was_seen_is_remembered_and_a_restart_is_not_news(self):
        self.scout().check()
        self.told.clear()
        again = self.scout()
        self.assertIn("video:0c45:636d", again.known)
        self.assertTrue(again.known["video:0c45:636d"]["worked"])
        again.check()
        self.assertEqual(self.told, [], "the same camera and microphone after a restart: nothing to say")


if __name__ == "__main__":
    unittest.main()
