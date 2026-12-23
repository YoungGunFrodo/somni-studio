"""First start: what to call the user and what Somni is for, saved as memories (api/routes/welcome.py)."""
import unittest

from fastapi.testclient import TestClient

from somni_studio.api.app import create_app
from somni_studio.api.routes.welcome import Answers, sentences

from .fakes import FakeProvider, factory
from .helpers import HomeTestCase


class WelcomeTest(HomeTestCase):
    def setUp(self):
        super().setUp()
        FakeProvider.instances.clear()
        self.client = TestClient(create_app(self.settings, self.root / "studio.json", provider_factory=factory(),
                                            data_dir=self.root / "data"))
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        super().tearDown()

    def memories(self):
        from sleepai.memory.store import MemoryStore
        store = MemoryStore(self.home / "memory.db")
        try:
            return {m.key: m for m in store.all("active")}
        finally:
            store.db.close()

    def test_new_home_is_welcomed_once_and_answers_become_memories(self):
        self.assertTrue(self.client.get("/api/welcome").json()["needed"])
        r = self.client.post("/api/welcome", json={"name": "Alex", "uses": ["Smart home control", "Coding"],
                                                   "other": "help with homework"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.json()["saved"]), 2)
        mem = self.memories()
        self.assertEqual(mem["user/preferred-name"].summary, "The user wants to be called Alex.")
        self.assertEqual(mem["user/plans-for-somni"].summary,
                         "The user plans to use Somni for smart home control, coding and help with homework.")
        self.assertEqual(mem["user/preferred-name"].strength, "user-confirmed")
        self.assertIn("about-user", mem["user/preferred-name"].tags)
        self.assertFalse(self.client.get("/api/welcome").json()["needed"])

    def test_skip_is_for_good(self):
        self.assertEqual(self.client.post("/api/welcome/skip").status_code, 200)
        self.assertFalse(self.client.get("/api/welcome").json()["needed"])
        self.assertNotIn("user/preferred-name", self.memories())

    def test_empty_answers_save_nothing(self):
        self.assertEqual(self.client.post("/api/welcome", json={"name": "  "}).status_code, 422)
        self.assertTrue(self.client.get("/api/welcome").json()["needed"])

    def test_a_home_that_knows_the_user_is_not_welcomed(self):
        self.client.post("/api/welcome", json={"name": "Sam"})
        (self.home / "welcome.json").unlink()                 # an existing home without the mark
        self.assertFalse(self.client.get("/api/welcome").json()["needed"])

    def test_sentences(self):
        self.assertEqual(sentences(Answers(uses=["Chat"])),
                         [("user/plans-for-somni", "The user plans to use Somni for chat.")])



class SentenceCaseTest(unittest.TestCase):
    def test_choices_read_as_one_sentence(self):
        from somni_studio.api.routes.welcome import Answers, sentences
        got = dict(sentences(Answers(name="Alex", uses=["Coding help", "AI research"], other="Controlling Home Assistant")))
        self.assertEqual(got["user/plans-for-somni"],
                         "The user plans to use Somni for coding help, AI research and controlling Home Assistant.")


if __name__ == "__main__":
    unittest.main()


class SensesDevicesTest(WelcomeTest):
    """GET /api/senses/devices lists real cameras and microphones (software ones left out) and says if ffmpeg is there."""

    def test_lists_real_devices_only(self):
        from unittest import mock

        from somni_studio.mind import scout
        found = [scout.Found("USB Camera", "video", "@device_pnp_x"), scout.Found("OBS Virtual Camera", "video",
                                                                                 "@device_sw_y"),
                 scout.Found("Microphone (USB Audio)", "audio", "@device_cm_z"),
                 scout.Found("Steam Streaming Microphone", "audio", "@device_cm_w")]
        with mock.patch.object(scout, "ffmpeg_devices", return_value=found):
            r = self.client.get("/api/senses/devices").json()
        self.assertEqual(r["cameras"], ["USB Camera"])
        self.assertEqual(r["microphones"], ["Microphone (USB Audio)"])
        self.assertIn("ffmpeg", r)
        self.assertEqual(r["webcam"], "")

    test_new_home_is_welcomed_once_and_answers_become_memories = None
    test_skip_is_for_good = None
