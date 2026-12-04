"""/api/workspace: off by default; switched on by the setting (no restart), it ticks and shows the stage."""
import time

from fastapi.testclient import TestClient

from somni_studio.api.app import create_app
from somni_studio.mind.journal import Event

from .fakes import FakeProvider, factory
from .helpers import HomeTestCase


class WorkspaceApiTest(HomeTestCase):
    def setUp(self):
        super().setUp()
        FakeProvider.instances.clear()
        self.client = TestClient(create_app(self.settings, self.root / "studio.json", provider_factory=factory(),
                                            data_dir=self.root / "data"))
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        super().tearDown()

    def test_off_by_default_then_on_by_the_setting(self):
        state = self.client.get("/api/workspace").json()
        self.assertFalse(state["enabled"])
        self.assertEqual(state["ticks"], 0)
        r = self.client.put("/api/settings", json={"workspace": {"enabled": True, "tick_s": 0.1}})
        self.assertEqual(r.status_code, 200, r.text)
        studio = self.client.app.state.studio
        studio.mind.journal.add_event(Event("connection", "home_assistant", "error: not answering", "system",
                                            failure=True, attention=0.8))
        deadline = time.time() + 5
        state = {}
        while time.time() < deadline:
            state = self.client.get("/api/workspace").json()
            if state.get("focus"):
                break
            time.sleep(0.1)
        self.assertTrue(state["running"])
        self.assertIn("home_assistant", state["focus"]["content"])
        self.assertEqual(set(state["centers"]), {"senses", "affect", "memory", "people", "habits", "body", "drives", "jobs"})
