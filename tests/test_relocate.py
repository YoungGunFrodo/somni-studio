"""Home Assistant stopped answering at its saved address: Somni finds it again and carries on."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from somni_studio.integrations.base import CheckFailed, State, Status
from somni_studio.integrations.home_assistant import HomeAssistant
from somni_studio.integrations.service import ConnectionsService, ConnectionStore
from somni_studio.tools import catalog
from somni_studio.tools.catalog import ToolContext, run_tool

OLD, NEW, OTHER = "http://127.0.0.1:8180", "http://192.168.1.25", "http://192.168.1.99"


def check(config):
    if config["url"] == NEW:
        return Status(State.CONNECTED, "ok")
    raise CheckFailed(f"cannot reach {config['url']}: timed out" if config["url"] == OLD else "the token was refused")


class RelocateTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.service = ConnectionsService(ConnectionStore(Path(self.dir.name) / "c.json"), lambda _p: None)
        self.service.store.put("home_assistant", {"url": OLD, "refresh_token": "r"})

    def tearDown(self):
        self.dir.cleanup()

    def test_it_moves_to_the_address_that_accepts_our_sign_in(self):
        with mock.patch.object(HomeAssistant, "discover", return_value=[OLD, OTHER, NEW]), \
                mock.patch.object(HomeAssistant, "check", side_effect=check):
            self.assertEqual(self.service.relocate("home_assistant"), NEW, "another Home Assistant is not ours")
            self.assertEqual(self.service.relocate("home_assistant"), "", "not searched again straight away")
        saved = self.service.config("home_assistant")
        self.assertEqual(saved["url"], NEW)
        self.assertEqual(saved["addresses"][:2], [NEW, OLD], "the old address is tried first if this one dies")

    def test_a_tool_tries_again_at_the_new_address(self):
        calls = []

        def states(config, *_a, **_k):
            calls.append(config["url"])
            if config["url"] == OLD:
                raise CheckFailed(f"cannot reach Home Assistant at {OLD}: timed out")
            return [{"entity_id": "light.office", "state": "on"}]
        ctx = ToolContext(integration_config=self.service.config, integration_ready=lambda _id: True,
                          allowed_domains=frozenset({"light"}), question="is the office light on?",
                          relocate=self.service.relocate)
        with mock.patch.object(HomeAssistant, "discover", return_value=[NEW]), \
                mock.patch.object(HomeAssistant, "check", side_effect=check), \
                mock.patch.object(catalog.HOME, "states", side_effect=states):
            record = run_tool("home_states", {}, ctx)
        self.assertTrue(record.ok, record.error)
        self.assertEqual(calls, [OLD, NEW])

    def test_a_failed_check_looks_for_it_at_its_other_address(self):
        with mock.patch.object(HomeAssistant, "discover", return_value=[NEW]), \
                mock.patch.object(HomeAssistant, "check", side_effect=check):
            status = self.service.check("home_assistant")
        self.assertIs(status.state, State.CONNECTED)
        self.assertEqual(self.service.config("home_assistant")["url"], NEW)

    def ctx(self, question):
        ready = lambda _id: self.service.status_of(catalog.HOME).state is State.CONNECTED  # noqa: E731
        return ToolContext(integration_config=self.service.config, integration_ready=ready,
                           allowed_domains=frozenset({"light"}), question=question, relocate=self.service.relocate)

    def test_when_it_cannot_be_found_the_tools_say_so(self):
        # 2026-11-22: "0 devices" and "there is no device called light.wiz_..."; Somni told the user
        # their office lights did not exist.
        with mock.patch.object(HomeAssistant, "discover", return_value=[]), \
                mock.patch.object(HomeAssistant, "check", side_effect=check):
            self.service.check("home_assistant")
            seen = run_tool("home_states", {"search": "office"}, self.ctx("make the office lights red"))
            done = run_tool("home_control", {"entity_id": "light.office", "action": "set", "color": "red"},
                            self.ctx("make the office lights red"))
        self.assertIn("not answering", seen.result["home_assistant"])
        self.assertFalse(done.ok)
        self.assertIn("not answering", done.error)
        self.assertNotIn("no device called", done.error)


if __name__ == "__main__":
    unittest.main()
