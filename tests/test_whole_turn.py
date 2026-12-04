"""The assistant's turn as a whole (2026-11-25 review of a morning on llama.cpp): every tool in view on an engine
that reuses the prompt start, past replies carrying the tools they really used, the camera as a tool, and memories
left out of the prompt only when the answering weights hold them."""
import json
import unittest
from unittest import mock

from somni_studio.engine.conversation import Conversation
from somni_studio.tools import catalog
from somni_studio.tools.catalog import BY_NAME, ToolContext, offered_tools, run_tool


def context(**kw):
    return ToolContext(integration_config=lambda _id: {}, integration_ready=lambda _i: False,
                       allowed_domains=frozenset(), **kw)


class OfferedToolsTest(unittest.TestCase):
    TOOLS = [BY_NAME[n] for n in ("clock_now", "schedule", "schedule_cancel", "weather", "system_status",
                                  "find_tools")]

    def test_every_request_starts_from_the_lookup(self):
        """The model decides whether it needs a tool and finds it (2026-11-26: 14/20 on the chat replay, as many as
        with every tool in view, and faster); the same whatever the request or the size of the catalog."""
        for ask in ("good evening", "turn the lights off", "what do you see on the camera?"):
            self.assertEqual([t.name for t in offered_tools(self.TOOLS, ask)], ["find_tools"])

    def test_what_it_finds_becomes_usable(self):
        from somni_studio.engine.agent import ToolAgent
        record = catalog.CallRecord("find_tools", {"need": "look through the camera"}, True,
                                    {"tools": [{"name": "camera_look", "does": "..."}]})
        schemas = [BY_NAME["find_tools"].schema()]
        agent = ToolAgent(None, context(look=lambda: (True, "no face in view")), lambda *a, **k: None)
        agent._grow_tools(record, schemas, "what do you see?")
        self.assertEqual([s["function"]["name"] for s in schemas], ["find_tools", "camera_look"])

    def test_the_search_finds_the_camera_and_the_schedule(self):
        from somni_studio.tools.lookup import ToolIndex
        tools = [t for t in catalog.TOOLS if t.name != "find_tools"]
        self.assertIn("camera_look", [t.name for t in ToolIndex().rank(tools, "what the camera sees", 5)])
        self.assertIn("schedule_cancel", [t.name for t in ToolIndex().rank(tools, "stop a daily schedule", 5)])


class HistoryWithActionsTest(unittest.TestCase):
    def conversation(self):
        c = Conversation()
        c.turns = [{"role": "user", "content": "turn the office lights off"},
                   {"role": "assistant", "content": "They are off.",
                    "did": [{"name": "home_control", "arguments": {"entity_id": "light.office", "action": "turn_off"},
                             "ok": True, "summary": "turn_off light.office"}]},
                   {"role": "user", "content": "stop the 1pm schedule"},
                   {"role": "assistant", "content": "I've canceled it."}]
        c.last_at = 1e12
        return c

    def test_replies_carry_the_tools_they_used(self):
        h = self.conversation().history(now=1e12, actions=True)
        self.assertEqual([m["role"] for m in h], ["user", "assistant", "tool", "assistant", "user", "assistant"])
        self.assertEqual(h[1]["tool_calls"][0]["function"]["name"], "home_control")
        self.assertEqual(h[2]["tool_call_id"], h[1]["tool_calls"][0]["id"])
        self.assertTrue(json.loads(h[2]["content"])["ok"])
        self.assertNotIn("tool_calls", h[5], "a reply that used no tool shows none: it changed nothing")

    def test_plain_history_is_unchanged(self):
        h = self.conversation().history(now=1e12)
        self.assertEqual([m["role"] for m in h], ["user", "assistant", "user", "assistant"])


class CameraToolTest(unittest.TestCase):
    def test_offered_only_with_a_camera(self):
        self.assertFalse(BY_NAME["camera_look"].available(context()))
        self.assertTrue(BY_NAME["camera_look"].available(context(look=lambda: (True, "no face in view"))))

    def test_it_reports_what_the_look_found(self):
        out = run_tool("camera_look", {}, context(look=lambda: (True, "1 face in view: the user (a match)")))
        self.assertTrue(out.ok, out.error)
        self.assertIn("the user", json.dumps(out.result))
        failed = run_tool("camera_look", {}, context(look=lambda: (False, "no camera is set up")))
        self.assertFalse(failed.ok)

    def test_the_mind_look_names_things_too(self):
        from somni_studio.mind import service
        faces = mock.Mock(enabled=lambda: True, glance=lambda f: "1 face in view: the user (a match)")
        faces.engine.vision.objects = lambda f: [("cup", 0.9, []), ("person", 0.9, [])]
        presence = mock.Mock(faces=faces, sight=None)
        presence.camera.frame_now = lambda: object()
        studio = mock.Mock()
        studio.settings.mind.webcam = "cam"
        studio.mind.presence = presence
        ok, words = service.camera_look(studio)
        self.assertTrue(ok)
        self.assertIn("the user", words)
        self.assertIn("things in view: cup", words)
        # With sight on, the room-wide detector names more kinds of thing.
        presence.sight = mock.Mock(active=lambda: True)
        faces.engine.vision.things = lambda f: [("laptop", 0.9, []), ("headphones", 0.7, []), ("person", 0.9, [])]
        ok, words = service.camera_look(studio)
        self.assertIn("things in view: laptop, headphones", words)


class LearnedOnlyWithItsWeightsTest(unittest.TestCase):
    def test_base_weights_read_the_identity_again(self):
        from somni_studio.engine import recall

        class M:
            def __init__(self, i):
                self.id, self.key, self.tags = i, i, ["identity"]

        class Store:
            def by_tags(self, tags, k):
                return [M("m1"), M("m2")]

        with mock.patch.object(recall, "learned", return_value={"m1"}), \
                mock.patch.object(recall, "profile_memories", return_value=[]):
            cls = _orchestrator_class()
            o = cls.__new__(cls)
            o.store = Store()
            self.assertEqual([m.id for m in o._with_identity([])], ["m2"], "trained in and running: left out")
            o.weights_hold_learning = False
            self.assertEqual([m.id for m in o._with_identity([])], ["m1", "m2"], "base weights: read it again")


def _orchestrator_class():
    from somni_studio.engine import recall
    from somni_studio.somni.runtime import ensure_sleepai

    from .helpers import SOMNI_REPO
    ensure_sleepai(SOMNI_REPO)
    with mock.patch("sleepai.wake.orchestrator.Orchestrator.__init__", lambda self, *a, **k: None):
        return type(recall.recording_orchestrator(None, None, False, lambda _r: None))
