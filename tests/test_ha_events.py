"""integrations/ha_events.py and the mind's use of it: Home Assistant's pushed changes bring the senses' read
forward; drifting readings (power, temperature) do not."""
import json
import types
import unittest

from somni_studio.integrations.ha_events import StateStream
from somni_studio.mind.senses import worth_pushing


def state(entity, value, **attrs):
    return {"entity_id": entity, "state": value, "attributes": attrs}


class FakeSocket:
    def __init__(self, messages, auth="auth_ok", stream=None):
        self.inbox = [{"type": "auth_required"}, {"type": "auth"}] + messages
        self.inbox[1] = {"type": auth}
        self.sent, self.stream = [], stream

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def send(self, text):
        self.sent.append(json.loads(text))

    def recv(self, timeout=None):
        if not self.inbox:
            self.stream.stop()                        # the test's house goes quiet: end the listen loop
            raise TimeoutError
        return json.dumps(self.inbox.pop(0))


def event(entity, new, old=None):
    return {"type": "event", "event": {"data": {"entity_id": entity, "new_state": new, "old_state": old}}}


class StreamTest(unittest.TestCase):
    def run_stream(self, messages, wants=lambda e, n, o: True, auth="auth_ok"):
        got = []
        holder = {}
        stream = StateStream(lambda: {"url": "http://ha:8123", "token": "t"}, lambda e, s: got.append((e, s["state"])),
                             wants=wants, connect=lambda url, **kw: holder.setdefault("ws", FakeSocket(
                                 messages, auth, stream)))
        stream.listen({"url": "http://ha:8123", "token": "t"})
        return got, holder["ws"]

    def test_it_signs_in_subscribes_and_passes_changes_on(self):
        got, ws = self.run_stream([{"type": "result", "success": True},
                                   event("light.desk", state("light.desk", "on"), state("light.desk", "off"))])
        self.assertEqual(ws.sent[0]["type"], "auth")
        self.assertEqual(ws.sent[1], {"id": 1, "type": "subscribe_events", "event_type": "state_changed"})
        self.assertEqual(got, [("light.desk", "on")])

    def test_unwanted_changes_are_dropped(self):
        got, _ = self.run_stream([event("sensor.power", state("sensor.power", "12"))], wants=lambda e, n, o: False)
        self.assertEqual(got, [])

    def test_a_refused_sign_in_raises(self):
        with self.assertRaises(PermissionError):
            self.run_stream([], auth="auth_invalid")


class WorthPushingTest(unittest.TestCase):
    def test_events_yes_drifting_readings_no(self):
        self.assertTrue(worth_pushing("person.sam", state("person.sam", "home"), state("person.sam", "not_home")))
        self.assertTrue(worth_pushing("binary_sensor.front_door", state("binary_sensor.front_door", "on",
                                                                         device_class="door"),
                                      state("binary_sensor.front_door", "off", device_class="door")))
        self.assertFalse(worth_pushing("sensor.desk_power", state("sensor.desk_power", "41", unit_of_measurement="W",
                                                                  device_class="power"),
                                       state("sensor.desk_power", "40", unit_of_measurement="W", device_class="power")))
        self.assertFalse(worth_pushing("sensor.office_temperature", state("sensor.office_temperature", "21.5",
                                                                          device_class="temperature"), None))
        self.assertFalse(worth_pushing("number.effect_speed", state("number.effect_speed", "3"), None))

    def test_same_state_counts_only_for_a_light_that_changed_how_it_looks(self):
        on = state("light.desk", "on", brightness=100)
        self.assertFalse(worth_pushing("switch.fan", state("switch.fan", "on", x=1), state("switch.fan", "on", x=2)))
        self.assertFalse(worth_pushing("light.desk", on, state("light.desk", "on", brightness=100)))
        self.assertTrue(worth_pushing("light.desk", on, state("light.desk", "on", brightness=50)))


class PushBringsTheReadForwardTest(unittest.TestCase):
    def test_a_push_allows_a_read_five_seconds_after_the_last(self):
        from somni_studio.mind.service import PresenceWatch
        now = [1000.0]
        watch = types.SimpleNamespace(clock=lambda: now[0], _polled=1000.0, POLL_S=60.0, PUSH_GAP_S=5.0)
        PresenceWatch._pushed(watch, "person.sam", {})
        self.assertEqual(watch._polled, 945.0)
        self.assertGreaterEqual(now[0] + 5.0 - watch._polled, watch.POLL_S, "due 5 s after the last read")
        self.assertLess(now[0] - watch._polled, watch.POLL_S, "not at once: reads stay 5 s apart")


if __name__ == "__main__":
    unittest.main()
