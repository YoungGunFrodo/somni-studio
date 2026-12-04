"""Somni's senses (docs/senses-design.md): one description for every source, changes as percepts."""
import unittest

from somni_studio.mind.senses import Senses, ha_senses


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


def light(entity, name, state, room="Office", **kw):
    return {"entity_id": entity, "name": name, "state": state, "room": room, **kw}


ROWS = [light("light.a", "Office light", "on", brightness=76, color="pink"),
        light("light.b", "Office light 2", "on", brightness=76, color="pink"),
        {"entity_id": "sensor.a_power", "name": "Office light Power", "state": "0.0", "unit_of_measurement": "W"},
        {"entity_id": "number.a_speed", "name": "Office light Effect speed", "state": "unavailable"},
        {"entity_id": "binary_sensor.hall_motion", "name": "Hall motion", "state": "off", "room": "Hall"},
        {"entity_id": "binary_sensor.front_door", "name": "Front door", "state": "off", "room": "Hall"},
        {"entity_id": "person.sir", "name": "Sir", "state": "home"},
        {"entity_id": "sensor.cpu_load", "name": "CPU load", "state": "12"}]


class FindTest(unittest.TestCase):
    def test_home_assistant_entities_become_senses_without_device_code(self):
        found = {s.name: s for s in ha_senses(ROWS)}
        self.assertEqual(set(found), {"Office light", "Office light 2", "Hall motion", "Front door", "Sir"})
        self.assertEqual(found["Office light"].state, "on, pink, 30%")
        self.assertEqual(found["Office light"].where(), "room: Office")
        self.assertEqual(found["Hall motion"].kind, "motion")
        self.assertEqual(found["Front door"].state, "closed")
        self.assertEqual(found["Sir"].where(), "room: not reported", "nothing is guessed")

    def test_the_pc_camera_reports_only_what_the_pc_knows(self):
        senses = Senses(Clock())
        senses.update_pc("onn USB 2.0 webcam", "still")
        cam = senses.get("pc.camera.onn-usb-2-0-webcam")
        self.assertEqual((cam.kind, cam.reported, cam.room), ("camera", ["plugged into this PC"], ""))
        senses.update_pc("", "")
        self.assertEqual(senses.all(), [], "unplugged in settings: gone")


class ChangeTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.senses = Senses(self.clock)
        self.assertEqual(self.senses.update_ha(ROWS), [], "the first reading is the baseline")

    def test_changes_become_percepts_in_plain_words(self):
        rows = [dict(r) for r in ROWS]
        rows[0]["state"] = "off"
        rows[5]["state"] = "on"
        rows[6]["state"] = "not_home"
        self.clock.t += 60
        texts = [t for _s, t in self.senses.update_ha(rows)]
        self.assertEqual(texts, ["Office light turned off", "Front door opened", "Sir left"])
        self.assertEqual(self.senses.update_ha(rows), [], "unchanged: no news")

    def test_somnis_own_command_is_marked(self):
        self.senses.note_command("home_control", "Office light: off")
        rows = [dict(r) for r in ROWS]
        rows[0]["state"] = "off"
        self.clock.t += 20
        self.assertEqual([t for _s, t in self.senses.update_ha(rows)],
                         ["Office light turned off (after Somni's own command)"])

    def test_a_busy_home_does_not_flood(self):
        many = [light(f"light.x{i}", f"Lamp {i}", "off", room="Den") for i in range(30)]
        senses = Senses(self.clock)
        senses.update_ha(many)
        changes = senses.update_ha([dict(r, state="on") for r in many])
        self.assertEqual(len(changes), 8)
        self.assertTrue(changes[-1][1].startswith("23 more changes"))


class BlockTest(unittest.TestCase):
    def test_related_senses_first_the_rest_counted(self):
        clock = Clock()
        senses = Senses(clock)
        senses.update_pc("onn USB 2.0 webcam", "still")
        senses.update_ha(ROWS)
        clock.t += 7200
        lines, names = senses.block("turn the office lights pink")
        text = "\n".join(lines)
        self.assertIn("- light Office light, Office light 2: room: Office; now: on, pink, 30% (since", text)
        self.assertIn('camera "onn USB 2.0 webcam": plugged into this PC; room: not reported', text)
        self.assertIn("3 more: 1 door, 1 motion, 1 presence", text)
        self.assertNotIn("Hall motion", text)
        self.assertIn("Office light", names)

    def test_no_senses(self):
        lines, names = Senses(Clock()).block("")
        self.assertEqual((lines[-1], names), ("- none connected", []))



class ServiceTest(unittest.TestCase):
    def test_changes_reach_the_journal_and_own_commands_are_marked(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest import mock

        from somni_studio.events import EventType
        from somni_studio.integrations.base import State
        from somni_studio.mind.journal import Journal
        from somni_studio.mind.service import PresenceWatch
        from somni_studio.tools.catalog import HOME

        clock = Clock()
        rows = [dict(r) for r in ROWS]
        conns = SimpleNamespace(status_of=lambda _i: SimpleNamespace(state=State.CONNECTED), config=lambda _i: {})
        mind = SimpleNamespace(webcam="onn USB 2.0 webcam", faces=False)
        studio = SimpleNamespace(settings=SimpleNamespace(mind=mind), connections=conns,
                                 bus=SimpleNamespace(client_count=0))
        with tempfile.TemporaryDirectory() as d, mock.patch.object(HOME, "states", lambda *a, **k: rows):
            journal = Journal(Path(d) / "journal.db", clock)
            watch = PresenceWatch(studio, clock, people_dir=Path(d) / "people")
            watch.mind = SimpleNamespace(journal=journal)
            watch._poll()
            watch.on_bus(EventType.TOOL_RESULT, {"name": "home_control", "ok": True, "summary": "Office light: off"})
            rows[0]["state"] = "off"
            rows[4]["state"] = "on"
            clock.t += 61
            watch._poll()
            watch._camera_saw('movement seen by the camera "onn USB 2.0 webcam"')
            texts = sorted(e.text for e in journal.recent_events(limit=10) if e.kind == "sense")
            journal.db.close()
        self.assertEqual(texts, ["Hall motion: motion detected", "Office light turned off (after Somni's own command)",
                                 'movement seen by the camera "onn USB 2.0 webcam"'])

if __name__ == "__main__":
    unittest.main()


class NoticeTest(unittest.TestCase):
    """Rules detect (code); the mind decides what to say and whether to look closer."""

    def setUp(self):
        self.clock = Clock()
        self.senses = Senses(self.clock)
        self.senses.update_ha(ROWS)

    def flip(self, index, state):
        rows = [dict(r) for r in ROWS]
        rows[index]["state"] = state
        self.clock.t += 60
        return [t for _s, t in self.senses.update_ha(rows)]

    def test_a_light_going_on_and_off_a_lot_is_noticed_once(self):
        said = []
        for i in range(6):
            said += self.flip(0, "off" if i % 2 == 0 else "on")
        flaps = [t for t in said if "times in the last 10 minutes" in t]
        self.assertEqual(flaps, ["Office light changed 4 times in the last 10 minutes"])

    def test_a_door_opening_at_night_is_a_security_matter_once_a_day(self):
        import time as _t
        lt = _t.localtime(self.clock.t)
        self.clock.t = _t.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 23, 30, 0, 0, 0, -1))
        said = self.flip(5, "on")
        self.assertIn("Front door opened at night (23:31)", said)
        self.flip(5, "off")
        self.assertFalse(any("at night" in t for t in self.flip(5, "on")), "a standing condition: once a day")

    def test_the_priority_ladder_weighs_percepts(self):
        door = next(s for s in self.senses.all() if s.kind == "door")
        light = next(s for s in self.senses.all() if s.kind == "light")
        self.assertGreater(Senses.weight(door, "Front door opened"), Senses.weight(light, "Office light turned off"))
        self.assertLess(Senses.weight(light, "Office light turned off (after Somni's own command)"), 1.0)


class SensePredictionTest(unittest.TestCase):
    def test_a_change_seen_at_the_same_hour_on_three_days_is_predicted(self):
        import tempfile
        import time as _t
        from pathlib import Path

        from somni_studio.mind import drives
        from somni_studio.mind.books import Predictions
        from somni_studio.mind.journal import Event, Journal
        clock = Clock()
        lt = _t.localtime(clock.t)
        day0 = _t.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 23, 0, 0, 0, 0, -1))
        with tempfile.TemporaryDirectory() as d:
            journal = Journal(Path(d) / "j.db", clock)
            for day in range(3):
                journal.add_event(Event("sense", "ha.light.a", "Office light turned off", "tool",
                                        ts=day0 - (3 - day) * 86400))
            clock.t = day0 - 86400 + 3600
            book = Predictions(Path(d) / "p.json", clock)
            made = drives.predict(journal, book)
            self.assertEqual([(p.kind, p.text, p.hour) for p in made], [("sense", "Office light turned off", 23)])
            journal.add_event(Event("sense", "ha.light.a", "Office light turned off", "tool", ts=day0 + 300))
            clock.t = day0 + 3 * 3600
            closed = drives.check_predictions(journal, book, None)
            journal.db.close()
        self.assertEqual([p.status for p in closed], ["hit"])


class NewFaceTest(unittest.TestCase):
    def test_meeting_someone_new_is_news_however_busy_the_camera_was(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace

        from somni_studio.mind.journal import Event, Journal
        from somni_studio.mind.service import NEW_FACE_ATTENTION, PresenceWatch
        clock = Clock()
        studio = SimpleNamespace(settings=SimpleNamespace(mind=SimpleNamespace(webcam="cam", faces=False)),
                                 connections=None, bus=SimpleNamespace(client_count=0))
        with tempfile.TemporaryDirectory() as d:
            journal = Journal(Path(d) / "j.db", clock)
            for i in range(10):
                journal.add_event(Event("sense", "pc.camera.cam", f"movement seen by the camera {i}", "tool"))
            watch = PresenceWatch(studio, clock, people_dir=Path(d) / "people")
            watch.mind = SimpleNamespace(journal=journal)
            watch._camera_saw("a face not seen before is at the camera, seen in 3 looks; kept as unnamed person 1")
            e = journal.recent_events(limit=1)[0]
            journal.db.close()
        self.assertGreaterEqual(e.attention, NEW_FACE_ATTENTION)
