"""The mind and Somni itself (2026-12-04): what happens to it reaches its own situation, makes it curious, and its
free time can make things in its own folder, never outside it."""
import tempfile
import types
import unittest
from pathlib import Path

from somni_studio.mind import drives
from somni_studio.mind.journal import Event, Journal
from somni_studio.mind.service import run_tool
from somni_studio.mind.situations import situation_of


class Connections:
    def config(self, _id):
        return {}

    def details(self, _id):
        return {}

    def integrations(self):
        return []

    relocate = None


def studio(home: Path, read_only=False):
    env = types.SimpleNamespace(connections=Connections(), devices=None, system_info=None, look_at_self=None,
                                machine=None)
    return types.SimpleNamespace(settings=types.SimpleNamespace(somni=types.SimpleNamespace(read_only=read_only)),
                                 engine=types.SimpleNamespace(_tool_env=env), connections=Connections(),
                                 paths=types.SimpleNamespace(home=home))


class MindSelfTest(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp())

    def test_what_happened_to_it_is_its_own_situation(self):
        e = Event("self", "ended-suddenly", "My last run ended suddenly.", "system")
        self.assertEqual(situation_of("consider", {"events": [e]}).name, "self")

    def test_it_makes_it_curious_until_thought_about(self):
        j = Journal(self.home / "journal.db")
        before = drives.levels(j)["curiosity"]["level"]
        j.add_event(Event("self", "brain-changed", "I am running on a different model now.", "system"))
        self.assertGreater(drives.levels(j)["curiosity"]["level"], before)

    def test_make_writes_only_in_its_folder(self):
        s = studio(self.home)
        ok, _ = run_tool(s, "file_write", {"path": "projects/first/notes.md", "text": "hello"})
        self.assertTrue(ok)
        self.assertEqual((self.home / "workspace" / "projects" / "first" / "notes.md").read_text(), "hello")
        outside = self.home / "outside.txt"
        ok, why = run_tool(s, "code_run", {"code": f"open(r'{outside}', 'w').write('x')", "in_my_folder": False})
        self.assertFalse(ok, why)
        self.assertFalse(outside.exists())
        ok, _ = run_tool(s, "code_run", {"code": "open('made.txt', 'w').write('mine')\nresult = 'ok'"})
        self.assertTrue(ok)
        self.assertTrue((self.home / "workspace" / "made.txt").exists())

    def test_no_restarting_or_acting_from_free_time(self):
        s = studio(self.home)
        for tool in ("fix_part", "home_control", "tool_make"):
            ok, why = run_tool(s, tool, {})
            self.assertFalse(ok)
            self.assertIn("not a tool the mind may use", why)

    def test_read_only_home_makes_nothing(self):
        ok, _ = run_tool(studio(self.home, read_only=True), "file_write", {"path": "a.txt", "text": "x"})
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
