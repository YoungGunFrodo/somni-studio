"""'Remember how you did that' keeps the steps that worked, not how things ended up."""
import time
import unittest
from types import SimpleNamespace

from somni_studio.engine import procedures
from somni_studio.engine.providers import _RecallingProvider

from .helpers import _ensure_path, require_somni


def call(name, args, ok=True):
    return SimpleNamespace(name=name, arguments=args, ok=ok, result={})


DIM = [call("home_states", {"area": "office"}),
       call("home_control", {"entity_id": ["light.office_light", "light.office_light_2"],
                             "action": "turn_on", "brightness_pct": 30, "color_name": None}),
       call("home_control", {"entity_id": "light.porch", "action": "turn_on"}, ok=False)]


class StepsTest(unittest.TestCase):
    def test_the_procedure_is_the_calls_that_changed_something(self):
        done = procedures.worked(DIM, {"home_control"})
        text = procedures.procedure("dim both office lights to 30 percent", done)
        self.assertEqual(text, 'How to "dim both office lights to 30 percent" (this worked, the user approved it): '
                               "home_control(entity_id=[light.office_light, light.office_light_2], "
                               "action=turn_on, brightness_pct=30).")


class ProviderTest(unittest.TestCase):
    def setUp(self):
        require_somni(self)
        _ensure_path()
        self.saved = []
        self.p = _RecallingProvider.__new__(_RecallingProvider)
        self.p.read_only = False
        self.p._save_fact = lambda fact, strength="user-confirmed", kind="", place=None: \
            self.saved.append((fact.sentence, place)) or "m1"

    def test_remember_how_after_a_turn_that_worked(self):
        self.p._note_done("dim both office lights to 30 percent", DIM)
        made = self.p._remember_how()             # the model called memory_remember_how
        self.assertIn("brightness_pct=30", made)
        sentence, place = self.saved[0]
        self.assertIn("brightness_pct=30", sentence)
        self.assertEqual(place[0], "how/dim-both-office-lights-to-30-percent")
        self.assertIn("how-to", place[1])

    def test_nothing_to_remember_without_a_recent_success(self):
        self.assertIsNone(self.p._remember_how())
        self.p._note_done("make them teal", [call("home_control", {"entity_id": "light.x"}, ok=False)])
        self.assertIsNone(self.p._remember_how())
        self.p._last_done = ("make them teal", DIM[1:2], time.monotonic() - procedures.WINDOW_S - 1)
        self.assertIsNone(self.p._remember_how(), "too long ago")

    def test_the_memory_passes_somnis_checks(self):
        from sleepai.memory.lint import lint_memory
        from sleepai.memory.store import Memory
        text = procedures.procedure("dim both office lights to 30 percent", DIM[1:2])
        m = Memory(key="how/dim", type="fact", summary=text, value=text, strength="user-confirmed",
                   sources=["episode:1", "user-confirmed"], tags=["how-to"])
        self.assertEqual(lint_memory(m), [])


if __name__ == "__main__":
    unittest.main()
