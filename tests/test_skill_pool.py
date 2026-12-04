"""somni/skill_pool.py: taught skills join the sleep; new ones in full, older ones replayed."""
import tempfile
import unittest
from pathlib import Path

from somni_studio.somni import skill_pool

DAY = 86400.0
NOW = 1_800_000_000.0


def ex(name, n, missed=0):
    return [{"q": f"{name} q{i}", "a": f"a{i}", "origin": "missed" if i < missed else "step"} for i in range(n)]


class SkillPoolTest(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp())

    def test_new_skills_in_full_and_old_ones_replayed(self):
        skill_pool.add(self.home, "lights", ex("lights", 500, missed=20), made=NOW - 10 * DAY, taken=500)
        skill_pool.add(self.home, "cooking", ex("cooking", 60), made=NOW - DAY)
        night = skill_pool.tonight(self.home, now=NOW, seed=1, night_max=200)
        self.assertEqual(len(night), 200)
        self.assertEqual(sum(1 for e in night if e["q"].startswith("cooking")), 60, "a new skill in full")
        old = [e for e in night if e["q"].startswith("lights")]
        self.assertEqual(len(old), 140)
        self.assertTrue(all(e["origin"] == "missed" for e in old[:20]), "missed steps replayed first")

    def test_replay_keeps_its_share_when_much_is_new(self):
        skill_pool.add(self.home, "old", ex("old", 300), made=NOW - 10 * DAY, taken=300)
        skill_pool.add(self.home, "new", ex("new", 500), made=NOW)
        night = skill_pool.tonight(self.home, now=NOW, seed=1, night_max=200)
        self.assertEqual(sum(1 for e in night if e["q"].startswith("old")), 100)
        self.assertEqual(len(night), 200)

    def test_a_big_new_skill_is_taken_whole_over_nights_then_replayed(self):
        """2026-11-30: k7's 1,596 seeded examples, 400 a night: every one taken once, none twice, then replay."""
        skill_pool.add(self.home, "k7", ex("k7", 1000), made=NOW)
        seen, nights = [], 0
        while True:
            night = skill_pool.tonight(self.home, now=NOW, seed=nights, night_max=400)
            new = [e for e in night if "_skill" in e]
            if not new:
                break
            seen += [e["q"] for e in new]
            skill_pool.mark_taken(self.home, night)
            nights += 1
        self.assertEqual(nights, 3, "1,000 at 400 a night")
        self.assertEqual(len(seen), 1000)
        self.assertEqual(len(set(seen)), 1000, "none twice")
        self.assertEqual(len(skill_pool.tonight(self.home, now=NOW, night_max=400)), 400, "then replay")

    def test_a_night_that_did_not_train_moves_nothing(self):
        skill_pool.add(self.home, "k7", ex("k7", 100), made=NOW)
        first = skill_pool.tonight(self.home, now=NOW, night_max=40)
        again = skill_pool.tonight(self.home, now=NOW, night_max=40)
        self.assertEqual([e["q"] for e in first], [e["q"] for e in again], "the same ones until a sleep trains them")

    def test_nothing_taught_is_nothing(self):
        self.assertEqual(skill_pool.tonight(self.home, now=NOW), [])

    def test_the_sleep_takes_them_only_when_on(self):
        from unittest import mock

        from sleepai.models.base import TrainingExample

        from somni_studio.somni import practice_night
        skill_pool.add(self.home, "cooking", ex("cooking", 5), made=NOW)
        with mock.patch.object(practice_night, "skills_on", lambda: False):
            self.assertEqual(practice_night.practice_examples(str(self.home)), [])
        with mock.patch.object(practice_night, "skills_on", lambda: True):
            got = practice_night.practice_examples(str(self.home))
        self.assertEqual(len(got), 5)
        self.assertIsInstance(got[0], TrainingExample)
        self.assertEqual(got[0].memory_id, "skill:taught")
        self.assertTrue(got[0].formatted, "a whole prompt already: trained as it is, never cut")

    def test_the_cursor_moves_only_for_a_night_that_passed(self):
        # 2026-12-02 trial: a skills-only night was "nothing to learn", and the cursor had moved anyway. Now the
        # framework makes a candidate for it (framework/tests/test_hooks.py) and Studio's after_sleep moves the
        # cursor only when that candidate passed.
        from types import SimpleNamespace
        from unittest import mock

        from somni_studio.somni import hooks, practice_night
        skill_pool.add(self.home, "cooking", ex("cooking", 10), made=NOW)
        with mock.patch.object(practice_night, "skills_on", lambda: True),                 mock.patch.object(practice_night, "practice_on", lambda: False),                 mock.patch.object(hooks, "mark", lambda **k: None):
            for data, taken in (({"candidate": None, "status": "nothing to learn"}, 0),
                                ({"candidate": "ckpt-2", "evaluation": {"passed": False}}, 0),
                                ({"candidate": "ckpt-3", "evaluation": {"passed": True}}, 10)):
                night = hooks.StudioHooks(str(self.home))
                self.assertEqual(len(night.extra_examples(SimpleNamespace(), 1)), 10)
                night.after_sleep(SimpleNamespace(), data)
                self.assertEqual(skill_pool.skills(self.home)[0]["taken"], taken, data)

    def test_a_night_that_never_finished_took_nothing(self):
        from types import SimpleNamespace
        from unittest import mock

        from somni_studio.somni import hooks, practice_night
        skill_pool.add(self.home, "cooking", ex("cooking", 10), made=NOW)
        with mock.patch.object(practice_night, "skills_on", lambda: True),                 mock.patch.object(hooks, "mark", lambda **k: None):
            hooks.StudioHooks(str(self.home)).extra_examples(SimpleNamespace(), 1)   # then the night failed
        self.assertEqual(skill_pool.skills(self.home)[0]["taken"], 0)
        with mock.patch.object(practice_night, "skills_on", lambda: True):
            no_extra = hooks.StudioHooks(str(self.home), train_extra=False)          # a rebuild or a transfer
            self.assertEqual(no_extra.extra_examples(SimpleNamespace(), 1), [])

if __name__ == "__main__":
    unittest.main()
