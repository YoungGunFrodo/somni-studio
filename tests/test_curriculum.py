"""scripts/curriculum.py: is a teacher's curriculum wide enough to learn a skill from?"""
import json
import unittest

import curriculum


def lesson(i, form, house="teach", asks=("one way", "another way")):
    return {"id": f"L-{i}", "form": form, "house": house, "asks": [f"{a} {i}" for a in asks], "steps": ["Done."],
            "goal": {"quiet": True}}


def exam_row(i, form, ask=None):
    return {"id": f"E-{i}", "form": form, "house": "farmhouse", "asks": [ask or f"exam request number {i}"],
            "goal": {"quiet": True}}


WIDE = ["do", "do", "find", "followup", "followup", "check", "verify", "change", "fails", "fails", "no-tool", "ask"]


class CurriculumTest(unittest.TestCase):
    def exam(self, forms=("do", "find", "followup", "check", "verify", "fails", "change", "ask")):
        return [exam_row(i, forms[i % len(forms)]) for i in range(14)]

    def test_a_wide_curriculum_passes(self):
        ok, lines = curriculum.check([lesson(i, f) for i, f in enumerate(WIDE)], self.exam())
        self.assertTrue(ok, lines)

    def test_one_form_in_many_words_is_not_enough(self):
        ok, lines = curriculum.check([lesson(i, "do") for i in range(20)], self.exam())
        self.assertFalse(ok)
        self.assertTrue(any("core form" in ln for ln in lines))
        self.assertTrue(any("forms (at least" in ln for ln in lines))

    def test_a_skill_with_no_way_of_going_wrong_is_not_enough(self):
        ok, lines = curriculum.check([lesson(i, f) for i, f in enumerate(WIDE) if f != "fails"] * 2, self.exam())
        self.assertFalse(ok)
        self.assertTrue(any("fails" in ln and "PROBLEM" in ln for ln in lines))

    def test_asked_one_way_is_not_enough(self):
        rows = [lesson(i, f, asks=("only way",)) for i, f in enumerate(WIDE)]
        ok, lines = curriculum.check(rows, self.exam())
        self.assertFalse(ok)
        self.assertTrue(any("asked only 1" in ln for ln in lines))

    def test_an_exam_request_nearly_a_lesson_request_is_caught(self):
        rows = [lesson(i, f) for i, f in enumerate(WIDE)]
        exam = self.exam() + [exam_row(99, "do", ask="way one 3")]        # "one way 3" in another order
        ok, lines = curriculum.check(rows, exam)
        self.assertFalse(ok)
        self.assertTrue(any("nearly the lesson request" in ln for ln in lines))

    def test_an_exam_that_skips_most_forms_is_caught(self):
        ok, lines = curriculum.check([lesson(i, f) for i, f in enumerate(WIDE)], self.exam(forms=("do", "fails")))
        self.assertFalse(ok)
        self.assertTrue(any("forms taught" in ln for ln in lines))

    def test_the_written_curricula_are_wide_enough(self):
        import teach
        for skill in ("lights", "reminders"):
            rows = json.loads((curriculum.SKILLS / f"{skill}.json").read_text(encoding="utf-8"))
            exam = json.loads((curriculum.EXAMS / f"{skill}.json").read_text(encoding="utf-8"))
            ok, lines = curriculum.check(rows, exam, lesson_houses={"teach", *teach.HOUSES},
                                         exam_houses=set(teach.EXAM_HOUSES))
            self.assertTrue(ok, (skill, lines))
            self.assertEqual(curriculum.builds(rows, exam), [], skill)


if __name__ == "__main__":
    unittest.main()
