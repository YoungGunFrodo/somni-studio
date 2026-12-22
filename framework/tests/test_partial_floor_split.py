"""2026-12-07 (user-approved after the many-nights proof run): partial adoption, the skill floor, the held rebuild,
and one memory per detail."""
from types import SimpleNamespace
from unittest import mock

from sleepai.memory.store import Memory
from sleepai.review import morning
from sleepai.sleep import pipeline
from sleepai.sleep.evaluation import EvalResult, Gate
from sleepai.sleep.splitting import checked, split_details
from tests.helpers import TempDirCase, fact, toy_system


def fake_eval(gates, learned_ok=None):
    def ev(system, current, candidate, learned, rng, day=0):
        r = EvalResult()
        r.gates = [Gate(n, ok, 10, None, s) for n, ok, s in gates]
        r.passed = all(ok for _, ok, _ in gates)
        r.info["learned_ok"] = list(learned)[:1] if learned_ok is None else learned_ok
        return r
    return ev


class PartialAdoptionTest(TempDirCase):
    def setUp(self):
        super().setUp()
        self.system, _ = toy_system(self.tmp, dreaming=False)
        self.ids = [self.system.store.insert(fact(f"server-n{i}/port", str(8000 + i))).id for i in range(3)]

    def test_only_learning_failed_keeps_the_learned_memories(self):
        self.system.config.gates.partial_adoption = True
        with mock.patch.object(pipeline, "evaluate", fake_eval([("learning", False, 0.4), ("general", True, 0.9)])):
            data = pipeline.run_sleep(self.system, day=0)
        self.assertEqual(data["recommendation"], "adopt")
        self.assertEqual(len(data["partial"]["kept"]), 1)
        self.assertEqual(len(data["partial"]["retry"]), 2)
        cand = self.system.registry.data["candidates"][data["candidate"]]
        self.assertEqual(cand["memories"], data["partial"]["kept"])

    def test_harm_is_never_partly_adopted(self):
        self.system.config.gates.partial_adoption = True
        gates = [("learning", False, 0.4), ("calibration", False, 0.2)]
        with mock.patch.object(pipeline, "evaluate", fake_eval(gates)):
            data = pipeline.run_sleep(self.system, day=0)
        self.assertEqual(data["recommendation"], "reject")
        self.assertNotIn("partial", data)

    def test_off_by_default(self):
        with mock.patch.object(pipeline, "evaluate", fake_eval([("learning", False, 0.4)])):
            data = pipeline.run_sleep(self.system, day=0)
        self.assertEqual(data["recommendation"], "reject")


class SkillReferenceTest(TempDirCase):
    def test_approval_keeps_the_best_taught_skill_scores(self):
        system, _ = toy_system(self.tmp, dreaming=False)
        self.system = system
        morning.update_skill_reference(system, {"calibration": 1.0, "general": 0.9, "skill:reasoning": 0.5})
        morning.update_skill_reference(system, {"calibration": 0.6, "skill:reasoning": 0.7})
        import json
        ref = json.loads((system.home / "skill_reference.json").read_text(encoding="utf-8"))
        self.assertEqual(ref, {"calibration": 1.0, "skill:reasoning": 0.7})


class HeldRebuildTest(TempDirCase):
    def test_a_refused_rebuild_is_not_retried(self):
        system, _ = toy_system(self.tmp, dreaming=False, rebuild_every=1)
        self.system = system
        system.registry.add_candidate("c1", {"status": "rejected", "rebuild": True})
        system.store.insert(fact("server-x/port", "9001"))
        from sleepai.sleep.consolidation import run_consolidation
        import numpy as np
        _, res = run_consolidation(system, 1, np.random.default_rng(0), day=0)
        self.assertFalse(res.rebuild)
        self.assertTrue(res.rebuild_held)


DOG = "The user's dog Losa is 5 years old and is scared of mirrors."


class SplitDetailsTest(TempDirCase):
    def setUp(self):
        super().setUp()
        self.system, _ = toy_system(self.tmp, dreaming=False)

    def sentence(self, key, text, **kw):
        return self.system.store.insert(Memory(key=key, type="fact", summary=text, value=text,
                                               strength="user-confirmed", sources=["t"], **kw))

    def test_checked_drops_what_the_sentence_does_not_say(self):
        got = checked(SimpleNamespace(value=DOG), [
            ("the user's dog", "name", "Losa"), ("the user's dog", "age", "5"),
            ("the user's dog", "fear", "mirrors"), ("the user's dog", "colour", "brown"),        # not said
            ("the user's dog Losa", "nickname", "Losa"),                                       # value in subject
            ("the user's dog", "age", "5")])                                                   # repeated
        self.assertEqual([a for _, a, _ in got], ["name", "age", "fear"])

    def test_a_sentence_is_filed_as_one_memory_per_detail(self):
        m = self.sentence("user/dog", DOG)
        self.system.teacher = SimpleNamespace(split_details=lambda mem: [
            ("the user's dog", "name", "Losa"), ("the user's dog", "age", "5"), ("the user's dog", "fear", "mirrors")])
        out = split_details(self.system, day=0)
        self.assertEqual(out, {"split": 1, "details": 3, "retired": 0})
        age = self.system.store.active_by_key("user/dog/age")
        self.assertEqual(age.summary, "The age of the user's dog is 5.")
        self.assertEqual(age.value, "5")
        self.assertTrue(self.system.store.get(m.id).never_consolidate)
        self.assertEqual(split_details(self.system, day=0)["split"], 0)          # done once

    def test_a_changed_sentence_replaces_and_retires_details(self):
        old = self.sentence("user/dog", DOG)
        self.system.teacher = SimpleNamespace(split_details=lambda mem: [
            ("the user's dog", "name", "Losa"), ("the user's dog", "age", "5"), ("the user's dog", "fear", "mirrors")])
        split_details(self.system, day=0)
        new_text = "The user's dog Losa is 6 years old."
        self.system.store.supersede(old.id, Memory(key="user/dog", type="fact", summary=new_text, value=new_text,
                                                   strength="user-confirmed", sources=["t"]))
        self.system.teacher = SimpleNamespace(split_details=lambda mem: [
            ("the user's dog", "name", "Losa"), ("the user's dog", "age", "6")])
        out = split_details(self.system, day=0)
        self.assertEqual(out["details"], 1)                                       # only the age changed
        self.assertEqual(out["retired"], 1)                                       # the fear is gone
        self.assertEqual(self.system.store.active_by_key("user/dog/age").value, "6")
        self.assertIsNone(self.system.store.active_by_key("user/dog/fear"))

    def changed(self, old, new_text, details):
        self.system.store.supersede(old.id, Memory(key=old.key, type="fact", summary=new_text, value=new_text,
                                                   strength="user-confirmed", sources=["t"]))
        self.system.teacher = SimpleNamespace(split_details=lambda mem: details)
        return split_details(self.system, day=1)

    def test_a_new_version_with_one_detail_still_replaces_the_old_details(self):
        old = self.sentence("user/garage-key", "The spare key for the garage is under the loose tile by the door.")
        self.system.teacher = SimpleNamespace(split_details=lambda mem: [
            ("the spare garage key", "hiding place", "under the loose tile"), ("the loose tile", "location", "by the door")])
        split_details(self.system, day=0)
        out = self.changed(old, "The user moved the spare key for the garage; it is now under the stone turtle.",
                           [("the spare garage key", "hiding place", "under the stone turtle")])
        self.assertEqual(out["split"], 1)
        self.assertEqual(self.system.store.active_by_key("user/garage-key/hiding-place").value, "under the stone turtle")
        self.assertIsNone(self.system.store.active_by_key("user/garage-key/location"))       # no longer said

    def test_a_detail_the_new_sentence_still_says_is_kept(self):
        old = self.sentence("user/uncle", "The user's uncle Fave lives in Denver.")
        self.system.teacher = SimpleNamespace(split_details=lambda mem: [
            ("the user's uncle", "name", "Fave"), ("the user's uncle", "home city", "Denver")])
        split_details(self.system, day=0)
        out = self.changed(old, "Fave, the user's uncle, moved to Boise.", [("the user's uncle", "home city", "Boise")])
        self.assertEqual(out["retired"], 0)
        self.assertEqual(self.system.store.active_by_key("user/uncle/name").value, "Fave")
        self.assertEqual(self.system.store.active_by_key("user/uncle/home-city").value, "Boise")

    def test_short_facts_and_lessons_are_left_alone(self):
        self.system.store.insert(fact("server-a/port", "8080"))
        self.sentence("lesson/lights", "When the user says lights off, the assistant must turn off every light.")
        called = []
        self.system.teacher = SimpleNamespace(split_details=lambda mem: called.append(mem) or [])
        split_details(self.system, day=0)
        self.assertEqual(called, [])
