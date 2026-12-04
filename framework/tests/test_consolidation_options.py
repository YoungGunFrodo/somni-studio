"""Consolidation options (SleepConfig mixed_practice, lookup_reading) and the route calibration's retry after an
out-of-memory error (added in Somni Studio's copy, 2026-12-02; were runtime patches there)."""
import random
import unittest
from types import SimpleNamespace
from unittest import mock

from sleepai.models.base import TrainingExample
from sleepai.sleep import consolidation


class MixedPracticeTest(unittest.TestCase):
    def test_memories_are_practised_in_pairs_with_the_teachers_own_answers(self):
        mems = [SimpleNamespace(id=f"m{i}", key=f"user/fact-{i}", value=f"v{i}") for i in range(4)]
        howto = SimpleNamespace(id="h", key="somni/how-to/later", value="the schedule tool")
        pairs = {m.id: [(f"What is fact {m.id}?", f"It is v{m.id[1:]}."), (f"Fact {m.id}?", f"v{m.id[1:]}")]
                 for m in mems}
        system = SimpleNamespace(store=None)
        with mock.patch.object(consolidation, "_teacher_pairs", lambda s, m, n: pairs.get(m.id, [])), \
                mock.patch.object(consolidation, "is_lookup", lambda m: "/how-to/" in m.key):
            out = consolidation.mixed_examples(system, mems + [howto], "new", 2)
        self.assertEqual(len(out), 2 * len(mems), "two per memory, none for the how-to")
        for e in out:
            self.assertTrue(e.question.startswith("Two questions: 1) "))
            self.assertRegex(e.answer, r"^1\) .+ 2\) .+")
            self.assertNotEqual(e.memory_id, "h")


class LookupReadingTest(unittest.TestCase):
    def test_how_tos_are_rehearsed_as_base_reading_not_trained(self):
        howto = SimpleNamespace(key="somni/how-to/new-device", value="devices_find, then home_organize", id="h1")
        fact = SimpleNamespace(key="user/dog-name", value="Rex", id="f1")

        def lookup_examples(system, m, qs, w, kind, n=None):
            return [TrainingExample(q, m.value, w, kind, m.id, context=["ctx"]) for q in qs[:n]]

        def base_reading_answers(system, lookups):
            for e, _m in lookups:
                e.answer = "Use devices_find, then home_organize."
            return {id(lookups[-1][0])}                       # one reading did not cover it: dropped
        system = SimpleNamespace(store=SimpleNamespace(eligible_for_consolidation=lambda: [howto, fact]))
        with mock.patch.object(consolidation, "is_lookup", lambda m: "/how-to/" in m.key), \
                mock.patch.object(consolidation, "lookup_examples", lookup_examples), \
                mock.patch.object(consolidation, "base_reading_answers", base_reading_answers), \
                mock.patch.object(consolidation, "_lookup_questions", lambda s, m, n: ["How?", "New lamp?", "Plug?"]):
            reading = consolidation.lookup_reading_examples(system, 3)
        self.assertEqual(len(reading), 2)
        self.assertTrue(all(e.origin == "base" and e.context and e.memory_id == "skill:lookup-reading"
                            for e in reading), "stay-out rehearsal, with what recall shows, never the how-to")


class RouteRetryTest(unittest.TestCase):
    def test_out_of_memory_halves_the_batch_with_the_same_sample(self):
        import torch

        from sleepai.models.experts import calibrate_route
        sizes = []

        class Model:
            def __init__(self):
                self.model = self

            def __call__(self, input_ids=None, attention_mask=None):
                sizes.append(len(input_ids))
                if len(input_ids) > 2:
                    raise RuntimeError("CUDA out of memory. Tried to allocate 320.00 MiB")
                ctx["scores"][0] = [torch.full((len(input_ids),), 1.0 if bool(ctx.get("memory")) else 0.05)]
        ctx = {}

        def item(stay):
            ids = torch.tensor([5, 6, 7, 8])
            return (ids, torch.tensor([-100, -100, 7, 8]), 1.0, stay)
        data = [item(False) for _ in range(6)] + [item(True) for _ in range(6)]
        calibrate_route(Model(), ctx, data, 0, "cpu", 0, random.Random(1), n=6, micro=8)  # noqa: S311
        self.assertEqual(sizes[:3], [6, 4, 2], "a batch of 8 (6 items), then 4, then 2: halved until it fits")
        self.assertTrue(all(s <= 2 for s in sizes[2:]))


if __name__ == "__main__":
    unittest.main()
