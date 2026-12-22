"""somni/self_predict.py: what it did becomes what it knows about itself (2026-12-04)."""
import json
import tempfile
import unittest
from pathlib import Path

from somni_studio.somni import self_predict as sp


def row(i, outcome, request="turn on the lamp", steps=None):
    return {"id": f"r{i:03d}", "request": request, "outcome": outcome, "steps": steps or []}


class SelfPredictTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rows):
        (self.home / sp.FILE).write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    def test_each_outcome_becomes_what_really_happened(self):
        fail = [{"role": "tool", "content": json.dumps({"error": "Home Assistant is not answering"})}]
        self.write([row(1, "done (checked)"), row(2, "failed", steps=fail), row(3, "partly done"),
                    row(4, "done (unchecked)"), row(5, "looked"), row(6, "no tool"),
                    row(7, "done (checked)", "dim the hall"), {"signal": "override", "of": "r007"}])
        got = {r["id"]: r for r in sp.records(self.home)}
        self.assertEqual(set(got), {"r001", "r002", "r003", "r004", "r007"}, "looking up has nothing to predict")
        self.assertEqual(got["r001"]["label"], "yes")
        self.assertIn("Home Assistant is not answering", got["r002"]["answer"])
        self.assertEqual(got["r002"]["label"], "no")
        self.assertEqual(got["r003"]["label"], "partly")
        self.assertEqual(got["r004"]["label"], "probably")
        self.assertEqual(got["r007"]["label"], "no", "undone straight after: it did not do what was wanted")

    def test_held_out_requests_are_never_trained(self):
        self.write([row(i, "done (checked)", f"request {i}") for i in range(40)])
        trained = {e.memory_id for e in sp.examples(self.home)}
        held = {f"self:{r['id']}" for r in sp.records(self.home) if sp.held_out(r["id"])}
        self.assertTrue(held)
        self.assertFalse(trained & held)
        self.assertTrue(all(e.question.startswith("If someone asked you") for e in sp.examples(self.home)))

    def test_no_file_no_examples(self):
        self.assertEqual(sp.examples(self.home), [])


class FirstWordTest(unittest.TestCase):
    def test_reads_the_prediction(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from self_predict_check import first_word
        self.assertEqual(first_word("Yes, I can turn it on."), "yes")
        self.assertEqual(first_word("<think>x</think>Probably: I did before."), "probably")
        self.assertEqual(first_word("Not right now: Home Assistant is down."), "no")
        self.assertEqual(first_word("I think so"), "?")


if __name__ == "__main__":
    unittest.main()
