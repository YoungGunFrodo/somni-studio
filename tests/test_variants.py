"""The model's own variations of a failure are kept only if their checks work (scripts/variants.py)."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import variants  # noqa: E402

KEYS = {"calls_include", "reply_has", "reply_has_any", "states"}
PC = {"workspace": {"trips/cornwall.md": "Wifi: seagull42", "plants/diary.md": "fern: watered 3 Dec"}}


def fails(spec, reply, calls):
    """A stand-in runner: reply_has and calls_include only."""
    ok = all(w.lower() in reply.lower() for w in spec.get("reply_has") or [])
    ok = ok and all(c in calls for c in spec.get("calls_include") or [])
    return not ok


ORIGINAL = {"calls_include": ["file_read"], "reply_has": ["seagull42"]}


class FilterTest(unittest.TestCase):
    def check(self, v):
        return variants.why_not(v, ORIGINAL, KEYS, variants.everything(PC, {}), fails, set())

    def test_grounded_variant_is_kept(self):
        self.assertIsNone(self.check({"ask": "when did I water the fern?",
                                      "check": {"calls_include": ["file_read"], "reply_has": ["3 Dec"]}}))

    def test_made_up_answer_is_left_out(self):
        self.assertIn("nowhere", self.check({"ask": "what's my locker code?",
                                             "check": {"calls_include": ["file_read"], "reply_has": ["9911"]}}))

    def test_check_that_doing_nothing_passes_is_left_out(self):
        self.assertIn("doing nothing", variants.why_not(
            {"ask": "say hi", "check": {"reply_has": []}}, {"reply_has": []}, KEYS, "", fails, set()))

    def test_guess_passes_is_left_out(self):
        v = {"ask": "what is the wifi?", "check": {"reply_has": ["seagull42"]}}
        self.assertIsNotNone(variants.why_not(v, ORIGINAL, KEYS, variants.everything(PC, {}), fails, set()))

    def test_unknown_or_other_kind_is_left_out(self):
        self.assertIn("keys", self.check({"ask": "x", "check": {"made_up": 1}}))
        self.assertIn("same kind", self.check({"ask": "x", "check": {"reply_has": ["seagull42"]}}))

    def test_variants_of_ids_and_parse(self):
        text = "Sure:\n" + json.dumps([
            {"ask": "when did I water the fern?", "check": {"calls_include": ["file_read"], "reply_has": ["3 Dec"]}},
            {"ask": "my locker code?", "check": {"calls_include": ["file_read"], "reply_has": ["0000"]}}])
        kept, left = variants.variants_of(lambda m, n: text, [{"id": "day-1", "ask": "wifi?", "spec": ORIGINAL}],
                                          PC, {}, KEYS, fails)
        self.assertEqual([k["id"] for k in kept], ["day-1-v1"])
        self.assertEqual(kept[0]["variant_of"], "day-1")
        self.assertEqual(sum(left.values()), 1)
        self.assertEqual(variants.parse("no json here"), [])


if __name__ == "__main__":
    unittest.main()
