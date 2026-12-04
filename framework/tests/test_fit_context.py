"""Trimming a lookup-practice example to fit: retrieved memories go, the one the answer cites stays."""
import unittest
from types import SimpleNamespace

from sleepai.models.peft_trainer import chat_prompt, cited, fit_context


class WordTokenizer:
    eos_token = "</s>"

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=text.split())

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return " ".join(m["content"] for m in msgs)


def mem(key, words=20):
    return SimpleNamespace(key=key, status="active", strength="verified", summary=" ".join(["word"] * words))


class FitContextTest(unittest.TestCase):
    def room_for(self, ex, items):
        """A limit with room for `items` retrieved memories, the question and the answer."""
        tok = WordTokenizer()
        return len(tok(chat_prompt(tok, ex.question, ex.context[:items])).input_ids) +             len(tok(ex.answer + tok.eos_token).input_ids)

    def example(self):
        return SimpleNamespace(question="what is the vault code?", answer="1042\n[memory: vault/code]",
                               context=[mem("vault/code"), mem("other/a"), mem("other/b"), mem("other/c")])

    def test_the_cited_memory_stays_while_others_go(self):
        ex = self.example()
        self.assertEqual(cited(ex), {"vault/code"})
        ex.context = [ex.context[1], ex.context[2], ex.context[0], ex.context[3]]   # cited one not first
        prompt = fit_context(WordTokenizer(), ex, self.room_for(ex, 2))
        self.assertEqual(prompt.count("vault/code"), 1)
        self.assertEqual(prompt.count("other/"), 1)

    def test_everything_fits_nothing_is_dropped(self):
        prompt = fit_context(WordTokenizer(), self.example(), 10_000)
        self.assertEqual(prompt.count("other/"), 3)

    def test_an_uncited_answer_trims_from_the_end_as_before(self):
        ex = self.example()
        ex.answer = "1042"
        prompt = fit_context(WordTokenizer(), ex, self.room_for(ex, 2))
        self.assertIn("vault/code", prompt)
        self.assertNotIn("other/c", prompt)


if __name__ == "__main__":
    unittest.main()
