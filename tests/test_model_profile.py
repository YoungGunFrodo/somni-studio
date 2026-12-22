"""engine/model_profile: what Somni knows about a model comes from its chat template, for any model."""
import unittest

from somni_studio.engine import model_profile as mp
from somni_studio.engine.llama import TEMPLATES

GEMMA_LIKE = ("{% for m in messages %}<start_of_turn>{{ 'model' if m.role == 'assistant' else m.role }}\n"
              "{{ m.content }}<end_of_turn>\n{% endfor %}"
              "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}")


class Tok:
    """A tokenizer stand-in whose template is plain jinja."""
    def __init__(self, template):
        import jinja2
        self.chat_template = template
        self._t = jinja2.Environment().from_string(template)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, tools=None, **kw):
        return self._t.render(messages=messages, add_generation_prompt=add_generation_prompt, tools=tools, **kw)


class ProfileTest(unittest.TestCase):
    def test_qwen35_template(self):
        p = mp.from_template((TEMPLATES / "qwen3.5.jinja").read_text(encoding="utf-8"))
        self.assertEqual(p.switch, "enable_thinking")
        self.assertTrue(p.thinks and p.reasoning_field and p.native_tools and p.known)
        self.assertEqual(p.think_kwargs(True), {"enable_thinking": True})

    def test_a_template_without_thinking(self):
        p = mp.of_tokenizer(Tok(GEMMA_LIKE))
        self.assertIsNone(p.switch)
        self.assertFalse(p.thinks)
        self.assertEqual(p.think_kwargs(True), {})
        self.assertEqual(p.turn_end, "<end_of_turn>")
        payload = mp.think_payload({"messages": []}, p, True)
        self.assertNotIn("chat_template_kwargs", payload)    # nothing a template does not know is sent

    def test_reasoning_effort_switch(self):
        p = mp.from_template("{{ reasoning_effort }} {% for m in messages %}{{ m.content }}{% endfor %}")
        self.assertEqual(p.think_kwargs(False), {"reasoning_effort": "low"})

    def test_unknown_template_keeps_the_old_defaults(self):
        class Bare:
            def apply_chat_template(self, *a, **k):
                return ""
        self.assertEqual(mp.of_tokenizer(Bare()), mp.QWEN_DEFAULT)

    def test_render_passes_only_the_templates_switch(self):
        seen = {}

        class Spy(Tok):
            def apply_chat_template(self, messages, **kw):
                seen.update(kw)
                return super().apply_chat_template(messages, **kw)
        mp.render(Spy(GEMMA_LIKE), [{"role": "user", "content": "hi"}], think=True)
        self.assertNotIn("enable_thinking", seen)


class TrainFormatTest(unittest.TestCase):
    def test_json_is_never_written_for_another_family(self):
        import practice
        tok = Tok(GEMMA_LIKE)
        self.assertFalse(practice.json_fits(tok))
        turn = {"prefix": [{"role": "user", "content": "what's 2+2?"}],
                "lesson": [{"role": "user", "content": "what's 2+2?"},
                           {"role": "assistant", "content": "4."}], "found": []}
        practice.TRAIN_FORMAT["now"] = "json"
        try:
            steps = practice.lesson_steps(turn, tok)
        finally:
            practice.TRAIN_FORMAT["now"] = "json"
        self.assertEqual(len(steps), 1)
        q, a, kind = steps[0]
        self.assertEqual((a.strip(), kind), ("4.", "reply"))
        self.assertNotIn("<|im_end|>", a)
        self.assertTrue(q.endswith("<start_of_turn>model\n"))

    def test_auto_thinks_only_where_the_model_thought(self):
        import practice
        calls = []

        def native(tok, seen, m, schemas, think):
            calls.append(think)
            return ("q", "a")
        plain = practice._native
        practice._native = native
        practice.TRAIN_FORMAT["now"] = "auto"
        try:
            turn = {"prefix": [{"role": "user", "content": "x"}], "found": [None],
                    "lesson": [{"role": "user", "content": "x"},
                               {"role": "assistant", "content": "", "reasoning_content": "Goal: x",
                                "tool_calls": [{"function": {"name": "clock_now", "arguments": {}}}]},
                               {"role": "tool", "content": "{}"},
                               {"role": "assistant", "content": "It's noon."}]}
            kinds = [k for _q, _a, k in practice.lesson_steps(turn, Tok((TEMPLATES / "qwen3.5.jinja")
                                                                         .read_text(encoding="utf-8")))]
        finally:
            practice._native = plain
            practice.TRAIN_FORMAT["now"] = "json"
        self.assertEqual(calls, [True, False])
        self.assertEqual(kinds, ["tool", "reply"])


if __name__ == "__main__":
    unittest.main()
