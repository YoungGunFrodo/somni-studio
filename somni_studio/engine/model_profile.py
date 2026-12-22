"""What Somni needs to know about the model it runs on, read from the model's own chat template (2026-12-10).

Why one place: Somni will change models (Qwen3-4B -> Qwen3.5-9B so far; the user asked, 2026-12-10, for a setup that
works with any model plugged in). Before this, what is particular to Qwen was spread through the code: the thinking
switch (`enable_thinking`) sent by the live agent, practice and awake memory forming; the end of an assistant turn
(`<|im_end|>`) cut off in training; Qwen3's JSON `<tool_call>` written by hand for the nightly training. Another
model would have run, trained and failed quietly. Everything model-specific is now derived here from the template
the model is served with (engine/templates/<family>.jinja when Somni brings one, otherwise the model's own), which
is the one thing every chat model ships with, so a new model needs no code, only `scripts/model_fit.py` to confirm.

What stays Somni's and the same for every model: the tools, the problems and their checks, the thinking standard
(docs/somni-thinking.md), the exam. What each model gets on its own: its trained layers (an adapter fits only the
model it was trained on).
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

# How templates switch thinking. Qwen3/3.5 and DeepSeek-style: enable_thinking; gpt-oss-style: reasoning_effort.
SWITCHES = ("enable_thinking", "reasoning_effort")
PROBE = "SOMNI-PROBE-7Q"


@dataclass(frozen=True)
class ModelProfile:
    switch: str | None = "enable_thinking"   # the template variable that turns thinking on and off (None: no switch)
    thinks: bool = True                      # the template has a thinking block (or renders reasoning_content)
    reasoning_field: bool = True             # it renders a past turn's reasoning_content (needed to train thoughts)
    native_tools: bool = True                # it renders tool definitions and tool calls itself
    turn_end: str = "<|im_end|>"             # what ends an assistant turn in its rendering
    known: bool = False                      # read from a real template (False: the old Qwen defaults)

    def think_kwargs(self, on: bool) -> dict:
        """The template variables that set thinking on or off ({} when the template has no switch)."""
        if self.switch == "enable_thinking":
            return {"enable_thinking": on}
        if self.switch == "reasoning_effort":
            return {"reasoning_effort": "medium" if on else "low"}
        return {}


QWEN_DEFAULT = ModelProfile()


def from_template(text: str) -> ModelProfile:
    """A profile from the template's text alone (what a server reports), without rendering it."""
    if not text:
        return QWEN_DEFAULT
    switch = next((s for s in SWITCHES if s in text), None)
    reasoning = "reasoning_content" in text
    return ModelProfile(switch=switch, thinks=reasoning or "<think>" in text or switch is not None,
                        reasoning_field=reasoning, native_tools="tool_calls" in text and "tools" in text,
                        turn_end=QWEN_DEFAULT.turn_end if "<|im_end|>" in text else "", known=True)


def _turn_end(tok) -> str:
    """What the template writes after an assistant's words: render one short exchange and look past the words."""
    try:
        text = tok.apply_chat_template([{"role": "user", "content": "hi"},
                                        {"role": "assistant", "content": PROBE}], tokenize=False)
    except Exception:                                   # noqa: BLE001 - a template that cannot render this is reported
        return ""                                       # by model_fit; here it only means "no known turn end"
    tail = text[text.index(PROBE) + len(PROBE):] if PROBE in text else ""
    return tail.strip().split("\n")[0].strip()


def of_tokenizer(tok) -> ModelProfile:
    """The profile of the template this tokenizer renders with (llama.tokenizer sets Somni's own when it has one).
    Kept on the tokenizer: it is asked for every rendered step."""
    cached = getattr(tok, "_somni_profile", None)
    if cached is not None:
        return cached
    text = getattr(tok, "chat_template", None)
    if isinstance(text, dict):                          # several named templates: the default one
        text = text.get("default") or next(iter(text.values()), "")
    profile = QWEN_DEFAULT
    if isinstance(text, str) and text:
        base = from_template(text)
        profile = ModelProfile(switch=base.switch, thinks=base.thinks, reasoning_field=base.reasoning_field,
                               native_tools=base.native_tools, turn_end=_turn_end(tok) or base.turn_end, known=True)
    try:
        tok._somni_profile = profile
    except AttributeError:
        pass
    return profile


def render(tok, messages: list[dict], *, think: bool, generation: bool = True, tools=None) -> str:
    """A prompt (or a whole exchange, generation=False) as the model's template writes it, thinking on or off."""
    kw = {"tools": tools} if tools is not None else {}
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation,
                                   **kw, **of_tokenizer(tok).think_kwargs(think))


_SERVED: dict[str, ModelProfile] = {}


def of_server(url: str) -> ModelProfile:
    """The profile of the model a llama-server serves (its /props report the template it renders with). Servers that
    do not say (LM Studio and others) get the old defaults: an unknown template variable is ignored by jinja, so
    sending enable_thinking to a model without it changes nothing."""
    url = url.rstrip("/")
    if url not in _SERVED:
        try:
            with urllib.request.urlopen(url + "/props", timeout=5) as r:   # noqa: S310 - the configured server
                props = json.loads(r.read())
            text = props.get("chat_template") if isinstance(props, dict) else ""
            _SERVED[url] = from_template(text) if isinstance(text, str) and text else QWEN_DEFAULT
        except urllib.error.HTTPError:
            _SERVED[url] = QWEN_DEFAULT                  # it answers but has no /props: it will not later
        except (OSError, ValueError):
            return QWEN_DEFAULT                          # not up yet: ask again next time
    return _SERVED[url]


def forget_server(url: str) -> None:
    """After the server restarts on another model."""
    _SERVED.pop(url.rstrip("/"), None)


def think_payload(payload: dict, profile: ModelProfile, on: bool) -> dict:
    """A chat request with the thinking switch set the way this model's template wants it."""
    kw = profile.think_kwargs(on)
    if kw:
        payload["chat_template_kwargs"] = {**(payload.get("chat_template_kwargs") or {}), **kw}
    return payload


def strip_thinking(text: str) -> str:
    """A reply without a thinking block a server left in the text (<think>...</think>, as Qwen and DeepSeek write)."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S)
