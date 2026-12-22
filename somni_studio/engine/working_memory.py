"""What the model sees of a long task: the recent steps in full, the older ones as one line of notes each.

One view, used live (agent.AgentLoop, before every step) and in training (scripts/practice.lesson_steps, for every
step's prompt), so a model is trained on exactly what it will see when it runs. 2026-12-10: pilot 2's largest prompt
was 16,073 of the 16,384 tokens a conversation gets, before any task was 20 steps long; and training on whole
histories made examples of 3,000-4,000 tokens, the length of every run that crashed the card. People doing a long job
keep notes and the plan, not every detail: the request, the plan, the progress file and the newest steps stay whole;
an older step becomes one line (what was done, what came of it), and the notes say it can be looked at again.

Measured on pilot 2 (Qwen3.5-9B): shortening old results alone took the largest prompt from 14,858 to 10,730 tokens,
because the old calls themselves (whole scripts written and run) stayed; a line per step is what keeps 20 steps small.

A pure function of the messages: the same history always gives the same view, whoever asks. Old steps are folded
in blocks of FOLD_EVERY results, so the start of the prompt changes once every few steps, not at every step (the
server reuses the unchanged start of a prompt).
"""

from __future__ import annotations

import json

KEEP_FULL = 4          # the most recent tool results, always whole
FOLD_EVERY = 4         # older steps are folded this many results at a time
ARG_CHARS = 90         # of what a folded step was asked to do
RESULT_CHARS = 160     # of what came back
NOTES_HEAD = ("(My own notes of my earlier steps on this request, shortened to save room; I can look again for any "
              "of it.)")


def _short(text: str, n: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n].rstrip() + "…"


def folded_count(n_results: int) -> int:
    """How many of n tool results are folded into notes: none until there are more than KEEP_FULL, then whole blocks
    of FOLD_EVERY, so between KEEP_FULL and KEEP_FULL + FOLD_EVERY - 1 stay whole."""
    return max(0, (n_results - KEEP_FULL) // FOLD_EVERY * FOLD_EVERY)


def _args(arguments) -> str:
    if isinstance(arguments, dict):
        return _short(", ".join(f"{k}={json.dumps(v, ensure_ascii=False, default=str)}"
                                for k, v in arguments.items()), ARG_CHARS)
    return _short(arguments or "", ARG_CHARS)


def notes(messages: list[dict]) -> str:
    """One line per step of the messages: the call and what came of it; Somni's own notes and words as they were."""
    names = {}
    lines = []
    for m in messages:
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            for c in m["tool_calls"]:
                f = c.get("function") or {}
                names[c.get("id")] = len(lines)
                lines.append(f"- {f.get('name', '?')}({_args(f.get('arguments'))})")
            if str(m.get("content") or "").strip():
                lines.append(f"- I said: {_short(m['content'], RESULT_CHARS)}")
        elif role == "tool":
            i = names.get(m.get("tool_call_id"))
            got = f" -> {_short(m.get('content') or '', RESULT_CHARS)}"
            if i is None:
                lines.append(f"- {m.get('name', '?')}{got}")
            else:
                lines[i] += got
        elif role == "assistant":
            if str(m.get("content") or "").strip():
                lines.append(f"- I said: {_short(m['content'], RESULT_CHARS)}")
        else:
            lines.append(f"- {_short(m.get('content') or '', RESULT_CHARS)}")
    return NOTES_HEAD + "\n" + "\n".join(lines)


def view(messages: list[dict]) -> list[dict]:
    """The messages as the model is shown them. The input is never changed."""
    results = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    fold = folded_count(len(results))
    if not fold:
        return messages
    # The folded steps run from the call that got the first result to just before the call of the first whole one.
    start = max(i for i in range(results[0]) if messages[i].get("tool_calls"))
    end = max(i for i in range(results[fold]) if messages[i].get("tool_calls"))
    note = {"role": "system", "content": notes(messages[start:end])}
    return messages[:start] + [note] + messages[end:]
