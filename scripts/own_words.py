"""The teacher's replies said in the model's own words, before training (2026-12-02; self-distillation fine-tuning,
Yang et al. 2024, arXiv 2402.13669: training on targets the model rewrote itself, keeping their content, narrows the
gap between the training data and how the model already speaks, and that gap is what makes fine-tuning forget).

Only a lesson turn's last reply is rewritten (tool calls are the teacher's steps, exactly). The base model rewrites it
(every adapter at 0); the rewrite is kept only if it keeps every number and name, most of the reply's content words,
asks when the original asks, and is not much longer; otherwise the teacher's own words stay.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/own_words.py teach-k4 teach-lights2 teach-reminders
writes data/sim/practice/turns-<name>-own.json beside each.
"""
from __future__ import annotations

import functools
import json
import re
import sys
import time
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO)]
PRACTICE = STUDIO / "data" / "sim" / "practice"

PROMPT = """A home assistant wrote this reply to its user. Say the same thing in your own words, as the assistant: the \
same facts, names, numbers and meaning, no longer than it, and call the user "sir" if it does. Reply with the new \
reply only.

The user said: {ask}
The reply: {reply}"""
STOP = {"that", "this", "with", "have", "from", "your", "they", "there", "their", "what", "when", "will", "would",
        "it's", "i've", "i'll", "sir", "the", "and", "for", "you", "are", "was", "but", "not", "now"}


def content(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z'%-]{3,}", text.lower()) if w not in STOP}


def keeps(original: str, rewrite: str) -> bool:
    """The rewrite says what the original said: its numbers and names, most of its content words, a question if it
    asked one, at most a little longer."""
    r = rewrite.strip()
    if not r or len(r) > 1.3 * len(original) + 20 or r.endswith("?") != original.strip().endswith("?"):
        return False
    if ("sir" in original.lower()) != ("sir" in r.lower()):
        return False
    must = set(re.findall(r"\d+(?:[.:]\d+)?", original))
    names = {w for i, w in enumerate(re.findall(r"\b[A-Z][a-zA-Z]+", original)) if i and w not in {"I", "Sir"}}
    if not must <= set(re.findall(r"\d+(?:[.:]\d+)?", r)) or any(n.lower() not in r.lower() for n in names):
        return False
    words = content(original)
    return not words or len(words & content(r)) / len(words) >= 0.6


def last_reply(lesson: list[dict]) -> int | None:
    for i in range(len(lesson) - 1, -1, -1):
        m = lesson[i]
        if m.get("role") == "assistant" and not m.get("tool_calls") and str(m.get("content") or "").strip():
            return i
    return None


def main(argv: list[str]) -> int:
    from somni_studio.engine import llama as llama_engine
    from somni_studio.engine import providers
    from somni_studio.settings import load_settings, settings_path
    llama_engine.LlamaServer = functools.partial(llama_engine.LlamaServer, port=8093)
    settings = load_settings(settings_path()).merged({"somni": {"read_only": True, "standing_adapters": ""}})
    llama_engine.lora_ggufs = lambda *a, **k: []
    provider = providers.LlamaProvider(settings)
    provider.load()
    backend = provider._think_backend()
    cache: dict[str, str] = {}
    try:
        for name in argv:
            turns = json.loads((PRACTICE / f"turns-{name}.json").read_text(encoding="utf-8"))
            done = kept = 0
            t0 = time.time()
            for t in turns:
                lesson = t.get("lesson") or []
                i = last_reply(lesson)
                if not t.get("passed") or i is None:
                    continue
                original = str(lesson[i]["content"])
                ask = next((str(m.get("content")) for m in lesson if m.get("role") == "user"), "")
                if original not in cache:
                    try:
                        out = backend.complete([{"role": "user", "content": PROMPT.format(ask=ask[:300],
                                                                                         reply=original)}], 160)
                    except Exception:  # noqa: BLE001 - the teacher's words stay
                        out = ""
                    out = out.strip().strip('"').strip()
                    cache[original] = out if keeps(original, out) else original
                done += 1
                if cache[original] != original:
                    kept += 1
                    lesson[i] = dict(lesson[i], content=cache[original], teacher=original)
            (PRACTICE / f"turns-{name}-own.json").write_text(json.dumps(turns, ensure_ascii=False), encoding="utf-8")
            print(f"[own-words] {name}: {kept}/{done} replies in the model's own words ({time.time() - t0:.0f} s)",
                  flush=True)
    finally:
        provider.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
