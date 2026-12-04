"""Can Somni learn the habit of looking up its tools, from its own experience, without memorising any tool?

The user (2026-11-25): "maybe you just need to train it to make the call to look up a tool, that way it doesnt
memorize IDs it just memorizes that it should lookup the available tools." This builds that night's lesson from
the logged tool turns (<home>/tool_lessons.jsonl) and trains it, the way a sleep would:

1. Past turns only. Days before the test day are the experience; the test day (the 2026-11-25 morning, which
   chat_replay.py replays) is never trained on: learn from the past, be tested on what came after.
2. The teacher (the same base model, on llama.cpp) labels each request: NONE (no tool needed) or NEED: what to
   check or do, in a few words. A need is kept only if the tool search finds the tools that turn really used:
   the label is checked against what worked, never written by hand.
3. Rewordings of each request (as sleep's styled questions do) carry the same label.
4. The target is the call itself, find_tools {"need": ...}, in the chat format's own tool-call form, after the
   same instructions and conversation the assistant sees awake, with only find_tools offered. No tool names,
   device ids or arguments are in any target, so none can be memorised. NONE requests teach a plain answer.
   The base model's own answers to the home's rehearsal set are mixed in (general knowledge kept).
5. One plain adapter (an expert with no router: a LoRA), exported for llama.cpp.

Then: scripts/chat_replay.py --offer lookup --extra-lora <the adapter> measures it on the test day, against
--offer all. The camera tool did not exist before the test day, so finding it is the test that the habit, not a
tool, was learned.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/tool_habit_sim.py
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[2]
SOMNI = Path(os.environ.get("SOMNI_REPO", STUDIO.parent / "sleep-learning-ai")).resolve()   # tools, environment (read only)
FRAMEWORK = STUDIO / "framework"                 # the framework code Studio runs (inside Studio)
sys.path[:0] = [str(FRAMEWORK), str(STUDIO / "scripts"), str(STUDIO)]

TEST_DAY = 739945                   # 2026-11-25: the morning chat_replay.py replays
OUT = STUDIO / "data" / "sim" / "tool-habit"
PORT = 8093

LABEL_PROMPT = """A home assistant can do these things: {tools}.

The conversation so far:
{conversation}

The user now says: {request}

Does handling this need one of those tools (to check something, look something up, or change something)?
Reply with exactly one line: NONE, or NEED: <in a few plain words, what to check or do, in the user's terms>."""

REWORD_PROMPT = """Write {n} different ways a person might say this to their home assistant, keeping exactly what
they mean. One per line, nothing else.

{request}"""


def complete(url: str, prompt: str, max_new: int = 80) -> str:
    from somni_studio.engine.agent import ServerBackend
    return ServerBackend(url).complete([{"role": "user", "content": prompt}], max_new)


def lessons() -> list[dict]:
    rows = []
    for line in (STUDIO / "data" / "home" / "tool_lessons.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return [r for r in rows if r.get("day", 0) < TEST_DAY and r.get("request")]


def used_tools(row: dict) -> set[str]:
    return {c["function"]["name"] for s in row.get("steps", []) if s.get("tool_calls") for c in s["tool_calls"]
            if c["function"]["name"] != "find_tools"}


def conversation(before: list[dict]) -> str:
    return "\n".join(f"{m['role'].title()}: {str(m.get('content', ''))[:200]}" for m in before[-4:]
                     if m.get("role") in ("user", "assistant")) or "(nothing before this)"


def label(url: str, row: dict, index, tools) -> tuple[str, str] | None:
    """('none', '') or ('need', words), checked against the tools the turn really used; None if unsure."""
    prompt = LABEL_PROMPT.format(tools="; ".join(t.title for t in tools),
                                 conversation=conversation(row.get("before") or []), request=row["request"])
    line = next((ln.strip() for ln in complete(url, prompt, 40).splitlines() if ln.strip()), "")
    m = re.match(r"^\W*(NONE|NEED)\b\W*(.*)$", line, re.I)
    if not m:
        return None
    worked = used_tools(row) if str(row.get("outcome", "")).startswith(("done", "looked")) else set()
    if m.group(1).upper() == "NONE":
        return None if worked else ("none", "")
    need = m.group(2).strip()[:120]
    names = {t.name for t in tools} | {t.name.replace("_", " ") for t in tools}
    if any(n in need.lower() for n in names):
        return None                                     # a tool's name: the habit must not be a name
    found = {t.name for t in index.rank(tools, need, 5)}
    if not found or (worked and not worked & found):
        return None                                     # the search would not find what worked: not a lesson
    return "need", need


def rewordings(url: str, request: str, n: int) -> list[str]:
    text = complete(url, REWORD_PROMPT.format(n=n, request=request), 160)
    out = [re.sub(r"^\W*\d*[.)]?\s*", "", ln).strip() for ln in text.splitlines()]
    return [o for o in out if 3 <= len(o) <= 200 and o.lower() != request.lower()][:n]


def render(tok, before: list[dict], request: str, find_tools: dict, system: dict, now: dict) -> str:
    msgs = [system, *[m for m in before if m.get("role") in ("user", "assistant")][-4:], now,
            {"role": "user", "content": request}]
    return tok.apply_chat_template(msgs, tools=[find_tools], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def build(url: str, tok, args) -> list:
    from sleepai.models.base import TrainingExample

    from somni_studio.engine.agent import context_message, system_message
    from somni_studio.tools import catalog
    from somni_studio.tools.lookup import ToolIndex
    tools = [t for t in catalog.TOOLS if t.name != "find_tools"]
    index = ToolIndex()                                  # words only: nothing learned from use leaks in
    find_tools = catalog.BY_NAME["find_tools"].schema()
    import chat_replay
    system = system_message(devices=[f"{s['attributes']['friendly_name']} ({e})"
                                     for e, s in chat_replay.SimHouse().states.items()])
    now = context_message([], notes=["It is now " + time.strftime("%A %d %B %Y, %H:%M") + "."])
    rng = random.Random(7)                               # noqa: S311 - shuffling training data
    out, kept = [], {"need": 0, "none": 0, "unsure": 0}
    for row in lessons():
        got = label(url, row, index, tools)
        if got is None:
            kept["unsure"] += 1
            continue
        kind, need = got
        kept[kind] += 1
        before = row.get("before") or []
        asks = [row["request"], *rewordings(url, row["request"], args.rewordings)]
        for ask in asks:
            prompt = render(tok, before, ask, find_tools, system, now)
            if kind == "need":
                answer = '<tool_call>\n' + json.dumps({"name": "find_tools", "arguments": {"need": need}}) + \
                         '\n</tool_call>'
            else:
                answer = complete(url, ask, 80).strip() or "Of course."
            out.append(TrainingExample(prompt, answer, 1.0, "habit", formatted=True))
    print(f"[habit] lessons kept: {kept}; examples {len(out)}", flush=True)
    reh = json.loads((STUDIO / "data" / "home" /
                      "rehearsal-general-reasoning-writing-coding-reading-355500.json").read_text(encoding="utf-8"))
    rng.shuffle(reh)
    out += [TrainingExample(r["q"], r["a"], 1.0, "replay") for r in reh[:int(args.rehearsal * len(out))]]
    rng.shuffle(out)
    (OUT / "examples.json").write_text(json.dumps([{"q": e.question, "a": e.answer, "origin": e.origin}
                                                  for e in out], indent=1), encoding="utf-8")
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--rewordings", type=int, default=3)
    p.add_argument("--rehearsal", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=3)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    from sleepai.models import peft_trainer
    from transformers import AutoTokenizer

    from somni_studio.engine import llama
    from somni_studio.somni.home import HomePaths, base_model
    from somni_studio.somni.runtime import ensure_sleepai
    ensure_sleepai(FRAMEWORK)
    base = base_model(HomePaths(STUDIO / "data" / "home"))
    tok = AutoTokenizer.from_pretrained(base)

    # 1-4: the lesson, labelled by the teacher on llama.cpp (then the card is freed for training)
    server = llama.LlamaServer(llama.server_exe(SOMNI), STUDIO / "data" / "models" / "gguf" /
                               "Qwen3-4B-Instruct-2507-Q8_0.gguf", [], port=PORT, log_path=OUT / "teacher.log")
    server.start()
    try:
        examples = build(server.url, tok, args)
    finally:
        server.stop()

    # 5: train one plain expert; the habit prompts are already rendered (formatted examples, taken as they are)
    from sleepai.models.experts import ExpertTrainer

    class Student:
        adapter_dir = None
    t0 = time.time()
    # Room for the whole prompt and the call: the trainer's default (384 tokens) cut these 550-670-token
    # examples before the answer, so nothing would have been learned.
    longest = max(len(tok(e.question + e.answer + tok.eos_token, add_special_tokens=False).input_ids)
                  for e in examples)
    print(f"[habit] longest example {longest} tokens", flush=True)
    info = ExpertTrainer(base, str(OUT), gated=False, route=False, max_len=longest + 8).train(
        Student(), examples, epochs=args.epochs, from_base=True, out_name="habit")
    print(f"[habit] trained in {time.time() - t0:.0f} s: {info.get('steps', '?')} steps", flush=True)

    peft = llama.export_peft(OUT / "habit", OUT / "peft", base)
    import subprocess
    convert = SOMNI / "tools" / "llama.cpp-src" / "convert_lora_to_gguf.py"
    for folder in peft:
        subprocess.run([sys.executable, str(convert), "--base", str(base), "--outtype", "f16", "--outfile",
                        str(folder.with_suffix(".gguf")), str(folder)], check=True, capture_output=True)
    print(f"[habit] adapter: {peft[0].with_suffix('.gguf')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
