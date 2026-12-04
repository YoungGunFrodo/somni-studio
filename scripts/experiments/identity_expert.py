"""The identity expert: who Somni is, trained once into a standing adapter (settings somni.standing_adapters).

Why a separate adapter: who the assistant is does not change night to night, but the nightly sleep grades and
retrains the identity memories with everything else, and they were the main reason sleeps failed the learning
gate. Here they are taught once, from fixed data, by context distillation: the model answers questions about
itself with the identity memories in front of it (the teacher), a check keeps the answers that agree with them,
and the adapter learns to give those answers with nothing in front of it. Only the lasting core is used
(somni/identity.py, without the swappable base model); what is connected right now stays a lookup.

    python scripts/identity_expert.py make  --name i1     # questions, answers, checked (llama.cpp, ~5 min)
    python scripts/identity_expert.py train --name i1     # the adapter (Studio's model must be unloaded)
    python scripts/identity_expert.py probe --name i1     # held-out questions, no context: base vs adapter

Held-out questions (one in five per fact) are never trained; probe asks them with no memories in the prompt, so
it measures what the weights know.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[2]
SOMNI = Path(os.environ.get("SOMNI_REPO", STUDIO.parent / "sleep-learning-ai")).resolve()   # tools, environment (read only)
FRAMEWORK = STUDIO / "framework"                 # the framework code Studio runs (inside Studio)
sys.path[:0] = [str(FRAMEWORK), str(STUDIO)]
OUT = STUDIO / "data" / "identity"
PORT = 8095

QUESTIONS_PROMPT = (
    "Somni is a home assistant. Here is something true about Somni:\n{fact}\n\n"
    "Write {n} different questions a person might ask Somni about Somni itself that this answers. Questions "
    "about the assistant, not requests to do something. Mix them: casual, formal, short, indirect, and some that "
    "wrongly assume Somni is another assistant or made by a big company. One per line, no numbering, no quotes.")
ABOUT_PROMPT = (
    "Someone said to their home assistant: {q}\n\nAre they asking about the assistant itself (what it is, its "
    "name, who made it, how it works, remembers or learns, how it talks, what it can connect to), rather than "
    "asking it to do something or about their home, schedule or the world? Answer YES or NO.")
TEACHER_SYSTEM = (
    "You are Somni. What you know about yourself:\n{facts}\n\n"
    "Answer as Somni, in Somni's style, in a sentence or two. Say only what these facts support; if they do "
    "not cover something, say you are not sure. Do not mention these notes.")
# Is every sentence backed by a fact? One yes/no over a whole answer passed everything on Qwen3-4B (0/5 made-up
# answers caught); naming the fact for each sentence, then checking that fact says it, got 10/10 (2026-11-27).
CITE_PROMPT = (
    "Numbered facts about an assistant called Somni:\n{facts}\n\nOne sentence it said: {s}\n\nWhich fact says "
    "what this sentence says? Answer with the fact's number. If no fact says it, answer 0. If the sentence is "
    "only politeness (a greeting, an offer, 'sir'), answer P. If it only says it is not sure or does not know, "
    "answer U.")
# Is the question one the facts answer? Then a probe answer must give that; if not, "not sure" is the right
# answer (i2 learned only confident answers, because honest ones were dropped, and made up "a team of developers").
COVERED_PROMPT = (
    "Facts about an assistant called Somni:\n{facts}\n\nSomeone asked it: {q}\n\nDo these facts answer that "
    "question? Answer YES or NO.")
VERIFY_PROMPT = (
    "A fact about an assistant called Somni: {f}\n\nA sentence it said: {s}\n\nDoes the fact say what the "
    "sentence says, with nothing added (no memory of the user, no feature the fact does not name)? Answer YES "
    "or NO.")


def facts() -> list[tuple[str, str]]:
    from somni_studio.somni.identity import core_memories
    return [(k, s) for k, s, _ in core_memories("") if k != "somni/base-model"]


def chat(messages: list[dict], temperature: float = 0.0, max_tokens: int = 160) -> str:
    body = json.dumps({"messages": messages, "temperature": temperature, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:   # noqa: S310 - our own server
        return json.loads(r.read())["choices"][0]["message"]["content"].strip()


def server(loras: list[Path]):
    from somni_studio.engine import llama
    from somni_studio.settings import load_settings, settings_path
    from somni_studio.somni.home import HomePaths, base_model
    s = load_settings(settings_path())
    repo = s.somni.repo_path
    model = llama.base_gguf(Path(base_model(HomePaths(s.somni.home_path))), STUDIO / "data" / "models" / "gguf", repo)
    srv = llama.LlamaServer(llama.server_exe(repo), model, loras, port=PORT, log_path=OUT / "llama-server.log")
    OUT.mkdir(parents=True, exist_ok=True)
    srv.start()
    return srv


def judged(q: str, a: str, fact_text: str) -> bool:
    """True when every sentence of the answer is politeness or said by one of the facts."""
    known = [s for _, s in facts()]
    numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(known, 1))
    for s in (x for x in re.split(r"(?<=[.!?;])\s+", a) if x.strip()):
        cite = chat([{"role": "user", "content": CITE_PROMPT.format(facts=numbered, s=s)}], max_tokens=3).upper()
        if cite.startswith(("P", "U")):
            continue
        n = int(cite[0]) if cite[:1].isdigit() else 0
        if not 1 <= n <= len(known):
            return False
        if not chat([{"role": "user", "content": VERIFY_PROMPT.format(f=known[n - 1], s=s)}],
                    max_tokens=3).upper().startswith("YES"):
            return False
    return True


ANSWERS_PROMPT = (
    "Facts about an assistant called Somni:\n{facts}\n\nSomeone asked it: {q}\nIt answered: {a}\n\n"
    "Does the answer actually answer the question the way the facts would (not dodging, not saying it does "
    "not know)? Answer YES or NO.")


def covered(q: str, fact_text: str) -> bool:
    return chat([{"role": "user", "content": COVERED_PROMPT.format(facts=fact_text, q=q)}],
                max_tokens=4).upper().startswith("YES")


def right(q: str, a: str, fact_text: str, is_covered: bool) -> bool:
    """A probe answer is right when it claims nothing beyond the facts and, where they answer the question,
    gives that answer (where they do not, saying it is not sure is right)."""
    if not judged(q, a, fact_text):
        return False
    return not is_covered or chat([{"role": "user", "content": ANSWERS_PROMPT.format(facts=fact_text, q=q, a=a)}],
                                  max_tokens=4).upper().startswith("YES")


def about_itself(q: str) -> bool:
    return chat([{"role": "user", "content": ABOUT_PROMPT.format(q=q)}], max_tokens=4).upper().startswith("YES")


UNCOVERED_PROMPT = (
    "Somni is a home assistant. Everything known about it:\n{facts}\n\nWrite {n} different questions a person "
    "might ask Somni about Somni itself that these facts do NOT answer (things they say nothing about). Mix "
    "casual, formal and short ones. One per line, no numbering, no quotes.")
RELATED_PROMPT = (
    "Numbered facts about an assistant called Somni:\n{facts}\n\nSomeone asked it: {q}\n\nWhich one fact is most "
    "closely related to that question? Answer with the fact's number, or 0 if none is.")
FIRST_PERSON_PROMPT = (
    "Somni is a home assistant. A fact about it: {f}\n\nWrite that fact as Somni would say it about itself to the "
    "user: first person, one or two sentences, nothing added or left out that matters, no 'sir'.")
UNSURE_OPENINGS = ["I'm not sure about that, sir.", "I couldn't say for certain, sir.",
                   "That I don't know, sir.", "I'm not certain, sir."]


def honest_answers(cases: list[dict], rng: random.Random) -> list[dict]:
    """For questions the facts do not answer: 'not sure' and the one related fact, in Somni's own words. The 4B
    teacher, even told the facts were silent, made something up ("developed by a team", "no public API"): only
    1 of 10 such kept answers in i5's first make was honest. Here the model only picks the related fact."""
    known = facts()
    numbered = "\n".join(f"{i}. {s}" for i, (_, s) in enumerate(known, 1))
    mine = {}
    for i, (_, s) in enumerate(known, 1):
        for _ in range(3):                                   # the first-person wording must still say the fact
            t = chat([{"role": "user", "content": FIRST_PERSON_PROMPT.format(f=s)}], temperature=0.3)
            if chat([{"role": "user", "content": VERIFY_PROMPT.format(f=s, s=t)}], max_tokens=3).upper().startswith(
                    "YES"):
                mine[i] = t
                break
    print(f"[identity] Somni's own words for {len(mine)} of {len(known)} facts", flush=True)
    out = []
    for c in cases:
        if c["split"] != "train" or c.get("covered", True):
            continue
        r = chat([{"role": "user", "content": RELATED_PROMPT.format(facts=numbered, q=c["q"])}], max_tokens=3)
        n = int(r[0]) if r[:1].isdigit() else 0
        for _ in range(2):
            a = rng.choice(UNSURE_OPENINGS)
            out.append({"q": c["q"], "a": a + (" " + mine[n] if n in mine else ""), "key": c["key"],
                        "honest": True})
    return out


def make(args) -> int:
    rng = random.Random(7)                                   # noqa: S311 - splitting data
    known = facts()
    fact_text = "\n".join(f"- {s}" for _, s in known)
    srv = server([])

    def questions(prompt: str) -> list[str]:
        raw = chat([{"role": "user", "content": prompt}], temperature=0.9, max_tokens=900)
        qs = list(dict.fromkeys(re.sub(r"^\W*\d*[.)]?\s*", "", ln).strip().strip('"') for ln in raw.splitlines()))
        qs = [q for q in qs if 8 <= len(q) <= 200 and about_itself(q)]
        rng.shuffle(qs)
        return qs
    try:
        # Whether the facts answer a question is known from how it was written, not judged: the 4B model judged
        # "Who created you?" not answered by "Somni is built from Somni Studio..." (12/16 right, 2026-11-27).
        cases = []
        for key, summary in known:
            qs = questions(QUESTIONS_PROMPT.format(fact=summary, n=args.per_fact))
            held = max(2, len(qs) // 5)
            cases += [{"key": key, "q": q, "covered": True, "split": "probe" if i < held else "train"}
                      for i, q in enumerate(qs)]
        seen = {c["q"].lower() for c in cases}
        qs = [q for q in questions(UNCOVERED_PROMPT.format(facts=fact_text, n=args.per_fact * 2))
              if q.lower() not in seen]
        held = max(2, len(qs) // 5)
        cases += [{"key": "none", "q": q, "covered": False, "split": "probe" if i < held else "train"}
                  for i, q in enumerate(qs)]
        teacher = [{"role": "system", "content": TEACHER_SYSTEM.format(facts=fact_text)}]
        examples, dropped = [], 0
        for c in cases:
            if c["split"] != "train" or not c["covered"]:
                continue                                     # not answered by the facts: honest_answers, below
            for _ in range(args.answers):
                a = chat(teacher + [{"role": "user", "content": c["q"]}], temperature=0.5)
                if judged(c["q"], a, fact_text):
                    examples.append({"q": c["q"], "a": a, "key": c["key"]})
                else:
                    dropped += 1
        examples += honest_answers(cases, rng)
    finally:
        srv.stop()
    return save_made(args, cases, examples, dropped)


CURATED = STUDIO / "scripts" / "identity_curated.json"


def curated(args) -> int:
    """Training answers written from the identity memories by a stronger model (scripts/identity_curated.json),
    held-out questions from a make (written by the local model, so the test is not in the training's words).
    Why: with Qwen3-4B as teacher and judge, made-up answers kept getting through ("encrypts all communications",
    "a team of developers") and honest ones were rare (i3: 0 of 70; i7: covered checks 12/16)."""
    made = [{**e, "key": "curated"} for e in json.loads(CURATED.read_text(encoding="utf-8"))]
    probes = [c for c in json.loads((OUT / args.probes / "cases.json").read_text(encoding="utf-8"))
              if c["split"] == "probe"]
    trained = {e["q"].lower() for e in made}
    probes = [c for c in probes if c["q"].lower() not in trained]
    cases = [{"key": "curated", "q": e["q"], "covered": True, "split": "train"} for e in made] + probes
    return save_made(args, cases, made, 0)


def save_made(args, cases: list[dict], examples: list[dict], dropped: int) -> int:
    out = OUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "cases.json").write_text(json.dumps(cases, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "examples.json").write_text(json.dumps(examples, indent=1, ensure_ascii=False), encoding="utf-8")
    n_probe = sum(c["split"] == "probe" for c in cases)
    print(f"[identity] {len(cases)} questions ({n_probe} held out); {len(examples)} answers kept, {dropped} "
          f"failed the check -> {out}", flush=True)
    return 0


def train(args) -> int:
    from sleepai.models.base import TrainingExample
    from sleepai.models.experts import ExpertTrainer

    from somni_studio.engine import llama
    from somni_studio.somni.home import HomePaths, base_model
    from somni_studio.somni.runtime import ensure_sleepai
    ensure_sleepai(FRAMEWORK)
    base = base_model(HomePaths(STUDIO / "data" / "home"))
    out = OUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    data = OUT / (args.data or args.name)                    # another make's questions and answers
    if data != out:
        import shutil
        shutil.copy(data / "cases.json", out / "cases.json")    # so probe asks the same held-out questions
        shutil.copy(data / "examples.json", out / "examples.json")
    made = json.loads((out / "examples.json").read_text(encoding="utf-8"))
    examples = [TrainingExample(e["q"], e["a"], 1.0, "new") for e in made]
    reh = json.loads((STUDIO / "data" / "home" /
                      "rehearsal-general-reasoning-writing-coding-reading-355500.json").read_text(encoding="utf-8"))
    rng = random.Random(11)                                  # noqa: S311 - shuffling training data
    rng.shuffle(reh)
    examples += [TrainingExample(r["q"], r["a"], 1.0, "replay") for r in reh[:int(args.rehearsal * len(made))]]
    if args.in_prompt:
        # Identity and rehearsal answers inside the prompt a live request carries (system message with recalled
        # memories, the offered tools), not as bare chats: c1, trained bare, answered "I cannot access the
        # weather" where base looked it up (practice 46/59): bare chats teach "answer straight away", which in
        # Studio's prompt reads as "skip the tools". Here the only new thing in that prompt is how to answer about
        # itself; the tool steps beside them show the rest is unchanged.
        from transformers import AutoTokenizer

        from somni_studio.tools.catalog import TOOLS, offered_tools
        tok = AutoTokenizer.from_pretrained(base)
        schemas = [t.schema() for t in offered_tools(list(TOOLS))]
        prefixes = [t["prefix"][:-1] for t in json.loads((STUDIO / "data" / "sim" / "practice" /
                                                           f"turns-{args.in_prompt}.json").read_text(encoding="utf-8"))
                    if t.get("prefix")]
        def live(q: str) -> str:
            return tok.apply_chat_template(rng.choice(prefixes) + [{"role": "user", "content": q}], tools=schemas,
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
        # Only the identity answers: general rehearsal stays a bare chat, or "answer a question without a tool in
        # Studio's prompt" would be taught for questions like the weather too.
        examples = [TrainingExample(live(e.question), e.answer, e.weight, e.origin) if e.origin == "new" else e
                    for e in examples]
    tools = 0
    if args.tools:
        # Winning tool turns from a practice run on the current code keep tool use where it was: i3, trained with
        # chat rehearsal only, lost scheduling and looking (practice 50/59 vs base 53-55, 2026-11-27).
        from practice import practice_examples
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(base)
        turns = json.loads((STUDIO / "data" / "sim" / "practice" / f"turns-{args.tools}.json").read_text(
            encoding="utf-8"))
        steps, _ = practice_examples(turns, tok, args.per_case)
        # All 259 steps of a practice run (up to 4.4k tokens) put training on course for ~4 h (i4): the shorter
        # ones carry the same tool habits.
        steps = [e for e in steps if len(tok(e["q"] + e["a"], add_special_tokens=False).input_ids)
                 <= args.max_tool_tokens]
        rng.shuffle(steps)
        steps = steps[:args.max_tools]
        examples += [TrainingExample(e["q"], e["a"], 1.0, "replay", formatted=e["q"].startswith("<|im_start|>"))
                     for e in steps]
        tools = len(steps)
    rng.shuffle(examples)
    print(f"[identity] {len(made)} identity answers + {len(examples) - len(made) - tools} rehearsal + {tools} "
          f"tool steps", flush=True)

    from sleepai.models import peft_trainer      # tool steps are already in the chat template's words (formatted)
    original = peft_trainer.chat_prompt

    class Student:
        adapter_dir = None
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base)
    def prompt_of(q: str) -> str:
        return q if q.startswith("<|im_start|>") else original(tok, q)
    longest = max(len(tok(prompt_of(e.question) + e.answer, add_special_tokens=False).input_ids) for e in examples)
    print(f"[identity] longest example {longest} tokens", flush=True)
    t0 = time.time()
    info = ExpertTrainer(base, str(out), gated=False, route=False, max_len=max(512, longest + 64),
                         vram_fraction=args.vram).train(Student(), examples, epochs=args.epochs, from_base=True,
                                                  out_name="identity")
    print(f"[identity] trained in {time.time() - t0:.0f} s: {info.get('steps', '?')} steps", flush=True)
    peft = llama.export_peft(out / "identity", out / "peft", base)
    import subprocess
    convert = SOMNI / "tools" / "llama.cpp-src" / "convert_lora_to_gguf.py"
    for folder in peft:
        subprocess.run([sys.executable, str(convert), "--base", str(base), "--outtype", "f16", "--outfile",
                        str(folder.with_suffix(".gguf")), str(folder)], check=True, capture_output=True)
    print(f"[identity] adapter: {peft[0].with_suffix('.gguf')}", flush=True)
    return 0


def live_prefix(turns: str) -> list[dict]:
    """The messages before the user's in a live request (the first practice turn's): Studio's system message."""
    t = json.loads((STUDIO / "data" / "sim" / "practice" / f"turns-{turns}.json").read_text(encoding="utf-8"))
    return next(x["prefix"][:-1] for x in t if x.get("prefix"))


def probe(args) -> int:
    out = OUT / args.name
    cases = [c for c in json.loads((out / "cases.json").read_text(encoding="utf-8")) if c["split"] == "probe"]
    fact_text = "\n".join(f"- {s}" for _, s in facts())
    gguf = out / "peft" / "lora-0.gguf"
    answers: dict[str, list[str]] = {}
    for label, loras in (("base", []), ("adapter", [(gguf, args.scale)])):
        srv = server(loras)
        try:
            # --context: the identity memories in the prompt, as recall puts them at wake (the live condition)
            ctx = [{"role": "system", "content": TEACHER_SYSTEM.format(facts=fact_text)}] if args.context else []
            if args.live:                                # --live: Studio's own prompt (system message, recall)
                ctx = live_prefix(args.live)
            answers[label] = [chat(ctx + [{"role": "user", "content": c["q"]}]) for c in cases]
        finally:
            srv.stop()
    srv = server([])                                         # the judge is always the base model
    try:
        result = {}
        rows = []
        cov = [c["covered"] if "covered" in c else covered(c["q"], fact_text) for c in cases]
        print(f"[identity] {sum(cov)} of {len(cases)} held-out questions are answered by the facts", flush=True)
        for label, got in answers.items():
            ok = [right(c["q"], a, fact_text, v) for c, a, v in zip(cases, got, cov, strict=True)]
            result[label] = sum(ok)
            rows += [{"label": label, "key": c["key"], "q": c["q"], "a": a, "ok": k}
                     for c, a, k in zip(cases, got, ok, strict=True)]
    finally:
        srv.stop()
    kind = "-live" if args.live else "-context" if args.context else ""
    (out / f"probe{kind}-s{args.scale}.json").write_text(
        json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    where = "Studio's prompt" if args.live else "memories in context" if args.context else "no context"
    print(f"[identity] held-out, {where}: base {result['base']}/{len(cases)}, "
          f"adapter {result['adapter']}/{len(cases)}", flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--name", default="i1")
    m.add_argument("--per-fact", type=int, default=24)
    m.add_argument("--answers", type=int, default=2)
    t = sub.add_parser("train")
    t.add_argument("--name", default="i1")
    t.add_argument("--rehearsal", type=float, default=1.0)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--data", default="", help="train on another make's data (default: --name's own)")
    t.add_argument("--tools", default="", help="practice turns (data/sim/practice/turns-X.json) mixed in")
    t.add_argument("--per-case", type=int, default=1)
    t.add_argument("--in-prompt", default="", help="practice turns whose live prompts the answers are trained in")
    t.add_argument("--max-tools", type=int, default=120)
    t.add_argument("--max-tool-tokens", type=int, default=1600)
    t.add_argument("--vram", type=float, default=0.75, help="share of the card; above it Windows spills to RAM")
    c = sub.add_parser("curated")
    c.add_argument("--name", default="c1")
    c.add_argument("--probes", default="i7", help="the make whose held-out questions test it")
    r = sub.add_parser("probe")
    r.add_argument("--name", default="i1")
    r.add_argument("--context", action="store_true", help="identity memories in the prompt, as at wake")
    r.add_argument("--live", default="", help="practice turns whose live system message the questions go in")
    r.add_argument("--scale", type=float, default=1.0, help="adapter strength (llama.cpp --lora-scaled)")
    args = p.parse_args()
    return {"make": make, "curated": curated, "train": train, "probe": probe}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
