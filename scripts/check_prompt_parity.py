"""Do training prompts read exactly as the live model server writes them? (docs/evaluation-2026-12-12.md, rule 1.)

Every training run starts with this. For a sample of tries it renders each step's prompt the way training does
(practice.lesson_steps), records what that render was given (the messages, the tools offered, thinking on or off),
asks the running llama-server to render the same (POST /apply-template), and compares. A difference stops the run:
the 2026-12-11 focus run trained 9 hours on prompts that lacked a tool live Somni always offers.

    python scripts/check_prompt_parity.py --tries own-X.partial.jsonl [--url http://127.0.0.1:8080] [--n 12]
Exit 0 when every sampled step matches, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "framework"), str(ROOT / "scripts")]


def server_render(url: str, messages: list[dict], tools: list[dict], think: bool) -> str:
    body = json.dumps({"messages": messages, "tools": tools, "chat_template_kwargs": {"enable_thinking": think}})
    req = urllib.request.Request(url.rstrip("/") + "/apply-template", body.encode("utf-8"),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 - the local model server
            return json.loads(r.read())["prompt"]
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"the server could not render these messages ({exc.code}): "
                         f"{exc.read().decode('utf-8', 'replace')[:600]}\nfirst message roles: "
                         f"{[m.get('role') for m in messages][:8]}") from exc


def first_difference(a: str, b: str) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return -1 if len(a) == len(b) else min(len(a), len(b))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tries", required=True)
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--n", type=int, default=12, help="tries sampled (every step of each is checked)")
    p.add_argument("--base", default="")
    a = p.parse_args()

    import practice
    from somni_studio.engine import llama
    from somni_studio.somni.home import HomePaths, base_model
    practice.TRAIN_FORMAT["now"] = "auto"
    tok = llama.tokenizer(a.base or base_model(HomePaths(ROOT / "data" / "home")))
    seen_inputs: list[tuple] = []
    plain = practice.model_profile.render

    def render(tok_, messages, think=True, tools=None, generation=True):
        out = plain(tok_, messages, think=think, tools=tools, generation=generation)
        if generation:
            seen_inputs.append((json.loads(json.dumps(messages, default=str)), tools, think, out))
        return out
    practice.model_profile.render = render
    tries = [json.loads(x) for x in Path(a.tries).read_text(encoding="utf-8").splitlines() if x.strip()]
    tries = [t for t in tries if t.get("lesson") and t.get("prefix")]
    random.Random(7).shuffle(tries)
    bad = checked = 0
    for t in tries[:a.n]:
        seen_inputs.clear()
        practice.lesson_steps(t, tok)
        for messages, tools, think, ours in seen_inputs:
            theirs = server_render(a.url, messages, tools or [], think)
            checked += 1
            if theirs != ours:
                bad += 1
                i = first_difference(ours, theirs)
                print(f"DIFFERENT {t['id']} step {checked}: at char {i}\n  training: {ours[max(0, i - 80):i + 80]!r}"
                      f"\n  server:   {theirs[max(0, i - 80):i + 80]!r}")
    practice.model_profile.render = plain
    print(f"{checked - bad}/{checked} step prompts identical to the server's")
    return 0 if checked and not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
