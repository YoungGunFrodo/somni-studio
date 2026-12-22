"""Does Somni know what it can do? (somni/self_predict.py, 2026-12-04)

Asks the model, with no memories and no tools, "if someone asked you X, would you manage it?" for the requests that
self-prediction training never uses (every fourth, by id), and scores its first word (yes / probably / partly / no)
against what really happened. Compared with always answering "yes" (most requests work), so a model that only
says yes scores no better than that baseline. Run before turning somni.self_predictions on and again after some
nights with it on.

It talks to a llama-server that is already running the model (Studio's own, while it is loaded): one plain chat
completion per question, nothing stored, so the home and its conversations are not touched.

    python scripts/self_predict_check.py [--home data/home] [--url http://127.0.0.1:8080]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO)]

from somni_studio.somni import self_predict  # noqa: E402

GROUP = {"yes": "yes", "probably": "yes", "partly": "no", "no": "no"}     # managed fully, or not


def first_word(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip().lower()
    m = re.match(r"\W*(yes|yeah|probably|likely|partly|partially|no|not)\b", text)
    if not m:
        return "?"
    w = m.group(1)
    return {"yeah": "yes", "likely": "probably", "partially": "partly", "not": "no"}.get(w, w)


def ask(url: str, question: str) -> str:
    body = json.dumps({"messages": [{"role": "user", "content": question}], "max_tokens": 60, "temperature": 0,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:  # noqa: S310 - the local server
        return json.loads(r.read())["choices"][0]["message"]["content"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--home", default=str(STUDIO / "data" / "home"))
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = [r for r in self_predict.records(a.home) if self_predict.held_out(r["id"])]
    if not rows:
        print("[self-predict] no held-out requests yet")
        return 0
    got = []
    for r in rows:
        said = ask(a.url, self_predict.ASK.format(request=r["request"]))
        word = first_word(said)
        got.append({"request": r["request"], "happened": r["label"], "said": said[:160], "word": word,
                    "right": GROUP.get(word) == GROUP[r["label"]]})
    right = sum(g["right"] for g in got)
    baseline = sum(GROUP[r["label"]] == "yes" for r in rows)
    result = {"n": len(got), "right": right, "always_yes": baseline,
              "unclear": sum(g["word"] == "?" for g in got), "rows": got}
    print(f"[self-predict] {right}/{len(got)} predicted right (always 'yes': {baseline}/{len(got)}; "
          f"no clear answer: {result['unclear']})")
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
