"""How well the model tells someone saying their name from a capitalised word that is not one (mind/speakers.py).

Runs the speakers regex and the IS_NAME question against a llama-server (not live Studio), e.g. the skills-check
server: python scripts/name_check.py --port 8095. Prints each miss and the score."""
from __future__ import annotations

import argparse
import json
import urllib.request

from somni_studio.mind.service import IS_NAME
from somni_studio.mind.speakers import NOT_NAMES, SAID

CASES = [  # (words, someone saying who they are?)
    ("Hi, this is Sam. Can you play some jazz?", True), ("I'm Sarah Jones", True), ("it's Priya here", True),
    ("Hey Somni, it's Marcus, is the door locked?", True), ("My name is Elena", True), ("I am Tom", True),
    ("This is Grandma Rose", True), ("hello, I'm Wei", True), ("It's Jordan, I'm back", True),
    ("It's Monday, what's on today?", False), ("I'm Canadian, so use Celsius", False),
    ("It's Netflix night, dim the lights", False), ("This is Spotify playing?", False),
    ("It's Christmas Eve, play carols", False), ("I'm Hungry, any ideas for dinner?", False),
    ("It's Saturday here, no alarms", False), ("This is Amazing, thanks", False),
    ("I'm Vegan, remember that", False), ("It's Friday, remind me at five", False),
    ("This is Office light 2 right?", False), ("I'm Exhausted", False), ("It's Raining, close the blinds", False),
]


def ask(port: int, prompt: str) -> str:
    body = json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": 3, "temperature": 0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8095)
    args = ap.parse_args()
    model = words = 0
    for text, truth in CASES:
        m = SAID.search(text)
        if not m:
            print(f"no candidate: {text}")
            model += not truth
            words += not truth
            continue
        name = m.group(1)
        said = ask(args.port, IS_NAME.format(words=text, name=name)).strip().upper().startswith("YES")
        listed = name.split()[0] not in NOT_NAMES
        model += said == truth
        words += listed == truth
        if said != truth:
            print(f"model wrong: {name!r} in {text!r} -> {said}")
    print(f"model {model}/{len(CASES)}, word list {words}/{len(CASES)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
