"""Stay-out examples for the mind (2026-12-02): what the base model itself thinks, at real moments, so an adapter
trained on tool turns learns to leave the mind's thinking as it is.

Why: every adapter so far was trained on one kind of prompt (tool turns, or fact answers) and acts on every prompt,
so it bends the ones it never saw: with k7 on, the mind's replay set fell 50 -> 46 (arrivals cut off, greetings where
quiet was right), and the mind was switched to the base model (providers._think_backend). The fix the research points
to is in the training data: rehearse every kind of prompt the model meets with the base model's own outputs
(self-distillation: Yang et al. 2024, arXiv 2402.13669, "the distribution gap causes forgetting"), as the framework
already does for general knowledge, reasoning, coding and reading. This makes the mind's part of that.

The moments are the live journal's own (events the mind thought about), rebuilt in the replay sandbox
(somni_studio/mind/replay.py build) one by one, and thought about by the base model as the live mind does; a thought
the critic accepts (said, kept, or a quiet "drop") is kept with its exact prompt. Moments like a replay case (the
mind's test set) are left out, so the test stays a test.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/mind_stayout.py [--max 300]
writes data/sim/practice/stayout-mind.json: [{"messages": [...], "reply": "...", "outcome": "...", "event": id}]
"""
from __future__ import annotations

import argparse
import difflib
import functools
import json
import sqlite3
import sys
import time
from concurrent.futures import Future
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO)]

OUT = STUDIO / "data" / "sim" / "practice" / "stayout-mind.json"
JOURNAL = STUDIO / "data" / "home" / "mind" / "journal.db"
LOOKBACK_S = 20 * 60          # the happenings before a moment that go into its case
SIMILAR = 0.8                 # a moment this close to a replay case's text is left out
MEMORIES = [["user/address", "The user likes to be addressed as sir."],
            ["somni/identity", "I am Somni, the home assistant on the user's PC."]]
SENSES = ["camera \"USB webcam\": attached to this PC; now: someone in view",
          "light Office light, Office light 2: in the office; now: on"]


def replay_texts() -> list[str]:
    from somni_studio.mind import replay
    return [str(s.get("text", "")).lower() for c in replay.load_cases() for s in c.get("steps", []) if s.get("text")]


def moments(max_n: int, avoid: list[str]) -> list[dict]:
    """Cases from the journal: each event the mind gave attention to, with the happenings of the 20 minutes before."""
    db = sqlite3.connect(f"file:{JOURNAL}?mode=ro", uri=True)
    rows = db.execute("select id, ts, kind, subject, text, provenance, failure, attention from events "
                      "order by ts").fetchall()
    db.close()
    seen, cases = set(), []
    for i, (eid, ts, kind, subject, text, prov, failure, att) in enumerate(rows):
        if att < 0.1 or not text.strip():          # what the mind gave any attention to
            continue
        key = " ".join(text.lower().split())[:160]
        if key in seen:
            continue
        low = text.lower()
        if any(difflib.SequenceMatcher(None, low, a).ratio() >= SIMILAR for a in avoid if abs(len(a) - len(low)) < 80):
            continue
        seen.add(key)
        before = [r for r in rows[max(0, i - 12):i] if ts - r[1] <= LOOKBACK_S]
        steps = [{"ago": round(ts - r[1]) + 10, "kind": r[2], "subject": r[3], "text": r[4], "provenance": r[5],
                  "failure": bool(r[6]), "attention": float(r[7]), "thought": True} for r in before]
        steps.append({"ago": 10, "kind": kind, "subject": subject, "text": text, "provenance": prov,
                      "failure": bool(failure), "attention": float(att), "thought": False})
        cases.append({"id": f"journal-{eid}", "event": eid, "steps": steps, "memories": MEMORIES,
                      "senses": SENSES, "hour": time.localtime(ts).tm_hour, "expect": {"ok": []}})
    # Spread over the whole journal, not only its busiest stretch.
    step = max(1, len(cases) // max_n)
    return cases[::step][:max_n]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--max", type=int, default=300)
    p.add_argument("--extra-lora", nargs="*", default=[], help="the standing adapters Studio loads (off for thoughts)")
    p.add_argument("--night-lora", nargs="*", default=[])
    args = p.parse_args()

    from somni_studio.engine import llama as llama_engine
    from somni_studio.engine import providers
    from somni_studio.mind import replay
    from somni_studio.settings import load_settings, settings_path

    cases = moments(args.max, replay_texts())
    print(f"[stay-out] {len(cases)} moments from the journal", flush=True)
    llama_engine.LlamaServer = functools.partial(llama_engine.LlamaServer, port=8093)
    settings = load_settings(settings_path())
    standing = ";".join(str(Path(x).resolve()) for x in args.extra_lora)
    settings = settings.merged({"somni": {"read_only": True, "standing_adapters": standing}})
    night = [Path(n).resolve() for n in args.night_lora]
    llama_engine.lora_ggufs = lambda *a, **k: list(night)
    provider = providers.LlamaProvider(settings)
    provider.load()
    backend = provider._think_backend()           # the mind's own way: every adapter at 0
    kept, last = [], {}

    def think(messages, max_new, should_stop=None):
        f: Future = Future()
        try:
            reply = backend.complete(messages, max_new)
            last.update(messages=messages, reply=reply)
            f.set_result(reply)
        except Exception as exc:  # noqa: BLE001 - the case records it
            f.set_exception(exc)
        return f
    t0 = time.time()
    try:
        for n, case in enumerate(cases, 1):
            last.clear()
            r = replay.run_case(case, think).to_wire()
            if last and r.get("status") != "invalid":
                kept.append({"messages": last["messages"], "reply": last["reply"], "outcome": r.get("outcome"),
                             "event": case["event"]})
            if n % 25 == 0:
                print(f"[stay-out] {n}/{len(cases)} moments, {len(kept)} kept ({time.time() - t0:.0f} s)", flush=True)
    finally:
        provider.close()
    OUT.write_text(json.dumps(kept, ensure_ascii=False, indent=1), encoding="utf-8")
    outcomes: dict = {}
    for k in kept:
        outcomes[k["outcome"]] = outcomes.get(k["outcome"], 0) + 1
    print(f"[stay-out] {len(kept)}/{len(cases)} kept {outcomes} in {time.time() - t0:.0f} s -> {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
