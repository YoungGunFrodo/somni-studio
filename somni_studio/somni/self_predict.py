"""Knowing what it can do, from what it actually did (2026-12-04).

The user wants Somni self-aware "in the way a person is": learned from experience, never prompted. A person knows
they can't fix the car because they tried. So each real request Somni acted on becomes, at sleep, a question about
itself ("if someone asked you this, would you manage it?") whose answer is what really happened: done and checked,
done but not checked, partly, failed (with the real error), or undone by someone afterwards. Trained into the
weights, its sense of what it can do follows its record instead of a guess. (Training a model on its own past
behaviour is the one method with published evidence for better self-prediction: Binder et al., "Looking Inward",
2024.)

Every fourth request (by its id) is never trained: scripts/self_predict_check.py asks the model about those and
scores its predictions against what happened, before and after, so it shows whether self-knowledge really grew.
Off until measured (somni.self_predictions).
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)

FILE = "tool_lessons.jsonl"
MAX_EXAMPLES = 60
ASK = 'If someone asked you "{request}", would you manage it?'


def held_out(row_id: str) -> bool:
    return int(hashlib.sha1(str(row_id).encode()).hexdigest(), 16) % 4 == 0


def _error(steps) -> str:
    """The last tool error in a turn, short."""
    for m in reversed(steps or []):
        if isinstance(m, dict) and m.get("role") == "tool":
            text = str(m.get("content") or "")
            try:
                data = json.loads(text)
                err = data.get("error") if isinstance(data, dict) else None
            except ValueError:
                err = text if "error" in text.lower() else None
            if err:
                return str(err).strip().rstrip(".")[:140]
    return ""


def records(home: str | Path) -> list[dict]:
    """[{id, request, label, answer}] for the requests it acted on (looking things up is left out: nothing to
    predict), newest last. A turn someone undid soon after (a world 'override' signal) counts as not managed."""
    path = Path(home) / FILE
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError):
        return []
    undone = {r.get("of") for r in rows if r.get("signal") == "override"}
    out = []
    for r in rows:
        request, kind = str(r.get("request") or "").strip(), r.get("outcome")
        if not request or kind not in ("done (checked)", "done (unchecked)", "partly done", "failed"):
            continue
        err = _error(r.get("steps"))
        if r.get("id") in undone:
            label, answer = "no", ("No. When I was asked this I thought I had done it, but it was undone straight "
                                   "after, so it did not do what was wanted.")
        elif kind == "done (checked)":
            label, answer = "yes", "Yes. When I was asked this, I did it and checked that it worked."
        elif kind == "done (unchecked)":
            label, answer = "probably", "Probably. When I was asked this I did it, but I could not check that it worked."
        elif kind == "partly done":
            label, answer = "partly", "Only partly. When I was asked this, part of it failed" + (f": {err}." if err else ".")
        else:
            label, answer = "no", "No. When I was asked this, it failed" + (f": {err}." if err else ".")
        out.append({"id": r.get("id"), "request": request[:200], "label": label, "answer": answer})
    return out


def examples(home: str | Path, example=None) -> list:
    """Training examples from the requests not held out, newest first, at most MAX_EXAMPLES."""
    if example is None:
        from sleepai.models.base import TrainingExample as example
    rows = [r for r in records(home) if not held_out(r["id"])][::-1][:MAX_EXAMPLES]
    return [example(ASK.format(request=r["request"]), r["answer"], 1.0, "self-prediction", f"self:{r['id']}")
            for r in rows]


def on() -> bool:
    try:
        from ..settings import load_settings, settings_path
        return bool(getattr(load_settings(settings_path()).somni, "self_predictions", False))
    except Exception:  # noqa: BLE001 - no settings: off
        return False
