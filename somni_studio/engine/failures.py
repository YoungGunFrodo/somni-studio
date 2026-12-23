"""What went wrong inside Studio, where Somni can see it (2026-12-23, the user: "if a tool fails then somni should
know about it").

A tool that fails inside a turn already reaches the model as that call's error (CallRecord.for_model). This is the
rest: a failure in Studio's own code (an answer that broke, a sense that crashed, a tool's label), logged with
log.exception anywhere. A logging handler keeps them in <home>/failures.json, the same failure counted rather
than repeated, and look_at_myself's history shows the recent ones, so Somni can say what broke and when instead
of not knowing.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

FILE = "failures.json"
KEEP = 50          # distinct failures kept, newest first out of the file last
SHOW = 5           # shown in look_at_myself's history


class FailureLog(logging.Handler):
    """ERROR records -> <home>/failures.json: [{what, where, first, last, times}], newest last."""

    def __init__(self, home: Path) -> None:
        super().__init__(level=logging.ERROR)
        self.path = Path(home) / FILE
        self._lock2 = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            what = record.getMessage()
            if record.exc_info and record.exc_info[1] is not None:
                exc = record.exc_info[1]
                what = f"{what}: {type(exc).__name__}: {exc}"
            what = " ".join(what.split())[:300]
            now = time.time()
            with self._lock2:
                rows = load(self.path)
                same = next((r for r in rows if r["what"] == what), None)
                if same is not None:
                    rows.remove(same)
                    same.update(last=now, times=same.get("times", 1) + 1)
                    rows.append(same)
                else:
                    rows.append({"what": what, "where": record.name, "first": now, "last": now, "times": 1})
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(rows[-KEEP:], indent=1), encoding="utf-8")
                tmp.replace(self.path)
        except Exception:                       # noqa: BLE001 - logging must never fail the caller
            pass


def load(path: Path) -> list[dict]:
    try:
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
        return rows if isinstance(rows, list) else []
    except (OSError, ValueError):
        return []


def recent(home: Path, n: int = SHOW) -> list[dict]:
    """The newest failures, for look_at_myself: when, what, how many times."""
    out = []
    for r in reversed(load(Path(home) / FILE)[-n:]):
        out.append({"when": time.strftime("%Y-%m-%d %H:%M", time.localtime(r.get("last", 0))),
                    "what": r.get("what", ""), "times": r.get("times", 1)})
    return out


def install(home: Path) -> FailureLog:
    """Attach once to the root logger (a second Studio app in tests replaces the first)."""
    root = logging.getLogger()
    for h in list(root.handlers):
        if isinstance(h, FailureLog):
            root.removeHandler(h)
    h = FailureLog(home)
    root.addHandler(h)
    return h
