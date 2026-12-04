"""Reactions, reward and prediction error (docs/sentient-design.md, 4).

Every act Somni starts (a remark, an answer, an action) leaves a trace with what it expected. A reaction from the user
(read from the ledger's fixed signals, the user's next words, and their behaviour) is a reward with a confidence and a
target (timing, content, action). The prediction error, reward minus expected, times the learning-rate dial, is shared
over recent traces by how recent they are and whether their target fits. What moves:
  * affect: welcome / unwelcome, with that kind of act's confidence;
  * marks: the moment the act happened in (its context, its kind, how it went), so later the gate and the memory
    center can recall "the last time I spoke while they were gaming, it went badly" (W4);
  * affect sensitivities: did the mood before the act predict the reaction?
The ledger itself is never written here: its signals stay fixed in code (mind-design, R9).
"""
from __future__ import annotations

import json
import math
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

TRACE_HALF_LIFE_S = 600.0
TRACE_KEEP_S = 3600.0
MARKS_MAX = 500

# Ledger signal -> (reward, confidence, target). The ledger's own values stay fixed in mind/ledger.py; this only says
# which kind of thing each signal is about.
LEDGER_REACTIONS = {
    "remark_liked": (1.0, 0.9, "timing"), "remark_disliked": (-1.0, 0.9, "timing"),
    "remark_ignored": (-0.2, 0.4, "timing"),
    "proposal_accepted": (1.0, 0.9, "content"), "proposal_declined": (-0.5, 0.8, "content"),
    "action_done": (0.3, 0.5, "action"), "action_failed": (-0.5, 0.7, "action"),
    "action_reverted": (-1.0, 0.9, "action"),
    "rated_useful": (1.0, 0.9, "content"), "rated_interesting": (0.7, 0.9, "content"),
    "rated_meh": (-0.2, 0.9, "content"), "rated_wrong": (-1.0, 0.9, "content"),
    "conclusion_confirmed": (0.8, 0.9, "content"), "conclusion_rejected": (-1.0, 0.9, "content"),
}

# A first reading of words, low confidence, until a better reader replaces it (W3: by meaning, with the embedding
# model). Kept small on purpose: it only has to say which way a short reply leans.
_WORDS = [
    (re.compile(r"\b(not now|later|stop (talking|it)|shut up|be quiet|leave me alone|go away|not the time)\b", re.I),
     -0.9, 0.6, "timing"),
    (re.compile(r"\b(that'?s wrong|you'?re wrong|wrong|incorrect|not what i (said|asked|meant)|no,? that'?s not)\b",
                re.I), -0.8, 0.5, "content"),
    (re.compile(r"\b(thanks|thank you|thx|perfect|great|awesome|nice|good job|love it|exactly)\b", re.I),
     0.7, 0.5, "content"),
]


def words_reaction(text: str) -> tuple[float, float, str] | None:
    for rx, reward, conf, target in _WORDS:
        if rx.search(text or ""):
            return reward, conf, target
    return None


@dataclass
class Trace:
    act_id: str
    kind: str                    # "remark:tell", "answer", "action:lights", ...
    expected: float              # the reward Somni expected, -1..1
    context: str                 # the moment's key ("using the PC|evening")
    ts: float
    targets: tuple = ("timing", "content")
    text: str = ""
    mood: dict = field(default_factory=dict)     # affect levels when it acted (did they predict the reaction?)


@dataclass
class Reaction:
    reward: float
    confidence: float
    target: str
    source: str
    ts: float = 0.0
    act_id: str = ""


class Reactions:
    def __init__(self, affect, path: Path | None = None, clock=time.time,
                 learning_rate: Callable[[], float] = lambda: 0.7, classify=words_reaction) -> None:
        self.affect, self.clock, self.learning_rate, self.classify = affect, clock, learning_rate, classify
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self.traces: deque = deque(maxlen=50)
        self.history: deque = deque(maxlen=50)    # (reaction, [(act_id, delta, share)]) for the UI
        self.marks: list[dict] = []                # moments acted in and how they went
        self.pending_notes: deque = deque(maxlen=10)
        self.on_mark: Callable[[dict], None] | None = None    # a strong mark: tag the memories on its mind (W3)
        self.on_outcome: Callable[[str, float], None] | None = None   # (act id, reward) per credited act (W5)
        self.on_trace: Callable[[dict, float, str], None] | None = None   # (mood when it acted, reward, cause) (W8)
        self._load()

    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            self.marks = json.loads(self.path.read_text(encoding="utf-8")).get("marks", [])[-MARKS_MAX:]
        except (OSError, ValueError):
            self.marks = []

    def save(self) -> None:
        if self.path is None:
            return
        with self._lock:
            text = json.dumps({"marks": self.marks[-MARKS_MAX:]})
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(self.path)
        except OSError:
            pass

    # ------------------------------------------------------------ acts
    def acted(self, act_id: str, kind: str, expected: float, context: str, targets=("timing", "content"),
              text: str = "") -> Trace:
        t = Trace(str(act_id), kind, max(-1.0, min(1.0, expected)), context, self.clock(), tuple(targets), text[:200],
                  dict(self.affect.snapshot()["levels"]))
        with self._lock:
            self.traces.append(t)
        return t

    # ------------------------------------------------------------ reactions
    def from_ledger(self, signal: str, act_id: str = "") -> Reaction | None:
        r = LEDGER_REACTIONS.get(signal)
        if r is None:
            return None
        return self.react(Reaction(r[0], r[1], r[2], f"ledger:{signal}", act_id=str(act_id or "")))

    def from_words(self, text: str) -> Reaction | None:
        """The user's message, read for how it leans; only counted when Somni acted recently."""
        if not self._live_traces():
            return None
        read = self.classify(text)
        if read is None:
            return None
        return self.react(Reaction(read[0], read[1], read[2], "words"))

    def _live_traces(self) -> list[Trace]:
        now = self.clock()
        with self._lock:
            return [t for t in self.traces if now - t.ts <= TRACE_KEEP_S]

    def react(self, r: Reaction) -> Reaction:
        r.ts = r.ts or self.clock()
        now = r.ts
        live = [t for t in self._live_traces() if (not r.act_id or t.act_id == r.act_id)]
        weights = []
        for t in live:
            if r.target not in t.targets:
                continue
            e = math.pow(0.5, max(0.0, now - t.ts) / TRACE_HALF_LIFE_S)
            weights.append((t, e))
        total = sum(w for _, w in weights) or 1.0
        lr = float(self.learning_rate())
        credited = []
        for t, w in weights:
            share = w / total
            delta = r.reward - t.expected
            step = lr * delta * share * r.confidence
            credited.append((t.act_id, round(delta, 3), round(share, 3)))
            if self.on_outcome is not None and share >= 0.5:
                try:
                    self.on_outcome(t.act_id, r.reward)
                except Exception:
                    pass
            if self.on_trace is not None and share >= 0.5 and t.mood:
                try:
                    self.on_trace(t.mood, r.reward, self._cause(t, r))
                except Exception:
                    pass
            appraisal = "welcome" if delta > 0 else "unwelcome"
            self.affect.appraise(appraisal, min(1.0, abs(step)), cause=self._cause(t, r), kind=t.kind)
            # Did the mood when it acted predict this? Low valence before an unwelcome act is a good prediction.
            mood_said_bad = t.mood.get("valence", 0.0) < 0
            self.affect.learn("unwelcome" if r.reward < 0 else "welcome", mood_said_bad == (r.reward < 0))
            with self._lock:
                self.marks.append({"ts": t.ts, "context": t.context, "kind": t.kind, "target": r.target,
                                   "valence": round(max(-1.0, min(1.0, r.reward)), 3),
                                   "strength": round(min(1.0, abs(step)), 3), "text": t.text[:120],
                                   "source": r.source})
                self.marks = self.marks[-MARKS_MAX:]
            if r.reward < -0.5 and r.confidence >= 0.5:
                self.pending_notes.append(self._cause(t, r))
            if self.on_mark is not None and abs(r.reward) >= 0.5 and r.confidence >= 0.5:
                try:
                    self.on_mark(self.marks[-1])
                except Exception:
                    pass
        with self._lock:
            self.history.append((r, credited))
        if credited:
            self.save()
        return r

    @staticmethod
    def _cause(t: Trace, r: Reaction) -> str:
        how = "welcome" if r.reward > 0 else "not welcome"
        what = f'"{t.text[:60]}"' if t.text else t.kind
        return f"{what} in a {t.context} moment was {how} ({r.source})"

    # ------------------------------------------------------------ reading back
    def similar_moments(self, context: str, kind: str = "", target: str = "timing", days: float = 60) -> dict:
        """How acts like this went in this kind of moment: {"n", "mean", "worst"} (for the gate and memory, W4)."""
        since = self.clock() - days * 86400
        with self._lock:
            ms = [m for m in self.marks if m["ts"] >= since and m["context"] == context and m["target"] == target
                  and (not kind or m["kind"].split(":")[0] == kind.split(":")[0])]
        if not ms:
            return {"n": 0, "mean": 0.0, "worst": None}
        worst = min(ms, key=lambda m: m["valence"] * m["strength"])
        return {"n": len(ms), "mean": round(sum(m["valence"] for m in ms) / len(ms), 3), "worst": worst}

    def snapshot(self) -> dict:
        with self._lock:
            return {"traces": [asdict(t) for t in list(self.traces)[-10:]][::-1],
                    "reactions": [{**asdict(r), "credited": c} for r, c in list(self.history)[-10:]][::-1],
                    "marks": len(self.marks)}
