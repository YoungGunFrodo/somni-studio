"""Learned emotion concepts (docs/sentient-design.md, W8): new "emotions" are found, never declared.

Every credited reaction logs the affect levels Somni had when it acted (valence, arousal, confidence) and how the act
landed (reward). After each sleep, fit() clusters the logged states with k-means for k = 2..4 and asks one question:
does knowing which cluster a state falls in predict whether the next act lands well, better than not knowing? The
test is honest: the clusters are fitted on half the log and scored on the other half (and the halves swapped). A set
of concepts is kept only if it beats the base rate by MIN_GAIN on at least MIN_SAMPLES states; otherwise nothing is
kept and the old concepts (if any) stay until a better set is found.

A kept concept is named by its numbers and its usual cause ("low valence, high alertness; usually after: a tool
failed"), never with a human emotion word: Somni has no grounds for that word and the user would read too much into
it. The concept in force is shown in the Workspace tab and added to the feelings description.
"""
from __future__ import annotations

import json
import random
import threading
import time
from collections import Counter
from pathlib import Path

MIN_SAMPLES = 40
MIN_GAIN = 0.05
LOG_MAX = 2000
K_RANGE = (2, 3, 4)


def _dist(a, b) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def kmeans(points: list[tuple], k: int, seed: int = 0, rounds: int = 30) -> list[tuple]:
    rng = random.Random(seed)
    centres = [points[rng.randrange(len(points))]]
    while len(centres) < k:                              # k-means++: spread the starting centres
        d = [min(_dist(p, c) for c in centres) for p in points]
        total = sum(d) or 1.0
        r, acc = rng.random() * total, 0.0
        for p, w in zip(points, d):
            acc += w
            if acc >= r:
                centres.append(p)
                break
        else:
            centres.append(points[-1])
    for _ in range(rounds):
        groups = [[] for _ in centres]
        for p in points:
            groups[min(range(len(centres)), key=lambda i: _dist(p, centres[i]))].append(p)
        new = [tuple(sum(c) / len(g) for c in zip(*g)) if g else centres[i] for i, g in enumerate(groups)]
        if new == centres:
            break
        centres = new
    return centres


def nearest(p, centres) -> int:
    return min(range(len(centres)), key=lambda i: _dist(p, centres[i]))


def _accuracy(train, test, centres) -> float:
    """Predict "lands well" by the majority of the train points in the same cluster."""
    votes: dict[int, Counter] = {}
    for p, good, _ in train:
        votes.setdefault(nearest(p, centres), Counter())[good] += 1
    overall = Counter(g for _, g, _ in train).most_common(1)[0][0]
    hits = 0
    for p, good, _ in test:
        c = votes.get(nearest(p, centres))
        guess = c.most_common(1)[0][0] if c else overall
        hits += guess == good
    return hits / len(test)


def _base(train, test) -> float:
    overall = Counter(g for _, g, _ in train).most_common(1)[0][0]
    return sum(g == overall for _, g, _ in test) / len(test)


def describe(centre, causes: Counter) -> str:
    v, a, c = centre
    parts = ["low valence" if v < -0.15 else "high valence" if v > 0.3 else "even valence",
             "high alertness" if a > 0.55 else "low alertness" if a < 0.25 else "some alertness",
             "unsure" if c < 0.45 else "sure" if c > 0.7 else "fairly sure"]
    cause = causes.most_common(1)[0][0] if causes else ""
    return ", ".join(parts) + (f"; usually after: {cause}" if cause else "")


class Concepts:
    def __init__(self, path: Path | None = None, clock=time.time) -> None:
        self.path = Path(path) if path else None
        self.clock = clock
        self._lock = threading.Lock()
        self.log: list[tuple] = []              # ((v, a, c), landed_well, cause)
        self.concepts: list[dict] = []          # {"centre": [v, a, c], "name": str, "n": int, "good_share": float}
        self.last_fit: dict = {}
        self._load()

    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self.log = [(tuple(p), bool(g), c) for p, g, c in d.get("log", [])]
        self.concepts = d.get("concepts", [])
        self.last_fit = d.get("last_fit", {})

    def save(self) -> None:
        if self.path is None:
            return
        with self._lock:
            text = json.dumps({"log": [[list(p), g, c] for p, g, c in self.log], "concepts": self.concepts,
                               "last_fit": self.last_fit})
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(self.path)
        except OSError:
            pass

    def record(self, mood: dict, reward: float, cause: str = "") -> None:
        p = (float(mood.get("valence", 0.0)), float(mood.get("arousal", 0.0)), float(mood.get("confidence", 0.6)))
        with self._lock:
            self.log.append((p, reward > 0, cause[:80]))
            self.log = self.log[-LOG_MAX:]

    def fit(self) -> dict:
        """Try k = 2..4; keep the best set only if it predicts held-out reactions better than the base rate."""
        with self._lock:
            log = list(self.log)
        result = {"ts": self.clock(), "n": len(log), "kept": False}
        if len(log) < MIN_SAMPLES or len({g for _, g, _ in log}) < 2:
            result["why"] = f"{len(log)} logged states; needs {MIN_SAMPLES} with both outcomes"
            with self._lock:
                self.last_fit = result
            return result
        mixed = list(log)
        random.Random(len(log)).shuffle(mixed)          # a fixed shuffle: a split by position can mirror a rhythm
        a, b = mixed[0::2], mixed[1::2]
        base = (_base(a, b) + _base(b, a)) / 2
        best = None
        for k in K_RANGE:
            ca = kmeans([p for p, _, _ in a], k, seed=k)
            cb = kmeans([p for p, _, _ in b], k, seed=k)
            acc = (_accuracy(a, b, ca) + _accuracy(b, a, cb)) / 2
            if best is None or acc > best[1]:
                best = (k, acc)
        k, acc = best
        result.update({"base": round(base, 3), "accuracy": round(acc, 3), "k": k})
        if acc - base >= MIN_GAIN:
            centres = kmeans([p for p, _, _ in log], k, seed=k)
            members: dict[int, list] = {}
            for p, g, c in log:
                members.setdefault(nearest(p, centres), []).append((g, c))
            concepts = []
            for i, centre in enumerate(centres):
                m = members.get(i, [])
                if not m:
                    continue
                causes = Counter(c for _, c in m if c)
                concepts.append({"centre": [round(x, 3) for x in centre], "name": describe(centre, causes),
                                 "n": len(m), "good_share": round(sum(g for g, _ in m) / len(m), 3)})
            result["kept"] = True
            with self._lock:
                self.concepts = concepts
        else:
            result["why"] = f"clusters predicted {acc:.2f} vs the base rate {base:.2f}: not enough to keep"
        with self._lock:
            self.last_fit = result
        self.save()
        return result

    def current(self, levels: dict) -> dict | None:
        with self._lock:
            if not self.concepts:
                return None
            p = (levels.get("valence", 0.0), levels.get("arousal", 0.0), levels.get("confidence", 0.6))
            return self.concepts[nearest(p, [tuple(c["centre"]) for c in self.concepts])]

    def snapshot(self) -> dict:
        with self._lock:
            return {"logged": len(self.log), "concepts": list(self.concepts), "last_fit": dict(self.last_fit)}
