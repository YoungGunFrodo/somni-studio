"""The practice home (2026-12-08): an empty Somni home for lessons and exams of the default first sleep.

A lesson run in the real home recalls the real memories into its prompt, and the prompt is what gets trained; a first
sleep that every user's Somni gets must carry nobody's life. This home has an empty memory store and only the base
model in its config (the same model the real home runs, so lessons and exams see the prompt it will see).

    <somni>/.venv-gpu/Scripts/python.exe scripts/practice_home.py [--home data/sim/first-sleep-home] [--from-home data/home]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
DEFAULT = STUDIO / "data" / "sim" / "first-sleep-home"


def make(home: Path, base_model: str) -> Path:
    sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO)]
    from sleepai.memory.store import MemoryStore
    home.mkdir(parents=True, exist_ok=True)
    cfg = home / "config.json"
    cfg.write_text(json.dumps({"base_model": base_model}, indent=2), encoding="utf-8")
    db = home / "memory.db"
    if not db.exists():
        MemoryStore(db).db.close()
    return home


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--home", default=str(DEFAULT))
    p.add_argument("--from-home", default=str(STUDIO / "data" / "home"),
                   help="only its base_model is read (the model to practise on)")
    a = p.parse_args()
    base = json.loads((Path(a.from_home) / "config.json").read_text(encoding="utf-8")).get("base_model", "")
    home = make(Path(a.home), base)
    print(f"[practice-home] {home} (base model {base or 'default'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
