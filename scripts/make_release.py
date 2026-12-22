"""Build a clean public copy of Somni Studio: the tracked files with this PC's personal details replaced.

    python scripts/make_release.py OUT_DIR

The working branch carries the owner's paths, network, places and projects in experiment logs and notes. A release
is a copy with those replaced by neutral stand-ins, then scanned for anything personal left:
the build fails and lists every hit, so a new kind of detail is caught instead of published. Nothing is pushed: the
owner reviews OUT_DIR, then it is committed onto the public branch by hand.
"""
from __future__ import annotations

import io
import re
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The owner's own details live in data/release-private.json (never tracked): {"replace": [[pattern, stand-in], ...],
# "forbidden": [pattern, ...]}. Replacements apply in order to every text file; anything matching a forbidden
# pattern afterwards stops the build. The patterns below are checked on every release, whoever makes it.
PRIVATE = ROOT / "data" / "release-private.json"
ALWAYS_FORBIDDEN = [r"(?i)[\w.+-]+@(gmail|outlook|hotmail|yahoo|icloud)\.com", r"\bhf_[A-Za-z0-9]{30,}",
                    r"\bsk-[A-Za-z0-9_-]{30,}", r"\bghp_[A-Za-z0-9]{30,}", r"(?i)-----BEGIN [A-Z ]*PRIVATE KEY"]


def private_rules() -> tuple[list[tuple[str, str]], list[str]]:
    import json
    if not PRIVATE.exists():
        print(f"note: {PRIVATE} not found: only the generic checks run")
        return [], list(ALWAYS_FORBIDDEN)
    rules = json.loads(PRIVATE.read_text(encoding="utf-8"))
    return [tuple(r) for r in rules.get("replace", [])], list(rules.get("forbidden", [])) + ALWAYS_FORBIDDEN


TEXT = {".py", ".md", ".js", ".css", ".html", ".json", ".jsonl", ".ps1", ".sh", ".toml", ".txt", ".jinja", ".cfg",
        ".yml", ".yaml", ".patch", ".bat", ".ini", ".csv", ""}


def tracked_files() -> tarfile.TarFile:
    data = subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar", "HEAD"], check=True,
                          capture_output=True).stdout
    return tarfile.open(fileobj=io.BytesIO(data))


def clean(text: str, replace) -> str:
    for pattern, stand_in in replace:
        text = re.sub(pattern, stand_in, text)
    return text


def main(out: Path) -> int:
    if out.exists() and any(out.iterdir()):
        print(f"{out} is not empty")
        return 2
    replace, forbidden = private_rules()
    hits: list[str] = []
    changed = 0
    with tracked_files() as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            raw = tar.extractfile(member).read()
            dest = out / member.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if Path(member.name).suffix.lower() in TEXT:
                try:
                    text = raw.decode("utf-8")
                except UnicodeDecodeError:
                    dest.write_bytes(raw)
                    continue
                new = clean(text, replace)
                changed += new != text
                for n, line in enumerate(new.splitlines(), 1):
                    if any(re.search(p, line) for p in forbidden):
                        hits.append(f"{member.name}:{n}: {line.strip()[:140]}")
                dest.write_bytes(new.encode("utf-8"))
            else:
                dest.write_bytes(raw)
    print(f"{changed} files had personal details replaced")
    if hits:
        print(f"{len(hits)} lines still look personal; add a stand-in or remove them:")
        print("\n".join(hits[:200]))
        return 1
    print(f"clean copy in {out}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(Path(sys.argv[1])))
