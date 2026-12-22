"""Does the self-test give the same verdicts when llama.cpp answers it? (somni/llama_judge.py, 2026-12-04)

The same expert folder, the same questions, scored by the framework's own _score, three ways:
  hf          PyTorch, the 4-bit training copy of the base, the experts (what the self-test does now)
  llama       llama.cpp, the 8-bit base, the same experts (the judge without standing adapters)
  llama+std   llama.cpp, the 8-bit base, the standing adapters, the experts (the model Somni really answers with)
Question sets: general, reasoning, reading, coding (the gates' own probes) and the memories' recall probes
(probes.json, asked without memories in front). Prints each score and the seconds each took.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/experiments/judge_parity.py --experts data/home/adapters/<folder>
Results: data/home/teach/judge-parity.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO)]

from sleepai import evalsets  # noqa: E402
from sleepai.sleep.evaluation import _score  # noqa: E402
from sleepai.skills import get  # noqa: E402


def question_sets(home: Path) -> dict:
    sets = {"general": (evalsets.general_probes(), "correct"), "coding": (evalsets.coding_probes(), "python")}
    for pack in get(["reasoning", "reading"]):
        if pack.probes:
            sets[pack.name] = (pack.probes(), pack.probe_mode)
    try:
        cache = json.loads((home / "probes.json").read_text(encoding="utf-8"))
        recall = [p for entry in cache.values() for p in (entry.get("probes", entry) if isinstance(entry, dict)
                                                          else entry) if isinstance(p, dict) and "question" in p]
        if recall:
            sets["recall"] = (recall[:120], "correct")
    except (OSError, ValueError, AttributeError):
        pass
    return sets


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experts", required=True, help="the candidate's expert folder")
    ap.add_argument("--home", default=str(STUDIO / "data" / "home"))
    ap.add_argument("--skip-hf", action="store_true")
    a = ap.parse_args()
    from somni_studio.lab import jobs
    from somni_studio.settings import STUDIO_ROOT, load_settings, settings_path
    from somni_studio.somni.home import HomePaths, base_model
    from somni_studio.somni.llama_judge import JudgeServer, LlamaJudge
    from sleepai.models import hf
    home = Path(a.home)
    base = base_model(HomePaths(home))
    settings = load_settings(settings_path())
    sets = question_sets(home)
    print(f"[parity] base {base}; sets " + ", ".join(f"{k} {len(v[0])}" for k, v in sets.items()), flush=True)
    out_file = home / "teach" / "judge-parity.json"
    try:
        out = json.loads(out_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        out = {}
    out.setdefault("experts", a.experts)

    def run(label, student):
        res = out.setdefault(label, {})
        for name, (probes, mode) in sets.items():
            if name in res:
                continue
            jobs.wait_for_gpu()
            t0 = time.time()
            got = _score(student, probes, mode)
            res[name] = {"score": round(float(got.mean()), 4), "n": len(got), "seconds": round(time.time() - t0),
                         "right": [bool(x) for x in got]}
            out_file.write_text(json.dumps(out, indent=1), encoding="utf-8")
            print(f"[parity] {label} {name}: {res[name]['score']:.3f} of {len(got)} in {res[name]['seconds']} s",
                  flush=True)

    for label, standing in (("llama", []), ("llama+std", settings.somni.standing_paths)):
        server = JudgeServer(base, STUDIO_ROOT / "data" / "models" / "gguf", settings.somni.repo_path, standing,
                             log_path=home / "teach" / f"judge-parity-{label.replace('+', '-')}.log")
        student = hf.HFStudent(base)
        student.adapter_dir = a.experts
        try:
            run(label, LlamaJudge(student, server))
        finally:
            server.stop()
    if not a.skip_hf:
        student = hf.HFStudent(base)
        student.adapter_dir = a.experts
        run("hf", student)
        hf.clear_cache()
    summary = {k: {n: v[n]["score"] for n in v} for k, v in out.items() if isinstance(v, dict)}
    agree = {}
    if "hf" in out and "llama" in out:
        for n in sets:
            if n in out["hf"] and n in out["llama"]:
                x, y = out["hf"][n]["right"], out["llama"][n]["right"]
                agree[n] = round(sum(i == j for i, j in zip(x, y)) / max(1, len(x)), 3)
    out["summary"], out["agreement_hf_llama"] = summary, agree
    out_file.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"summary": summary, "agreement": agree}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
