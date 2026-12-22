"""Did training break the model? Minutes, before any long measurement (2026-12-12: round 1's adapter made the 9B
call memory_remember dozens of times in a row; a 25-minute measurement was what found it).

The plain model's own held-back tries give real states: the prompt before each of their first steps, rendered
exactly as training renders them (practice.lesson_steps). At each state the next action is asked greedily, the
adapter off and on (one server, the LoRA's scale switched). Printed: the action mix both ways and how often they
agree. FAIL when an action the plain model hardly takes (under 5% of states) becomes common (over 20%) with the
adapter, or when the adapter's action repeats the state's previous action far more often than the plain model's
(the looping that broke round 1).

Stage 2, its own tries (2026-12-12: stage 1 alone did NOT flag round 1's broken adapter: one step at the plain
model's states barely shows a loop that starts on the model's own path): one try per held-back request in the
practice house with the adapter (own_practice.py, as the measurement runs them), compared with the plain model's
tries on the same requests (TRIES). Rules fixed before running, from the plain model's 100 tries (loops = a
same-tool run of 6+ calls: 10% of plain tries; every tool's share of calls):
  FAIL when loops are over 25 points above plain's share; or a tool under 5% of plain's calls is over 20% of the
  adapter's; or the adapter solves over 30 points fewer tries than plain (gross breakage only; 20 tries are noisy).

    python scripts/vulkan/probe_actions.py --lora <lora.gguf> [--tries <plain held-back tries .jsonl>] [--steps 3]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from somni_studio.lab import paths as lab_paths  # noqa: E402

# This install's model and server (the Somni home's config.json), not one PC's paths (2026-12-20).
CFG = lab_paths.home_config()
SERVER = CFG.get("llamacpp_server", "")
MODEL = CFG.get("gguf_model", "")
BASE_HF = lab_paths.base()
TEST = ROOT / "scripts" / "lessons" / "focus" / "tools_first_test.json"
WORK = lab_paths.work_dir("probe")
# The plain model's held-back tries, the baseline every adapter is compared with: made once per model (plain_tries).
TRIES = WORK / f"plain-{Path(MODEL).stem or 'model'}.jsonl"
# The rules above, as validated (scripts/lessons/probe-validated.json): changing a threshold or a rule means
# running --validate-out on a known-broken adapter again and raising this.
RULES_VERSION = 1
PORT = 8098
CALL = re.compile(r'<function=([\w.-]+)>|"name"\s*:\s*"([\w.-]+)"')


def post(path: str, body) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:  # noqa: S310 - local
        return json.loads(r.read() or b"{}")


def action(text: str) -> str:
    """The first tool the reply calls, or "(answer)" when it calls none."""
    tail = text.split("</think>")[-1]
    m = CALL.search(tail)
    return (m.group(1) or m.group(2)) if m else "(answer)"


def states(tries_file: Path, steps: int) -> list[tuple[str, str, str]]:
    """(request id, previous action, prompt): the first `steps` states of one try per held-back request."""
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "framework"), str(ROOT)]
    import practice
    from somni_studio.engine import llama
    tok = llama.tokenizer(BASE_HF)          # live Somni's chat template, as training renders (reward_dataset.py)
    seen, out = set(), []
    for line in tries_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        if t["id"] in seen:
            continue
        seen.add(t["id"])
        prev = "(start)"
        for prompt, answer, _kind in practice.lesson_steps(t, tok)[:steps]:
            out.append((t["id"], prev, prompt))
            prev = action(answer)
    return out


def longest_run(calls: list) -> int:
    best = run = 0
    prev = None
    for c in calls:
        c = c.get("name", "") if isinstance(c, dict) else str(c)
        run = run + 1 if c == prev else 1
        prev = c
        best = max(best, run)
    return best


def rollout_verdict(plain: list[dict], got: list[dict]) -> tuple[bool, str]:
    """Stage 2's rules (module docstring). plain: the plain model's tries on the same requests."""
    if not got:
        return False, "no tries made"
    loops = lambda tries: sum(longest_run(t.get("calls") or []) >= 6 for t in tries) / len(tries)  # noqa: E731
    solved = lambda tries: sum(bool(t.get("passed")) for t in tries) / len(tries)  # noqa: E731
    name = lambda c: c.get("name", "") if isinstance(c, dict) else str(c)  # noqa: E731
    cp = Counter(name(c) for t in plain for c in t.get("calls") or [])
    cg = Counter(name(c) for t in got for c in t.get("calls") or [])
    npl, ng = max(1, sum(cp.values())), max(1, sum(cg.values()))
    new = [k for k in cg if cp[k] / npl < 0.05 and cg[k] / ng > 0.20]
    lp, lg, sp, sg = loops(plain), loops(got), solved(plain), solved(got)
    bad = []
    if lg > lp + 0.25:
        bad.append(f"loops {lg:.0%} vs plain {lp:.0%}")
    if new:
        bad.append("newly common: " + ", ".join(new))
    if sg < sp - 0.30:
        bad.append(f"solved {sg:.0%} vs plain {sp:.0%}")
    msg = (f"own tries: {len(got)}; loops {lg:.0%} (plain {lp:.0%}); solved {sg:.0%} (plain {sp:.0%}); "
           f"calls {cg.most_common(6)}")
    return not bad, msg + (" -> BROKEN: " + "; ".join(bad) if bad else " -> ok")


def under_lora() -> list[str]:
    """The adapter the probed one was trained on top of (SOMNI_FROZEN_LORA), if any."""
    return [x for x in [os.environ.get("SOMNI_FROZEN_LORA", "")] if x]


def own_tries(name: str, loras: list[str]) -> list[dict]:
    """One try per held-back request in the practice house (own_practice.py), with these adapters."""
    out = ROOT / "data" / "sim" / "practice" / f"own-{name}.partial.jsonl"
    log = WORK / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        subprocess.run([sys.executable, "-u", "scripts/own_practice.py", "--name", name, "--temps", "0.7",
                        "--chunk", "40", "--rounds", "8", "--minutes", "4", "--lora", *loras, "--problems", str(TEST),
                        "--all-tries"],
                       cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT)
    return [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines() if x.strip()] if out.exists() else []


def plain_tries(path: Path) -> Path:
    """The plain model's tries on the held-back requests (the baseline), made the first time a model is probed."""
    if path.exists():
        return path
    got = own_tries(f"probe-plain-{Path(MODEL).stem}", [])
    want = len(json.loads(TEST.read_text(encoding="utf-8")))
    if len(got) < want:
        raise SystemExit(f"the plain model's held-back tries: {len(got)} of {want}; run again to finish")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in got), encoding="utf-8")
    return path


def rollouts(lora: str, plain_file: Path) -> tuple[bool, str]:
    """One try per held-back request with the adapter, in the practice house (own_practice.py)."""
    import hashlib
    lp = Path(lora)
    tag = hashlib.sha1(f"{lp.resolve()}|{lp.stat().st_mtime_ns}".encode()).hexdigest()[:10]
    name = f"probe-{tag}"
    got = own_tries(name, [*under_lora(), lora])
    ids = {t["id"] for t in got}
    plain = [json.loads(x) for x in plain_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    plain = [t for t in plain if t["id"] in ids]
    return rollout_verdict(plain, got)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--lora", required=True)
    p.add_argument("--tries", default=str(TRIES))
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--scales", default="0,1")
    p.add_argument("--log", default=str(WORK / "server-probe.log"))
    p.add_argument("--validate-out", default="",
                   help="the adapter is known to be broken: exit 0 and write this marker only if the probe flags it "
                        "(sim_days trusts the probe only once the marker exists)")
    p.add_argument("--stage1-only", action="store_true", help="skip stage 2 (its own tries)")
    a = p.parse_args()
    if not SERVER or not MODEL:
        print(f"no llamacpp_server / gguf_model in {lab_paths.home() / 'config.json'}: run the setup first")
        return 1
    a.tries = str(plain_tries(Path(a.tries)))
    st = states(Path(a.tries), a.steps)
    print(f"{len(st)} states from {len({s[0] for s in st})} held-back requests", flush=True)
    Path(a.log).parent.mkdir(parents=True, exist_ok=True)
    # SOMNI_FROZEN_LORA (2026-12-16): the adapter was trained on top of that one (skills on top of facts), so both
    # sides of the comparison have it underneath, always at full strength; only the trained adapter is scaled.
    under = [x for x in [os.environ.get("SOMNI_FROZEN_LORA", "")] if x]
    lora_args = [x for u in under for x in ("--lora", u)] + ["--lora", a.lora]
    dev = lab_paths.trainer_device()
    proc = subprocess.Popen([SERVER, "-m", MODEL, *lora_args, *(["-dev", dev] if dev else []), "--port", str(PORT),
                             "-ngl", "999", "-c", "8192",
                             "--parallel", "1", "--no-webui"],
                            stdout=open(a.log, "w", encoding="utf-8"), stderr=subprocess.STDOUT)
    try:
        for _ in range(300):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:  # noqa: S310
                    if r.status == 200:
                        break
            except OSError:
                if proc.poll() is not None:
                    print("server stopped while loading")
                    return 1
            time.sleep(2)
        scales = [float(x) for x in a.scales.split(",")]
        acts: dict[float, list[str]] = {}
        for sc in scales:
            post("/lora-adapters", [{"id": i, "scale": 1.0} for i in range(len(under))]
                 + [{"id": len(under), "scale": sc}])
            acts[sc] = []
            for _rid, _prev, prompt in st:
                r = post("/completion", {"prompt": prompt, "temperature": 0, "n_predict": 700,
                                         "stop": ["</tool_call>", "<|im_end|>"], "cache_prompt": True})
                acts[sc].append(action(r.get("content", "")))
            print(f"scale {sc}: {Counter(acts[sc]).most_common()}", flush=True)
        base = acts[scales[0]]
        n = len(st)
        ok = True
        for sc in scales[1:]:
            got = acts[sc]
            agree = sum(x == y for x, y in zip(base, got))
            cb, cg = Counter(base), Counter(got)
            new = [k for k in cg if cb[k] < 0.05 * n and cg[k] > 0.20 * n]
            rep_b = sum(x == pv and x != "(answer)" for x, (_r, pv, _p) in zip(base, st))
            rep_g = sum(x == pv and x != "(answer)" for x, (_r, pv, _p) in zip(got, st))
            bad = bool(new) or rep_g > rep_b + max(3, 0.15 * n)
            ok = ok and not bad
            print(f"scale {sc}: agrees with plain on {agree}/{n}; repeats its last action {rep_g} vs plain {rep_b}; "
                  f"{'newly common: ' + ', '.join(new) if new else 'no action newly common'} -> "
                  f"{'BROKEN' if bad else 'ok'}", flush=True)
        changed = [(rid, pv, x, y) for (rid, pv, _p), x, y in zip(st, base, acts[scales[-1]]) if x != y]
        for rid, pv, x, y in changed[:25]:
            print(f"  {rid:24s} after {pv:16s} plain {x:16s} -> {y}")
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
    if a.stage1_only:
        print("own tries: skipped (--stage1-only)", flush=True)
    else:                                   # the server above is stopped: own_practice starts its own
        ok2, msg = rollouts(a.lora, Path(a.tries))
        print(msg, flush=True)
        ok = ok and ok2
    print("PASS" if ok else "FAIL")
    if a.validate_out:
        if ok:
            print("VALIDATION FAILED: the probe did not flag an adapter known to be broken")
            return 1
        Path(a.validate_out).write_text(json.dumps({"rules": RULES_VERSION, "broken_adapter": a.lora,
                                                    "states": len(st), "model": Path(MODEL).name,
                                                    "time": time.strftime("%Y-%m-%d %H:%M")}), encoding="utf-8")
        print(f"VALIDATED: the probe flags the known-broken adapter; marker {a.validate_out}")
        return 0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
