"""A skills adapter from the model's own wins, with the gates: one code path for the simulated rounds
(scripts/sim_days.py --rounds) and the real nights (scripts/skills_night.py), so they cannot drift apart.

Wins only (expert iteration), settings from published LoRA recipes, not chosen here (2026-12-12, after a round of
reward-weighted training at lr 1e-4 with one try per step collapsed the 9B):
  learning rate 4e-5, 8 examples per step, ~4% warmup: the expert-iteration LoRA recipe in "Learning Composable
    Chains-of-Thought" (arXiv 2505.22635), its first round (its lower later-round rate is for continuing from the
    last round; here every round starts over, so every round uses the first round's settings);
  from the original model every time, on all its own wins so far, the same settings each time: STaR (Zelikman et
    al. 2022);
  one winning try per request, the newest: RAFT (Dong et al. 2023);
  3 epochs, linear decay: the Hugging Face Trainer / TRL SFT defaults.
Long examples train in pieces of auto_ubatch(ctx) tokens (256 at 3,072): earlier pieces are kept as fixed context
with no gradient back into them, the way Transformer-XL trains (Dai et al. 2019, stop-gradient on the cached
segment); within a piece every weight trains, K/V included (measured 2026-12-13, check_exact.py run P). One piece
per example does not fit the 9B at 3,072 on 16 GB (asked for 33 GB: the fork stores the DeltaNet backward per
token, where flash-linear-attention recomputes per chunk). Answers are weighted per token across pieces
(reward_dataset.py --piece-ub). Known gap against those recipes: LoRA rank 16 (they use 32-64; card memory).

Gates, each stops the run with a reason (SystemExit), never a silent pass:
  1. the data: no examples, or more than 5% longer than the context (they would be dropped);
  2. the did-it-break probe must have flagged a known-broken adapter before it is trusted;
  3. the new adapter must pass the probe before anything measures or uses it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable

STUDIO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDIO / "scripts" / "vulkan"))
from train_lora import auto_ubatch  # noqa: E402
WINS_RECIPE = {"lr": 4e-5, "accum": 8, "warmup": 0.04, "scheduler": "linear", "epochs": 3}
MAX_TOO_LONG = 0.05
MAX_LEFT_OUT = 0.20   # wins examples left out whole for length: more than this and the data does not fit this machine


SHIPPED_VALIDATION = STUDIO / "scripts" / "lessons" / "probe-validated.json"


def probe_validated(work: Path | None = None) -> bool:
    """The probe is trusted only once it has flagged a known-broken adapter (probe_actions.py --validate-out), for
    the rules it runs now: the validation shipped with Studio, or one made here (work/probe-validated.json)."""
    sys.path.insert(0, str(STUDIO / "scripts" / "vulkan"))
    from probe_actions import RULES_VERSION
    for f in [SHIPPED_VALIDATION, *([Path(work) / "probe-validated.json"] if work else [])]:
        try:
            if json.loads(f.read_text(encoding="utf-8")).get("rules", 1) == RULES_VERSION:
                return True
        except (OSError, ValueError):
            continue
    return False


def gated_adapter(run: Callable, py: str, work: Path, tries: list[str], base: str, model: str, ctx: int,
                  log_dir: Path, name: str, ids_from: str = "", skip_pad: bool = True, fwd_prompt: bool = True,
                  probe_root: Path | None = None) -> tuple[Path, dict]:
    """Wins data from `tries` (newest first), the gates, training from the original model, the probe.
    run(cmd, log, cwd=...) is jobs.run (pausable, gives way to games). Returns (adapter, record)."""
    work.mkdir(parents=True, exist_ok=True)
    rec: dict = {}
    data = work / "wins.jsonl"
    if not data.exists():
        run([py, "-u", "scripts/reward_dataset.py", "--tries", *tries, *(["--ids-from", ids_from] if ids_from else []),
             "--out", str(data), "--base", base, "--ctx", str(ctx), "--mode", "wins",
             "--piece-ub", str(auto_ubatch(ctx))],
            log_dir / f"{name}-data.log", cwd=STUDIO)
    rows = [json.loads(x) for x in data.read_text(encoding="utf-8").splitlines() if x.strip()] if data.exists() else []
    rec["examples"] = len(rows)
    # Gate 1: the data, before any GPU time.
    audit_file = data.with_suffix(".audit.json")
    audit = json.loads(audit_file.read_text(encoding="utf-8")) if audit_file.exists() else {}
    if not rows:
        raise SystemExit(f"[skills] {name}: GATE no training examples")
    if audit.get("inexact_segments", 0) > MAX_TOO_LONG * len(rows):
        raise SystemExit(f"[skills] {name}: GATE {audit['inexact_segments']} of {len(rows)} examples could not be "
                         f"cut exactly at piece boundaries")
    if audit.get("over_ctx", 0) > MAX_TOO_LONG * len(rows):
        raise SystemExit(f"[skills] {name}: GATE {audit['over_ctx']} of {len(rows)} examples are longer than {ctx} "
                         f"tokens and would be dropped (limit {MAX_TOO_LONG:.0%})")
    left = audit.get("dropped_too_long", 0)
    if left > MAX_LEFT_OUT * (len(rows) + left):
        raise SystemExit(f"[skills] {name}: GATE {left} of {len(rows) + left} examples are longer than {ctx} tokens "
                         f"(limit {MAX_LEFT_OUT:.0%}): the tries are too long for this machine's training context")
    rec["left_out_too_long"] = left
    # Gate 2: the probe must be known to catch a broken adapter.
    probe_root = Path(probe_root) if probe_root and str(probe_root) not in ("", ".") else work.parent
    if not probe_validated(probe_root):
        raise SystemExit(f"[skills] {name}: GATE the did-it-break probe's rules are not validated "
                         f"(probe_actions.py --validate-out {probe_root / 'probe-validated.json'})")
    adapter = work / "train" / "lora.gguf"
    recipe = ["--epochs", str(WINS_RECIPE["epochs"]), "--lr", str(WINS_RECIPE["lr"]),
              "--accum", str(WINS_RECIPE["accum"]), "--warmup-ratio", str(WINS_RECIPE["warmup"]),
              "--scheduler", WINS_RECIPE["scheduler"]]
    rec["recipe"] = recipe
    if not adapter.exists():
        run([py, "-u", "scripts/vulkan/train_lora.py", "--model", model, "--data", str(data),
             "--out", str(work / "train"), "--val-split", "0", "--ctx", str(ctx), *recipe,
             *(["--skip-pad"] if skip_pad else []), *(["--fwd-prompt"] if fwd_prompt else [])],
            log_dir / f"{name}-train.log", cwd=STUDIO)
        if not adapter.exists():
            raise SystemExit(f"[skills] {name}: the trainer made no adapter (see {work / 'train' / 'train.log'})")
    log = work / "train" / "train.log"
    rec["skipped_too_long"] = log.read_text(encoding="utf-8", errors="replace").count("too long") if log.exists() else 0
    # Gate 3: did training break the model? Minutes, before anything measures or uses it.
    verdict = work / "probe.txt"
    if not verdict.exists() or verdict.read_text(encoding="utf-8").strip() != "PASS":
        text = run([py, "-u", "scripts/vulkan/probe_actions.py", "--lora", str(adapter)],
                   log_dir / f"{name}-probe.log", cwd=STUDIO)
        ok = "\nPASS" in (text or "")
        verdict.write_text("PASS" if ok else "FAIL", encoding="utf-8")
        if not ok:
            raise SystemExit(f"[skills] {name}: GATE the adapter changed behaviour in a broken way "
                             f"(see {log_dir / f'{name}-probe.log'}); not used")
    rec["probe"] = "PASS"
    return adapter, rec


MIN_PAIRS = 4         # fewer pairs than this: stage 2 is skipped (nothing reliable to learn from), not an error


def gated_dpo(run: Callable, py: str, work: Path, tries: list[str], base: str, model: str, ctx: int, log_dir: Path,
              name: str, start: Path, ids_from: str = "", max_pairs: int = 0) -> tuple[Path, dict]:
    """Stage 2, learning from failures (scripts/dpo_train.py: ETO's DPO on failure/success pairs, from the wins
    adapter). Returns (the adapter to use, record). Every way stage 2 can fail leaves the wins adapter in use: the
    pairs are too few, it did not take, the winning answers became less likely, or the probe flags it."""
    rec: dict = {}
    pairs = work / "pairs.jsonl"
    if not pairs.exists():
        run([py, "-u", "scripts/reward_dataset.py", "--tries", *tries, *(["--ids-from", ids_from] if ids_from else []),
             "--out", str(pairs), "--base", base, "--ctx", str(ctx), "--mode", "pairs",
             *(["--max-pairs", str(max_pairs)] if max_pairs else [])],
            log_dir / f"{name}-pairs.log", cwd=STUDIO)
    rows = [x for x in pairs.read_text(encoding="utf-8").splitlines() if x.strip()] if pairs.exists() else []
    audit_file = pairs.with_suffix(".audit.json")
    audit = json.loads(audit_file.read_text(encoding="utf-8")) if audit_file.exists() else {}
    rec["pairs"] = len(rows)
    if len(rows) < MIN_PAIRS:
        rec["stage2"] = f"skipped: {len(rows)} pairs (< {MIN_PAIRS})"
        return start, rec
    if audit.get("over_ctx", 0) > MAX_TOO_LONG * audit.get("steps", len(rows)):
        rec["stage2"] = f"skipped: {audit['over_ctx']} of {audit.get('steps')} steps longer than {ctx} tokens"
        return start, rec
    out = work / "dpo"
    adapter = out / "lora.gguf"
    if not adapter.exists():
        text = run([py, "-u", "scripts/dpo_train.py", "--pairs", str(pairs), "--model", model, "--start", str(start),
                    "--out", str(out), "--base", base, "--ctx", str(ctx)], log_dir / f"{name}-dpo.log", cwd=STUDIO)
        if not adapter.exists():
            gate = [ln for ln in (text or "").splitlines() if "GATE" in ln or "failed" in ln]
            rec["stage2"] = f"not used: {gate[-1] if gate else 'no adapter'}"
            return start, rec
    record = out / "record.json"
    if record.exists():
        rec["dpo"] = json.loads(record.read_text(encoding="utf-8")).get("epochs")
    verdict = work / "probe-dpo.txt"
    if not verdict.exists():
        text = run([py, "-u", "scripts/vulkan/probe_actions.py", "--lora", str(adapter)],
                   log_dir / f"{name}-probe-dpo.log", cwd=STUDIO)
        verdict.write_text("PASS" if "\nPASS" in (text or "") else "FAIL", encoding="utf-8")
    if verdict.read_text(encoding="utf-8").strip() != "PASS":
        rec["stage2"] = "not used: the probe flagged it"
        return start, rec
    rec["stage2"] = "used"
    return adapter, rec

