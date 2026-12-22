"""Learning from failures: DPO on failure/success pairs, after training on wins (stage 2 of each skills round).

The established route (docs/review-2026-12-12.md):
  ETO (Song et al., ACL 2024, "Trial and Error"): first train on successes, then DPO on pairs of a failed and a
    successful try of the same task; beat both success-only training and PPO on agent tasks.
  Whole tries, as ETO: log p(try) = the sum over its steps, each step scored under the prompt it saw
    (scripts/reward_dataset.py --mode pairs). Steps both tries share push both ways and cancel.
  Iterative RPO (Pang et al. 2024): DPO plus the chosen answer's NLL (alpha 1, length-normalised); without it DPO
    can lower the chosen answer too ("likelihood displacement") - the failure mode that broke the 9B on 12-12.
  Settings: beta 0.1 (DPO paper, ETO), learning rate 5e-6 with LoRA (Hugging Face alignment-handbook, Zephyr
    QLoRA DPO), the reference = the model it starts from (the wins adapter).

How it runs on this trainer (Tether's fork has a weighted token loss, not a pairwise one): the DPO gradient of one
pair is  beta * s * (grad log p(win) - grad log p(failure)),  s = sigmoid(-margin),
margin = beta * ((log p_c - ref_c) - (log p_r - ref_r)). That is exactly the gradient of a weighted NLL with weight
+beta*s on every token of the win's steps and -beta*s on the failure's (sums over tokens; the trainer averages per
step, so each step's weight is multiplied by its length). s is computed with llama-somni-logprob (the fork,
examples/training/somni-logprob.cpp) before each epoch, from the adapter as it is then.
Deviations from the published method, said plainly: s is refreshed once per epoch, not every step (each epoch is a
few optimizer steps); each epoch is its own trainer run, so AdamW's moments restart each epoch and the learning
rate is constant (the handbook uses cosine with 10% warmup); the wins are the model's own, not expert trajectories
(ETO's); the trainer's 2% floor stops pushing a rejected token down once it is under 2%.

Checks before the adapter is used (stops with a reason):
  did it take: the mean margin on the pairs rose;
  displacement: the chosen answers' mean log-probability did not fall by more than DISPLACEMENT_MAX nats;
  then the did-it-break probe, as for every adapter (scripts/skills_train.py).

    python scripts/dpo_train.py --pairs pairs.jsonl --model 9B.gguf --start wins/lora.gguf --out DIR
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
def _device() -> str:
    from somni_studio.lab import paths as lab_paths
    return lab_paths.trainer_device()


def logprob_exe() -> Path:
    """llama-somni-logprob, built with this install's trainer (somni_studio.lab.paths)."""
    from somni_studio.lab import paths as lab_paths
    return lab_paths.trainer_tool("llama-somni-logprob")
# beta 0.1 and 3 epochs: ETO's setting for WebShop and ScienceWorld (Song et al. 2024, implementation details);
# lr 5e-6: alignment-handbook zephyr-7b-dpo-qlora (LoRA DPO; its card: 5e-6); alpha 1: iterative RPO's NLL weight.
DPO_RECIPE = {"beta": 0.1, "alpha": 1.0, "lr": 5e-6, "epochs": 3, "accum": 8}
DISPLACEMENT_MAX = 1.0       # mean drop allowed in the chosen answers' log-probability (nats per answer)


def logprobs(model: str, adapter: str, rows: list[dict], ctx: int, work: Path, tag: str) -> list[float | None]:
    """Sum log p(completion | prompt) for each row, under model + adapter ("" = the plain model)."""
    f = work / f"lp-{tag}.jsonl"
    f.write_text("".join(json.dumps({"prompt": r["prompt"], "completion": r["completion"]}, ensure_ascii=False)
                         + "\n" for r in rows), encoding="utf-8")
    out = work / f"lp-{tag}.out"
    if not out.exists() or len(out.read_text(encoding="utf-8").splitlines()) != len(rows):
        cmd = [str(logprob_exe()), "-m", model, "-f", str(f), "-c", str(ctx), "-b", str(ctx), "-ub", "512",
               "-ngl", "999", "-fa", "off", *(["-dev", dev] if (dev := _device()) else []),
               # the adapter underneath (SOMNI_FROZEN_LORA: skills trained on top of facts) is always in the model
               *[x for u in [os.environ.get("SOMNI_FROZEN_LORA", "")] if u for x in ("--lora", u)],
               *(["--lora", adapter] if adapter else [])]
        with open(work / f"lp-{tag}.log", "w", encoding="utf-8") as err:
            done = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=err, text=True, encoding="utf-8")
        if done.returncode != 0:
            raise SystemExit(f"[dpo] log-probabilities ({tag}) failed: see {work / f'lp-{tag}.log'}")
        out.write_text(done.stdout, encoding="utf-8")
    vals = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [v["logp"] for v in sorted(vals, key=lambda v: v["i"])]


def flat(pairs: list[dict]) -> tuple[list[dict], list[tuple[int, int]]]:
    """Every step of every pair as a row, and (pair, side) for each row: side +1 the win, -1 the failure."""
    rows, owner = [], []
    for i, p in enumerate(pairs):
        for side, key in ((1, "chosen"), (-1, "rejected")):
            for q, c in p[key]:
                rows.append({"prompt": q, "completion": c})
                owner.append((i, side))
    return rows, owner


def sums(vals: list, owner: list, n: int) -> list[list[float | None]]:
    """Per pair: [log p(win), log p(failure)], each the sum over its steps (None if any step could not be scored)."""
    out = [[0.0, 0.0] for _ in range(n)]
    for v, (i, side) in zip(vals, owner):
        k = 0 if side > 0 else 1
        out[i][k] = None if (v is None or out[i][k] is None) else out[i][k] + v
    return out


def margins(pol: list, ref: list, beta: float) -> list[float | None]:
    """beta * ((log p_w - ref_w) - (log p_l - ref_l)) per pair, from sums()."""
    out = []
    for (pw, pl), (rw, rl) in zip(pol, ref):
        out.append(None if None in (pw, pl, rw, rl) else beta * ((pw - rw) - (pl - rl)))
    return out


def piece_segments(tok, prompt: str, completion: str, coef: float, ub: int) -> tuple[list[dict], bool]:
    """The row as segments whose weights give every completion token exactly `coef` in the gradient.
    The trainer's loss is -w log p / n, n = the trained tokens in the same piece of `ub` tokens
    (cross_entropy_loss_masked.comp), so a token's effective weight is w / n of its piece: each piece's part of the
    completion gets w = coef * n. Pieces start at position 0 of the example (b = ctx). Returns (segments, exact):
    exact is False if re-tokenizing the cut text does not give the same boundaries (then one weight for the row)."""
    full = tok(prompt + completion, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = full.input_ids, full.offset_mapping
    n_prompt = len(tok(prompt, add_special_tokens=False).input_ids)
    n = len(ids)
    # the trainer predicts token j at position j-1 (common/finetune.cpp: masks_row[t] = conv_mask[t + 1]), so
    # token j is in piece (j-1) // ub: the pieces' boundaries are at m*ub + 1
    cuts = [k + 1 for k in range(ub, n, ub) if n_prompt < k + 1 < n]
    bounds = [n_prompt] + cuts + [n]
    segs = [{"text": prompt, "weight": 0.0}]
    pos = len(prompt)
    for lo, hi in zip(bounds, bounds[1:]):
        end = offs[hi][0] if hi < n else len(prompt + completion)
        segs.append({"text": (prompt + completion)[pos:end], "weight": round(coef * (hi - lo), 4)})
        pos = end
    text = ""
    for sg, hi in zip(segs, [n_prompt] + bounds[1:]):
        text += sg["text"]
        if len(tok(text, add_special_tokens=False).input_ids) != hi:
            return [{"text": prompt, "weight": 0.0},
                    {"text": completion, "weight": round(coef * (n - n_prompt), 4)}], False
    return segs, True


def weighted(rows: list[dict], owner: list, m: list, lens: list[int], beta: float, alpha: float,
             tok=None, ub: int = 0) -> list[dict]:
    """The trainer's rows. Per token: a win's +beta*s + alpha/len (the NLL term length-normalised, IRPO), a
    failure's -beta*s, s = sigmoid(-margin) (see the module doc). With a tokenizer the weights are set per piece
    (piece_segments: exact); without one, one weight per row assuming the whole answer is one piece."""
    out = []
    for r, (i, side), n in zip(rows, owner, lens):
        if m[i] is None:
            continue
        s = 1.0 / (1.0 + math.exp(m[i]))                    # sigmoid(-margin)
        coef = beta * s + alpha / n if side > 0 else -beta * s
        if tok is not None and ub:
            segs, exact = piece_segments(tok, r["prompt"], r["completion"], coef, ub)
            out.append({"segments": segs, "exact": exact})
        else:
            out.append({"prompt": r["prompt"], "completion": r["completion"], "weight": round(coef * n, 4)})
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--start", default="", help="the wins adapter: where DPO starts and its reference "
                                                "(empty: the plain model, a check)")
    p.add_argument("--out", required=True)
    p.add_argument("--base", default="", help="tokenizer (Hugging Face folder); default: the home's base model")
    p.add_argument("--ctx", type=int, default=3072)
    a = p.parse_args(argv)
    r = DPO_RECIPE
    work = Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    pairs = [json.loads(x) for x in Path(a.pairs).read_text(encoding="utf-8").splitlines() if x.strip()]
    if not pairs:
        raise SystemExit("[dpo] GATE no pairs (no request had both a win and a failure)")
    sys.path[:0] = [str(STUDIO), str(STUDIO / "framework")]
    from somni_studio.engine import llama
    from somni_studio.somni.home import HomePaths, base_model
    tok = llama.tokenizer(a.base or base_model(HomePaths(STUDIO / "data" / "home")))
    sys.path.insert(0, str(STUDIO / "scripts" / "vulkan"))
    from train_lora import auto_ubatch
    ub = auto_ubatch(a.ctx)          # the trainer's pieces (Transformer-XL-style; skills_train.py's docstring)
    rows, owner = flat(pairs)
    ref_vals = logprobs(a.model, a.start, rows, a.ctx, work, "ref")
    # each step's answer length as the trainer counts it (llama.cpp's tokenizer, from llama-somni-logprob)
    counted = [json.loads(x)["n"] for x in (work / "lp-ref.out").read_text(encoding="utf-8").splitlines() if x.strip()]
    lens = [max(1, c) for c in counted]
    hf = [len(tok(r["prompt"] + r["completion"], add_special_tokens=False).input_ids) -
          len(tok(r["prompt"], add_special_tokens=False).input_ids) for r in rows]
    differ = sum(1 for c, h in zip(counted, hf) if c and c != h)
    print(f"[dpo] {len(rows)} steps; answer lengths, llama.cpp vs Hugging Face tokenizer: {differ} differ", flush=True)
    if differ > 0.05 * len(rows):
        # the piece weights are cut with the Hugging Face tokenizer; the trainer counts with llama.cpp's
        raise SystemExit(f"[dpo] GATE the two tokenizers disagree on {differ} of {len(rows)} steps: the per-piece "
                         f"weights would be wrong")
    ref = sums(ref_vals, owner, len(pairs))
    current = a.start
    m = margins(ref, ref, r["beta"])
    record = {"pairs": len(pairs), "steps": len(rows), "recipe": r, "tokenizer_mismatch": differ, "epochs": []}
    for e in range(r["epochs"]):
        final = work / f"epoch{e + 1}" / "lora.gguf"
        if not final.exists():
            data = work / f"epoch{e + 1}.jsonl"
            data.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in weighted(rows, owner, m, lens,
                                    r["beta"], r["alpha"], tok, ub)), encoding="utf-8")
            done = subprocess.run([sys.executable, "-u", str(STUDIO / "scripts" / "vulkan" / "train_lora.py"),
                                   "--model", a.model, "--data", str(data), "--out", str(work / f"epoch{e + 1}"),
                                   "--val-split", "0", "--ctx", str(a.ctx), "--epochs", "1", "--lr", str(r["lr"]),
                                   "--accum", str(r["accum"]), "--scheduler", "constant",
                                   *(["--from-adapter", current] if current else []),
                                   "--skip-pad", "--fwd-prompt"], cwd=str(STUDIO))
            if done.returncode != 0 or not final.exists():
                raise SystemExit(f"[dpo] epoch {e + 1}: the trainer made no adapter")
        current = str(final)
        pol = sums(logprobs(a.model, current, rows, a.ctx, work, f"e{e + 1}"), owner, len(pairs))
        m = margins(pol, ref, r["beta"])
        ok = [x for x in m if x is not None]
        chosen_drop = [rw[0] - pw[0] for pw, rw in zip(pol, ref) if None not in (pw[0], rw[0])]
        ep = {"epoch": e + 1, "mean_margin": sum(ok) / max(1, len(ok)),
              "pairs_ordered": sum(x > 0 for x in ok), "chosen_drop": sum(chosen_drop) / max(1, len(chosen_drop))}
        record["epochs"].append(ep)
        print(f"[dpo] epoch {e + 1}: mean margin {ep['mean_margin']:+.3f}, {ep['pairs_ordered']}/{len(ok)} pairs "
              f"prefer the win, winning tries' log-prob change {-ep['chosen_drop']:+.2f}", flush=True)
    last = record["epochs"][-1]
    (work / "record.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    if last["mean_margin"] <= 0:
        raise SystemExit("[dpo] GATE did not take: the pairs' mean margin did not rise")
    if last["chosen_drop"] > DISPLACEMENT_MAX:
        raise SystemExit(f"[dpo] GATE the winning answers became less likely ({last['chosen_drop']:.2f} nats): "
                         f"likelihood displacement; not used")
    shutil.copyfile(current, work / "lora.gguf")
    print(f"[dpo] done: {work / 'lora.gguf'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
