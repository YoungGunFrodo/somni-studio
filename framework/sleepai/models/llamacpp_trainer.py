"""LoRA training through llama.cpp over Vulkan (the "llamacpp" training backend, models/backends.py).

For machines where PyTorch cannot train the model safely (AMD on Windows: ROCm previews took the PC down on a model
with linear-attention layers) but Vulkan runs it. The trainer is llama.cpp's LoRA fine-tuner from Tether's QVAC
Fabric fork (github.com/tetherto/qvac-fabric-llm.cpp), built with Somni's patch (docs/llamacpp-trainer.md):
prompt/completion lines with the loss on the completion only, and a weight per example (-w log p, so the sleep's
example weights mean what they mean for the PyTorch trainers, and a negative weight pushes a completion down).

It trains on the model's own GGUF file (config.gguf_model, the file the model runs from), writes a GGUF LoRA
(<adapter folder>/lora.gguf), and goes on from the student's adapter unless the night is a rebuild. Prompts are
the one format used for training, wake and evaluation (peft_trainer.chat_prompt / fit_context).

Pausable like ExpertTrainer: when `stop_file` appears the trainer process is stopped and ResumableStop raised;
the next run of the same night (stable folder names from the sleep journal) resumes from its last checkpoint.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

VRAM_RETRIES = 8                   # about 4 hours of waiting for the card before the night gives up
VRAM_WAIT_S = 30 * 60              # longest wait for room on the card per retry


def short_of_vram(log_text: str) -> bool:
    """The trainer stopped because the card had no room (Vulkan out of device memory, a failed allocation)."""
    return "ErrorOutOfDeviceMemory" in log_text or "failed to allocate" in log_text


def no_crash_dialogs() -> None:
    """A crashing trainer must end at once, not wait on Windows error reporting (2026-12-16: an assertion in the
    trainer hung for 1 h 50 min before the sleep saw it fail). Inherited by every child process."""
    if os.name == "nt":
        try:
            import ctypes
            # SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX
            ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
        except Exception:  # noqa: BLE001
            pass


def hold(proc, done, why: str, log_file=None, sleep=time.sleep, poll_s: float = 2.0) -> None:
    """Suspend the trainer process until done() (a rest or a pause): the card idles and cools, the process keeps its
    place and its memory, and it goes on exactly where it was. Said in the sleep's output and the trainer's log."""
    import psutil
    print(why, flush=True)
    if log_file is not None:
        log_file.write(f"\n{time.strftime('%H:%M:%S')} {why}\n")
        log_file.flush()
    p = psutil.Process(proc.pid)
    p.suspend()
    try:
        while not done():
            sleep(poll_s)
    finally:
        try:
            p.resume()
        except psutil.NoSuchProcess:
            pass
    print("[gpu] training goes on", flush=True)


def wait_for_vram(log=print, stop_file=None, clock=time.monotonic, sleep=time.sleep,
                  used=None) -> None:
    """Wait until other programs hold less of the card than when the trainer ran short: at least 1 GB freed, or the
    use stops falling for 5 minutes after something was freed, or VRAM_WAIT_S. Windows counters; elsewhere a
    fixed wait."""
    from ..resources import windows_gpu_used_bytes
    used = used or windows_gpu_used_bytes
    start = used()
    log(f"the card is short of memory for training ({start / 2**30:.1f} GB in use by other programs)" if start
        else "the card is short of memory for training")
    t0 = clock()
    while clock() - t0 < VRAM_WAIT_S:
        if stop_file is not None and Path(stop_file).exists():
            return
        sleep(30)
        now = used()
        if start and now is not None and start - now >= 2**30:
            log(f"room on the card again ({now / 2**30:.1f} GB in use): training goes on")
            return
    log("waited long enough: trying again")

LOSS = re.compile(r"train: .*?data=(\d+)/(\d+) loss=([-0-9.]+)")


def prune_checkpoints(ckpt: Path, keep: int = 2) -> None:
    """Keep only the newest `keep` whole checkpoints: the fork keeps every one (334 MB each for the 9B, one per 10
    steps), which filled a 931 GB disk on 2026-12-13. Resuming needs only the newest."""
    import shutil
    if not ckpt.exists():
        return
    whole = sorted(d for d in ckpt.glob("checkpoint_step_*")
                   if all((d / f).exists() for f in ("model.gguf", "optimizer.gguf", "metadata.txt")))
    for d in whole[:-keep] if keep else whole:
        shutil.rmtree(d, ignore_errors=True)



def shuffled_passes(lines: list, epochs: int, seed: str) -> list:
    """The training file for `epochs` passes, each pass in its own random order, to be trained as ONE pass.

    The llama.cpp trainer reads its file in order, the same order every pass, and the sleep writes examples grouped
    (all of one memory's questions together, then the "i'm not sure" examples, then replay). Every standard trainer
    shuffles each pass (PyTorch DataLoader(shuffle=True), the Hugging Face Trainer's RandomSampler, and Somni's own
    PyTorch trainers here, experts.py and peft_trainer.py); without it each run of similar examples pulls the model
    one way, which is how sleep 14 (2026-12-20) climbed from loss 0.59 to 1.3 in its second and third passes.
    The seed comes from the data, so a resumed run reads the same file and its checkpoint still lines up."""
    import hashlib
    import random
    rng = random.Random(hashlib.sha256((seed + "".join(lines)).encode("utf-8")).hexdigest())
    out = []
    for _ in range(max(1, epochs)):
        order = list(lines)
        rng.shuffle(order)
        out.extend(order)
    return out

class LlamaCppTrainer:
    # Piece x context measured to fit the 9B on a 16 GB card. 2026-12-17: pieces of 512 at context 1536 (inside the
    # old 512 x 2048 budget) filled the card, 15.9 GB of 16, and the first sleep ran like that for 10 h at about 28 s
    # an example until the card dropped out; pieces of 256 at 1536 peaked at 13.7 GB and took about 10 s an example
    # (same loss: the padding skip works, the time was the full card). 256 x 3072 is the skills runs' setting (13.6 GB).
    PIECE_BUDGET = 256 * 3072
    MAX_PIECE = 256             # never larger, whatever is asked: 512 filled the card at context 1536 (above)

    def piece(self, ctx: int) -> int:
        """Piece size: training memory grows with piece x context, so longer contexts train in smaller pieces.

        Known limit (2026-12-12): when an example spans more than one piece the fork passes no gradient through
        attention's K/V or back across pieces (its warning: "the K and V projections will not receive gradients").
        Memory examples are mostly short, so one piece. scripts/vulkan/check_exact.py tests one piece per example
        (flash attention + SOMNI_OUT_ROWS); once it passes on the card, this trainer moves to it too."""
        ub = min(self.ubatch, self.MAX_PIECE)
        while ub > 128 and ub * ctx > self.PIECE_BUDGET:
            ub //= 2
        return min(ub, ctx)

    # Facts recipe (2026-12-19): this adapter is ALWAYS ON (no question router, the user's call), so it must leave
    # general answers alone. lr 2e-4 constant in single-example steps (the November recipe, safe there only because
    # its gate kept general questions away from the adapter) broke reasoning 0.85->0.15 and coding 1.0->0.0 here;
    # 4-example steps at the same lr still broke it (0.85->0.2, coding 0.0). lr 1e-4, linear decay, 5% warmup,
    # 4-example steps (the standard PEFT/TRL LoRA schedule, and what the skills trainer already runs safely on
    # this model) kept general 0.925, reasoning 0.85, reading 1.0 and drift 0.925 unchanged, and learned the new
    # memories (outside phrasings 1.0). Same data, same sleep checks: <train-work>/factfix/{k4,lr1e4}/gates.json.
    ACCUM = 4
    SCHEDULE = ("linear", 0.05)

    def __init__(self, config, rank: int = 16, lr: float = 1e-4, max_ctx: int = 3072, ubatch: int = 256):
        self.config = config
        self.base_model = config.base_model            # the Hugging Face copy: tokenizer and chat template
        self.gguf = str(config.gguf_model)
        self.exe = str(config.llamacpp_trainer)
        self.device = getattr(config, "llamacpp_device", "") or ""
        self.out_root = Path(config.home_path) / "adapters"
        self.rank, self.lr, self.max_ctx, self.ubatch = rank, lr, max_ctx, ubatch
        self.runs = 0
        self.name_prefix: str | None = None           # set by the sleep journal: stable folders, resumable
        self.stop_file: Path | None = None
        # Rests and pauses (2026-12-17: the card dropped out after 10 h of nonstop training, and this trainer had
        # neither; the PyTorch trainer has rested since 12-09). The trainer process is suspended, not stopped: the GPU
        # finishes its queued work and idles, nothing is lost, and it goes on where it was. Set by Studio
        # (somni_studio/somni/resumable.py make_resumable: rest_every_s/rest_s; sleep_entry: pause_file).
        self.rest_every_s, self.rest_s = 0.0, 0.0
        self.pause_file: Path | None = None           # while it exists the trainer waits (the watchdog: card too hot)
        self._tok = None

    def tokenizer(self):
        if self._tok is None:
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.base_model)
        return self._tok

    def rows(self, examples) -> tuple[list[dict], int]:
        """The trainer's input lines and the longest example in tokens."""
        from .peft_trainer import fit_context
        tok = self.tokenizer()
        rows, longest = [], 0
        for ex in examples:
            prompt = fit_context(tok, ex, self.max_ctx)
            completion = ex.answer + tok.eos_token
            n = len(tok(prompt + completion, add_special_tokens=False).input_ids)
            if n > self.max_ctx:
                continue                              # the trainer would skip it too; counted in the result
            longest = max(longest, n)
            rows.append({"prompt": prompt, "completion": completion, "weight": float(getattr(ex, "weight", 1.0))})
        return rows, longest

    def _run_trainer(self, cmd: list[str], env: dict, log: Path, out: Path) -> int:
        """One run of the trainer; its exit code. The stop file ends it as a resumable stop."""
        from ..resources import ResumableStop
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')}: {' '.join(cmd)}\n")
            f.flush()
            proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
            worked = 0.0                                  # seconds trained since the last rest
            while proc.poll() is None:
                if self.pause_file is not None and Path(self.pause_file).exists():
                    hold(proc, lambda: not Path(self.pause_file).exists() or proc.poll() is not None,
                         f"[gpu] paused ({self.pause_file} exists): the trainer waits, nothing is lost", f)
                    worked = 0.0
                if self.rest_every_s > 0 and self.rest_s > 0 and worked >= self.rest_every_s:
                    until = time.monotonic() + self.rest_s
                    hold(proc, lambda: time.monotonic() >= until or proc.poll() is not None,
                         f"[gpu] resting {self.rest_s:.0f} s after {worked / 60:.0f} min of training", f)
                    worked = 0.0
                if self.stop_file is not None and Path(self.stop_file).exists():
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True) \
                        if os.name == "nt" else proc.kill()
                    proc.wait()
                    raise ResumableStop(f"stopped ({self.stop_file}); the next run resumes from the last checkpoint")
                time.sleep(2)
                worked += 2
                if int(time.time()) % 60 < 2:
                    prune_checkpoints(out / "checkpoints")
        return proc.returncode

    def train(self, student, examples, epochs: int = 2, from_base: bool = False,
              resume_adapter: str | None = None, out_name: str | None = None) -> dict:
        return self._train(student, examples, epochs, from_base, resume_adapter, out_name)

    REUSE_FILE = "reuse_adapter.txt"

    def _reuse_once(self, adapter: Path, student) -> dict | None:
        """A one-time override, by hand: <home>/reuse_adapter.txt names a finished adapter folder, and the next run
        uses that adapter instead of training, then the file is removed. For a sleep whose finished training cannot
        be resumed by the journal (2026-12-17: its checkpoints were already pruned, and two split details had
        joined the memory pool); everything after training, the checks included, runs as usual."""
        note = self.out_root.parent / self.REUSE_FILE
        if not note.exists():
            return None
        src = Path(note.read_text(encoding="utf-8").strip()) / "lora.gguf"
        note.unlink()
        if not src.exists():
            print(f"[sleep] {self.REUSE_FILE}: no adapter at {src}; training as usual", flush=True)
            return None
        shutil.copyfile(src, adapter / "lora.gguf")
        self.runs += 1
        student.adapter_dir = str(adapter)
        print(f"[sleep] reusing the finished adapter {src} (one-time override): no training", flush=True)
        return {"loss": None, "examples": 0, "skipped_too_long": 0, "adapter": str(adapter), "from_base": True,
                "device": "reused", "seconds": 0.0, "backend": "llamacpp", "reused": str(src)}

    def _train(self, student, examples, epochs, from_base, resume_adapter, out_name) -> dict:
        from .. import gpu
        from ..resources import ResumableStop
        gpu.acquire("student")                        # every model server leaves the GPU
        no_crash_dialogs()
        t0 = time.time()
        rows, longest = self.rows(examples)
        if not rows:
            raise ValueError("nothing to train: every example is longer than the trainer's context")
        name = out_name or (f"{self.name_prefix}-{self.runs}" if self.name_prefix else f"llamacpp-{int(t0)}-{self.runs}")
        out = self.out_root / name
        adapter = out / "adapter"
        adapter.mkdir(parents=True, exist_ok=True)
        data = out / "train.jsonl"
        lines = [json.dumps(r, ensure_ascii=False) + "\n" for r in rows]
        # A run that stopped part way resumes from its checkpoint, which only means something on the file it was
        # training: keep that file (sleep 14 rebuilt its examples on resume, 482 became 481, and went on from a
        # checkpoint made on the old order). Standard trainers restore the data order with the checkpoint too.
        if not (data.exists() and any((out / "checkpoints").glob("checkpoint_step_*"))):
            data.write_text("".join(shuffled_passes(lines, epochs, name)), encoding="utf-8")
        reused = self._reuse_once(adapter, student)
        if reused:
            return reused
        ctx = min(self.max_ctx, max(self.ubatch, -(-longest // self.ubatch) * self.ubatch))
        prev = resume_adapter or getattr(student, "adapter_dir", None)
        prev_file = Path(prev) / "lora.gguf" if prev else None
        cmd = [self.exe, "-m", self.gguf, "-f", str(data), "--no-escape", "--assistant-loss-only",
               *(["-dev", self.device] if self.device else []), "-ngl", "999", "-fa", "off",
               "-c", str(ctx), "-b", str(ctx), "-ub", str(self.piece(ctx)),
               "--lora-rank", str(self.rank), "--lora-alpha", str(2 * self.rank),
               "--lora-modules", "attn_q,attn_k,attn_v,attn_o,ffn_gate,ffn_up,ffn_down",
               "--learning-rate", str(self.lr), "--weight-decay", "0", "--num-epochs", "1",   # passes are in the file
               "--lr-scheduler", self.SCHEDULE[0], "--warmup-ratio", str(self.SCHEDULE[1]),
               "--lora-seed", str(11 + self.runs), "--checkpoint-save-steps", "10",
               "--checkpoint-save-dir", str(out / "checkpoints"), "--auto-resume",
               "--output-adapter", str(adapter / "lora.gguf"),
               *(["--lora", str(prev_file)] if prev_file and prev_file.exists() and not from_base else [])]
        log = out / "train.log"
        # Both speed-ups give the same adapter as the plain trainer, bit for bit (scripts/vulkan/check_speed.py,
        # 2026-12-12: difference 0 on 6 real examples, against 1.25-1.78 for genuinely different adapters), about
        # 7x faster together: SKIP_PAD steps at the last trained piece instead of running the padding after it;
        # FWD_PROMPT runs prompt-only pieces forward only (they carry no gradient).
        env = {**os.environ, "SOMNI_VAL_SPLIT": "0", "SOMNI_SKIP_PAD": "1", "SOMNI_FWD_PROMPT": "1",
               "SOMNI_ACCUM": str(self.ACCUM)}            # one optimizer step per ACCUM examples (recipe above)
        tries = 0
        while True:
            code = self._run_trainer(cmd, env, log, out)
            text = log.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
            last = text[text.rfind("\n=== "):]
            if code == 0 or not short_of_vram(last) or tries >= VRAM_RETRIES:
                break
            # Out of graphics memory at the start: another program holds part of the card (a game, Studio's chat
            # model, 2026-12-16). Not a failed night: wait for the card to have room, then go on from the last
            # checkpoint (--auto-resume), as the GPU guard's pause for a game does.
            tries += 1
            wait_for_vram(log=lambda m: print(f"[gpu] {m}", flush=True), stop_file=self.stop_file)
        text = log.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
        if code != 0 or not (adapter / "lora.gguf").exists():
            raise RuntimeError(f"llama.cpp trainer failed ({code}); see {log}")
        prune_checkpoints(out / "checkpoints", keep=0)    # the adapter is saved: nothing left to resume
        losses = [float(m.group(3)) for m in LOSS.finditer(text)]
        self.runs += 1
        student.adapter_dir = str(adapter)
        secs = time.time() - t0
        return {"loss": round(losses[-1], 4) if losses else None, "examples": len(rows),
                "skipped_too_long": len(examples) - len(rows), "adapter": str(adapter), "from_base": from_base,
                "device": f"llama.cpp {self.device or 'Vulkan'}", "seconds": round(secs, 1), "backend": "llamacpp"}
