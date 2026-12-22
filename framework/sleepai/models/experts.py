"""Gated experts: each sleep adds a NEW module and freezes every older one (and the base).

Why: a plain LoRA adds its change to EVERY prompt, so weights trained on short fact answers also
shift coding and general answers (real finding: coding 95% -> 10% after one night). Here every
target linear layer computes

    y = base(x) + sum_k  g_k(x) * B_k A_k x * scale        g_k(x) = sigmoid(w_k . rmsnorm(x) + b_k)

per token. The gate g_k decides how much expert k joins in. Training teaches it when:
  - recall examples (new memories): the expert must produce the fact -> gate opens
  - stay-out examples (rehearsal: the base model's own general/coding answers): the expert must
    leave the answer unchanged AND its gate is pushed to 0 (gate penalty)
  - combine examples (new fact used inside a coding task): the expert has to work WITH the old
    skills instead of replacing them
Old experts are frozen, so a new night cannot overwrite what an earlier night stored; the new
gate learns to stay closed where nothing new applies.

Saved as a folder with experts.json (config) and experts.pt (all experts' weights, oldest first).
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path

from . import prompt_frozen

SHORT_EXAMPLE = 128          # tokens: not fitting even this means the GPU is busy, not the example
VOCAB_ROWS = 128             # vocabulary scores made this many answer tokens at a time (see vocab_loss)


def answer_windows(c, size: int) -> list:
    """An example (ids, labels, weight, stay) whose trained part is too long to train at once, as windows of at
    most `size` label positions, each window ending its ids there: what came before it (prompt and earlier answer)
    is read as a frozen prompt, without gradients, so every answer token trains (2026-12-04: 136 uses of long
    multi-step answers were skipped at 128 tokens). Each window's weight is its share of the trained tokens, so
    the whole example weighs the same."""
    a, b, w, s = c
    pos = (b != -100).nonzero()[:, 0]
    total, out = len(pos), []
    if not total:
        return [c]
    lo = int(pos[0])
    while True:
        hi = min(len(b), lo + size)
        part = b[:hi].clone()
        part[:lo] = -100
        n = int((part != -100).sum())
        if n:
            out.append((a[:hi], part, w * n / total, s))
        later = pos[pos >= hi]
        if not len(later):
            return out
        lo = int(later[0])


def chunked_vocab_loss(lm_head, h, t, rows: int = VOCAB_ROWS):
    """Per-token cross-entropy, the vocabulary scores made `rows` tokens at a time and made again in backward
    (Qwen3.5's 248k-word vocabulary: ~1.5 MB a token as float scores plus their gradient, most of the 4.3 MB a
    token measured 2026-12-04). Same values and gradients as all at once."""
    import torch
    if len(t) <= rows or not torch.is_grad_enabled():
        return torch.nn.functional.cross_entropy(lm_head(h).float(), t, ignore_index=-100, reduction="none")
    from torch.utils.checkpoint import checkpoint

    def part(hh, tt):
        return torch.nn.functional.cross_entropy(lm_head(hh).float(), tt, ignore_index=-100, reduction="none")
    return torch.cat([checkpoint(part, h[i:i + rows], t[i:i + rows], use_reentrant=False)
                      for i in range(0, len(t), rows)])


def chunked_kl(lm_head, h, h_ref, rows: int = VOCAB_ROWS):
    """Per-token KL(reference || model) over the whole vocabulary: how far the model's next-word distribution moved
    from the reference's (the model before tonight's expert). `rows` tokens at a time, made again in backward, as
    chunked_vocab_loss. h_ref carries no gradient."""
    import torch
    from torch.utils.checkpoint import checkpoint

    def part(hh, rr):
        logp = torch.log_softmax(lm_head(hh).float(), -1)
        with torch.no_grad():
            logq = torch.log_softmax(lm_head(rr).float(), -1)
        return (logq.exp() * (logq - logp)).sum(-1)
    if len(h) <= rows or not torch.is_grad_enabled():
        return part(h, h_ref)
    return torch.cat([checkpoint(part, h[i:i + rows], h_ref[i:i + rows], use_reentrant=False)
                      for i in range(0, len(h), rows)])


DEFAULT_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def is_expert_dir(path) -> bool:
    return bool(path) and (Path(path) / "experts.json").exists()


def _module_class():
    import torch
    from torch import nn

    class _Inject(torch.autograd.Function):
        """Identity on y; in backward, also starts the gradient of `local` (a scalar computed in this
        layer). So a per-layer loss term gets its gradient when the main backward reaches this layer,
        not all at once: with gradient checkpointing, a loss term reaching every layer at once made
        every layer recompute together and held them all (4B, 512 tokens: +4.7 GB instead of +0.5)."""

        @staticmethod
        def forward(fctx, y, local):
            fctx.local_dtype = local.dtype
            return y.view_as(y)

        @staticmethod
        def backward(fctx, grad_y):
            return grad_y, torch.ones((), device=grad_y.device, dtype=fctx.local_dtype)

    class GatedExpertLinear(nn.Module):
        def __init__(self, base: nn.Linear, ctx: dict):
            super().__init__()
            self.base, self.ctx = base, ctx
            self.A, self.B, self.w, self.b = nn.ParameterList(), nn.ParameterList(), nn.ParameterList(), nn.ParameterList()
            self.scales: list[float] = []

        def add_expert(self, rank: int, alpha: float, gate_bias: float):
            dev = self.base.weight.device
            A = torch.empty(rank, self.base.in_features, device=dev)
            nn.init.kaiming_uniform_(A, a=5 ** 0.5)
            self.A.append(nn.Parameter(A))
            self.B.append(nn.Parameter(torch.zeros(self.base.out_features, rank, device=dev)))
            self.w.append(nn.Parameter(torch.zeros(self.base.in_features, device=dev)))
            self.b.append(nn.Parameter(torch.full((), float(gate_bias), device=dev)))
            self.scales.append(alpha / rank)

        def forward(self, x):
            y = self.base(x)
            if not len(self.A) or self.ctx.get("off"):    # off: the base model alone (reads memory)
                return y
            n_experts = len(self.A) - 1 if self.ctx.get("skip_new") else len(self.A)   # skip_new: as before tonight
            # Compute in the model's dtype (bf16 on the GPU): an fp32 copy of every layer input
            # used several GB of extra VRAM. Only the small gate dot product runs in fp32.
            # Memory: nothing layer-sized is stored for backward beyond x itself (which the base
            # layer keeps anyway). The RMS scale is a constant (no grad), the gate is one number
            # per token, and it multiplies the rank-sized middle, not the full output.
            dt = x.dtype
            with torch.no_grad():
                inv_rms = torch.rsqrt(x.float().pow(2).mean(-1) + 1e-6)          # (batch, tokens)
            scores, route = self.ctx.get("scores"), self.ctx.get("route")
            inject, local = self.ctx.get("inject"), None    # see _Inject: gradients given per layer
            for k in range(n_experts):
                g = torch.sigmoid((x @ self.w[k].to(dt)).float() * inv_rms + self.b[k])
                if self.ctx.get("record") and self.A[k].requires_grad:
                    gm = g.mean(-1) if g.dim() > 1 else g                          # per example
                    if inject is None:
                        self.ctx["gates"].append(gm)
                    else:
                        self.ctx["gates"].append(gm.detach())
                        if inject.get("gate") is not None:
                            term = (inject["gate"] * gm).sum()
                            local = term if local is None else local + term
                xa = x @ self.A[k].to(dt).t()
                if scores is not None:
                    # Routing score (WISE-style): how strongly this expert responds to the prompt,
                    # mean over prompt tokens of |A x|^2 on the RMS-normalised input, per rank
                    # (about 1/3 at initialisation in every layer). Rank-sized, so cheap.
                    s = xa.float().pow(2).sum(-1) * inv_rms.pow(2) / xa.size(-1)
                    m = self.ctx["pmask"]
                    val = (s * m).sum(-1) / m.sum(-1).clamp(min=1)
                    if inject is None:
                        scores.setdefault(k, []).append(val)
                    else:
                        scores.setdefault(k, []).append(val.detach())
                        if inject.get("route") is not None and k == len(self.A) - 1:
                            term = (inject["route"] * val).sum()
                            local = term if local is None else local + term
                mid = xa * (g * self.scales[k]).to(dt).unsqueeze(-1)
                if route is not None:                 # hard per-question on/off (inference)
                    mid = mid * route[:, k].to(dt).view(-1, *([1] * (mid.dim() - 1)))
                y = y + mid @ self.B[k].to(dt).t()
            if local is not None:
                y = _Inject.apply(y, local)
            return y

    return GatedExpertLinear


LINEAR_LAYERS = {"Linear", "Linear4bit"}       # Linear4bit: bitsandbytes, a base loaded at 4 bits (hf.set_load_bits)


def wrap(model, targets, ctx: dict) -> list:
    """Replace every target linear layer with a gated-expert wrapper (no experts yet)."""
    cls = _module_class()
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped = []
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if child_name in targets and child.__class__.__name__ in LINEAR_LAYERS:
                w = cls(child, ctx)
                setattr(mod, child_name, w)
                wrapped.append((f"{name}.{child_name}", w))
    return wrapped


def add_expert(wrapped, rank: int, alpha: float, gate_bias: float) -> list:
    params = []
    for _, w in wrapped:
        w.add_expert(rank, alpha, gate_bias)
        params += [w.A[-1], w.B[-1], w.w[-1], w.b[-1]]
    return params


def state(wrapped) -> dict:
    return {name: {"A": [p.detach().cpu() for p in w.A], "B": [p.detach().cpu() for p in w.B],
                   "w": [p.detach().cpu() for p in w.w], "b": [p.detach().cpu() for p in w.b],
                   "scales": list(w.scales)} for name, w in wrapped}


def load_into(model, expert_dir, ctx: dict | None = None) -> list:
    """Wrap `model` and load every saved expert, frozen."""
    import torch
    from torch import nn
    cfg = json.loads((Path(expert_dir) / "experts.json").read_text(encoding="utf-8"))
    sd = torch.load(Path(expert_dir) / "experts.pt", map_location="cpu")
    ctx = ctx if ctx is not None else {}
    # Routing thresholds, one per expert (None: that expert is always on, e.g. older experts).
    ctx["thresholds"] = list(cfg.get("route") or [None] * cfg.get("experts", 0))
    wrapped = wrap(model, cfg["targets"], ctx)
    for name, w in wrapped:
        s = sd[name]
        dev = w.base.weight.device
        for k in range(len(s["A"])):
            for key, plist in (("A", w.A), ("B", w.B), ("w", w.w), ("b", w.b)):
                plist.append(nn.Parameter(s[key][k].to(dev), requires_grad=False))
            w.scales.append(s["scales"][k])
    return wrapped


def save(wrapped, out_dir, targets, meta: dict) -> None:
    import torch
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(state(wrapped), out / "experts.pt")
    n = len(wrapped[0][1].A) if wrapped else 0
    (out / "experts.json").write_text(json.dumps({"targets": targets, "experts": n, **meta}, indent=1),
                                      encoding="utf-8")


class ExpertTrainer:
    """Same interface as PeftTrainer.train(); examples with origin "base" are stay-out examples."""

    def __init__(self, base_model: str, out_root: str, rank: int = 16, lr: float = 2e-4,
                 max_len: int = 384, batch_size: int = 4, seed: int = 0, targets: list | None = None,
                 gate_penalty: float = 1.0, gate_sparsity: float = 0.02, gate_bias: float = 0.0,
                 vram_fraction: float = 0.7, checkpointing: bool = False,
                 max_ram_gb: float | None = None, gated: bool = True, route: bool = False,
                 route_lo: float = 0.1, route_hi: float = 1.0, route_gap: float = 0.5,
                 route_weight: float = 1.0):
        self.base_model, self.out_root = base_model, Path(out_root)
        self.targets = targets or DEFAULT_TARGETS
        self.rank, self.lr, self.max_len, self.batch_size, self.seed = rank, lr, max_len, batch_size, seed
        # (scheduler, warmup share) or None for a constant lr (the default, as every benchmark so far ran).
        self.schedule: tuple[str, float] | None = None
        self.max_len_context = max(max_len, 768)     # lookup practice carries retrieved memories
        self.gate_penalty, self.gate_sparsity, self.gate_bias = gate_penalty, gate_sparsity, gate_bias
        self.vram_fraction, self.checkpointing = vram_fraction, checkpointing
        self.max_ram_gb = max_ram_gb
        # Stopping and resuming (set after construction; the defaults keep the old behaviour): progress is saved every
        # save_every_s seconds as well as every 200 steps, a stop_file that appears stops training cleanly (saved, then
        # ResumableStop), and training pauses while the PC has less than min_free_gb of RAM free. Added in Somni
        # Studio's copy, 2026-12-02 (were a runtime patch there: a run stopped for a game lost up to 4.4 hours).
        self.save_every_s: float | None = None
        # KL anchor (2026-12-04, off at 0): on stay-out (rehearsal) examples, also keep the model's whole next-word
        # distribution close to the model as it was before tonight's expert (all older experts on, the new one off),
        # not only its top answer. Weight per stay-out example, like gate_penalty. Set from sleep.kl_anchor.
        self.kl_anchor: float = 0.0
        self.stop_file: Path | None = None
        # A rest for the card (2026-12-09: the PC hung after ~3.5 h of nonstop training under the VRAM limit):
        # every rest_every_s of training, rest_s with the GPU idle. 0: no rests.
        self.rest_every_s, self.rest_s = 0.0, 0.0
        self.min_free_gb: float = 3.0
        # gated=False is the control: the gate is pinned open (plain LoRA, same code path).
        self.gated = gated
        if not gated:
            self.gate_bias, self.gate_penalty, self.gate_sparsity = 20.0, 0.0, 0.0
        # Routing (WISE-style, Wang et al. 2024): a margin loss teaches each expert to respond
        # strongly (score >= route_hi) to prompts about its own memories and weakly (<= route_lo)
        # to rehearsal prompts; at inference an expert whose score is under its threshold is
        # switched off for that question, so unrelated questions get exactly the base model.
        self.route = route
        self.route_lo, self.route_hi, self.route_gap, self.route_weight = route_lo, route_hi, route_gap, route_weight
        self.runs = 0
        self._sleep_dirs: set[str] = set()
        # Set by the sleep journal: the night's training folders get stable names, so a stopped
        # sleep resumes its training at the last saved step (sleep/journal.py).
        self.name_prefix: str | None = None

    def begin_sleep(self) -> None:
        """Called by the pipeline at the start of each sleep: the next train() adds a new expert;
        later train() calls in the same sleep (dreaming) continue that expert."""
        self._sleep_dirs = set()

    def lr_at(self, step: int, total: int) -> float:
        """The learning rate at this optimizer step: constant, or warm up over the first share of steps then fall
        linearly to zero (the standard PEFT/TRL LoRA schedule; Studio's always-on recipe, models/backends.py)."""
        if not self.schedule or total <= 0:
            return self.lr
        kind, warm_share = self.schedule
        warm = max(1, round(warm_share * total))
        if step < warm:
            return self.lr * (step + 1) / warm
        if kind == "linear":
            return self.lr * max(0.0, (total - step) / max(1, total - warm))
        return self.lr

    def train(self, student, examples, epochs: int = 2, from_base: bool = False,
              resume_adapter: str | None = None, out_name: str | None = None) -> dict:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from .peft_trainer import fit_context, pick_device

        device, dtype = pick_device()
        t0 = time.time()
        try:
            from .hf import clear_cache
            clear_cache()
        except ImportError:
            pass
        from .. import gpu
        gpu.acquire("student")                  # the teacher's server (if any) leaves the GPU
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        tok = AutoTokenizer.from_pretrained(self.base_model)
        from .hf import choose_load_bits, load_kwargs, record_load_failure
        bits = None
        if device == "cuda":
            # Precision from the model's size and what is free, before loading (a model bigger than the card is
            # never loaded onto it at full precision).
            from ..resources import vram_free_for_loading
            bits = choose_load_bits(self.base_model, vram_free_for_loading(4.0), self.out_root)
        model = AutoModelForCausalLM.from_pretrained(self.base_model, low_cpu_mem_usage=True, device_map=device,
                                                     **load_kwargs(device, dtype, bits))

        def too_big(why: str) -> str:
            """A stop for lack of room at full precision, with the card not busy (other programs hold < 2 GB): the
            model is too big to train like this, so the next run loads at 4 bits. Returns the stop's message."""
            from ..resources import vram_others
            others = vram_others()
            if bits is None and others is not None and others < 2 * 2**30 and record_load_failure(self.out_root, why):
                return why + "; the next run loads the model at 4 bits"
            return why
        ctx = {"record": False, "gates": []}
        prev = resume_adapter or getattr(student, "adapter_dir", None)
        if prev and not from_base and is_expert_dir(prev):
            wrapped = load_into(model, prev, ctx)          # older experts: frozen
        else:
            wrapped = wrap(model, self.targets, ctx)
        thresholds = list(ctx.pop("thresholds", []))
        same_sleep = bool(prev) and not from_base and str(prev) in self._sleep_dirs and wrapped and             len(wrapped[0][1].A) > 0
        if same_sleep:
            # Dreaming after consolidation in the same sleep: keep training tonight's expert
            # instead of stacking another one (one expert per night).
            params = []
            for _, w in wrapped:
                for plist in (w.A, w.B, w.w, w.b):
                    plist[-1].requires_grad_(True)
                    params.append(plist[-1])
        else:
            params = add_expert(wrapped, self.rank, 2 * self.rank, self.gate_bias)
        if not self.gated:                                 # freeze the pinned-open gate
            gates = {id(w.w[-1]) for _, w in wrapped} | {id(w.b[-1]) for _, w in wrapped}
            for prm in params:
                if id(prm) in gates:
                    prm.requires_grad_(False)
            params = [prm for prm in params if id(prm) not in gates]
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=0.0)
        model.train()
        if device == "cuda":
            # Fail with a normal out-of-memory error instead of spilling into shared memory: the
            # Windows AMD driver crashed the whole PC (bugcheck 0x7E) during an earlier run.
            from ..resources import cap_vram
            held = torch.cuda.memory_allocated() / 2**30
            print(f"[resources] training model loaded: this process holds {held:.1f} GB of VRAM", flush=True)
            if held > 1.5 * sum(p.numel() * p.element_size() for p in model.parameters()) / 2**30:
                # More than the model itself: list what else is on the GPU (diagnostic).
                import gc
                mine = {id(p) for p in model.parameters()} | {id(b) for b in model.buffers()}
                other = [o for o in gc.get_objects() if torch.is_tensor(o) and o.is_cuda and id(o) not in mine]
                other.sort(key=lambda t: -t.numel() * t.element_size())
                total = sum(t.numel() * t.element_size() for t in other) / 2**30
                print(f"[resources] {len(other)} other GPU tensors, {total:.2f} GB; largest: "
                      + ", ".join(f"{tuple(t.shape)} {t.dtype}" for t in other[:5]), flush=True)
                # Who keeps the leftover MODEL alive? Every full model object except ours, and
                # what refers to it (two levels).
                def desc(o):
                    n = type(o).__name__
                    if n == "frame":
                        return f"frame({o.f_code.co_filename.rsplit(chr(92), 1)[-1]}:{o.f_code.co_name}:{o.f_lineno})"
                    if isinstance(o, dict):
                        return f"dict(keys {[str(k)[:30] for k in list(o)[:4]]})"
                    if isinstance(o, (list, tuple)):
                        return f"{n}(len {len(o)})"
                    return n
                models = [o for o in gc.get_objects() if type(o).__name__.endswith("ForCausalLM") and o is not model]
                for lm in models[:2]:
                    lvl1 = [r for r in gc.get_referrers(lm) if r is not models]
                    print(f"[resources] leftover {type(lm).__name__} referenced by: "
                          + "; ".join(desc(r) + " <- [" + ", ".join(desc(x) for x in gc.get_referrers(r)[:3]
                                                                   if x is not lvl1) + "]" for r in lvl1[:5]),
                          flush=True)
                del other
            # 2.5 GB of the card always stays free, whatever vram_fraction asks (2026-12-03: the PyTorch pool grew to
            # its 12.9 GB cap while the planner measured, 14.7 GB on the whole card; a driver fault earlier that day).
            # Not 4: AMD's runtime memory outside the pool (~2 GB) is already in cap_vram's "others" (the card's
            # counter minus the pool), so 4 counted it twice, and with a browser open the first 9B sleep had 0.0 GB
            # to train in (2026-12-04). The whole card then tops out near 13.5 GB, the peak the 9B ran safely at.
            cap_vram(self.vram_fraction, headroom_gb=2.5)
            if self.checkpointing:              # saves VRAM, but made a run several times slower
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                model.enable_input_require_grads()
            model.config.use_cache = False
        pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

        def encode(ex, limit=None):
            # Lookup-practice examples get room for their context; the rest keep max_len.
            limit = limit or (self.max_len_context if ex.context else self.max_len)
            prompt = fit_context(tok, ex, limit)
            whole = getattr(ex, "formatted", False)     # an application's whole prompt: never cut (the answer,
            #                                             the part trained, is at its end); the VRAM budget below
            #                                             still skips what does not fit
            ids = tok(prompt + ex.answer + tok.eos_token, truncation=not whole, max_length=None if whole else limit,
                      add_special_tokens=False, return_tensors="pt").input_ids[0]
            n_prompt = len(tok(prompt, add_special_tokens=False).input_ids)
            labels = ids.clone()
            labels[:n_prompt] = -100
            return ids, labels, float(ex.weight), ex.origin == "base"

        data = [encode(e) for e in examples]
        rng = random.Random(self.seed + self.runs)

        # The whole schedule is fixed up front, so a stopped run can resume at any step.
        # Similar lengths are grouped (short fact answers vs long code answers), batch order random.
        schedule = []
        pool = 32 * self.batch_size
        for _ in range(epochs):
            order = list(range(len(data)))
            rng.shuffle(order)
            ep = []
            for p0 in range(0, len(order), pool):
                part = sorted(order[p0:p0 + pool], key=lambda i: len(data[i][0]))
                ep += [part[i:i + self.batch_size] for i in range(0, len(part), self.batch_size)]
            rng.shuffle(ep)
            schedule += ep

        stamp = self.name_prefix or f"{int(time.time())}"
        out_dir = self.out_root / (out_name or f"experts-{stamp}-{self.runs:03d}")
        resume_file = out_dir / "resume.pt"
        # Resume only the very same run: same examples (content, not just how many), same settings.
        digest = hashlib.sha256()
        for e in examples:
            digest.update(repr((e.question, e.answer, e.weight, e.origin, getattr(e, "context", None))).encode())
        signature = [len(data), epochs, self.batch_size, self.rank, self.lr, digest.hexdigest()[:16]]
        losses, gate_in, gate_out, tokens, step = [], [], [], 0, 0
        keep_continue, resumed = False, False
        if not resume_file.exists() and (out_dir / "continue.pt").exists():
            # A run that was finished early: the same run again trains the rest, from where it ended. Only the very
            # same run (signature); another run here leaves it alone.
            import shutil
            if torch.load(out_dir / "continue.pt", map_location="cpu").get("signature") == signature:
                shutil.copyfile(out_dir / "continue.pt", resume_file)
                print(f"[resumable] going on with a run that was finished early ({out_dir / 'continue.pt'}); its "
                      f"adapter will be replaced when this run ends", flush=True)
            else:
                print(f"[resumable] {out_dir / 'continue.pt'} is from a different run (other examples or settings): "
                      f"not used, kept", flush=True)
                keep_continue = True
        if resume_file.exists():
            r = torch.load(resume_file, map_location="cpu")
            if r.get("signature") == signature:
                with torch.no_grad():
                    for prm, val in zip(params, r["params"]):
                        prm.copy_(val.to(prm.device))
                opt.load_state_dict(r["opt"])
                step, losses, gate_in, gate_out = r["step"], r["losses"], r["gate_in"], r["gate_out"]
                print(f"[train] resumed at step {step}/{len(schedule)}", flush=True)
                resumed = True

        def save_progress():
            out_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"signature": signature, "step": step, "params": [x.detach().cpu() for x in params],
                        "opt": opt.state_dict(), "losses": losses[-200:], "gate_in": gate_in[-200:],
                        "gate_out": gate_out[-200:]}, resume_file)

        from ..resources import ResourceGovernor, ResumableStop
        gov = ResourceGovernor(self.max_ram_gb, self.min_free_gb)
        micro = self.batch_size                 # cap; lowered only by the RAM governor
        vram_micro = min(self.batch_size, gov.micro_batch_for_vram(self.batch_size))
        # Micro-batches sized by TOKENS, not a count (v3 SQuAD finding: one long lookup example ran
        # out of VRAM at step 115, the count dropped to 1 and stayed there for 11,300 steps, short
        # examples included). An out-of-VRAM halves the token budget; short steps still run whole.
        budget = vram_micro * self.max_len_context

        route_log, kl_log = [], []
        too_long, skipped = None, 0              # examples too long for the GPU (see the OOM handler)
        ckpt_on = bool(self.checkpointing)       # switched on when one example does not fit
        context_limit, trims, untrimmable = None, 0, set()   # ... and the context trimmed to fit instead

        planner = None                            # GPU: steps sized from measured VRAM per token (resources.py)
        # Longer than what fits whole: the prompt read without gradients, only the answer trains (prompt_frozen.py).
        # Turned on by measurement below; off with routing (route scores are taken over the prompt's tokens).
        frozen_ok, fit_len = False, None

        def answer_tail(c) -> int:
            """Tokens an example trains with its prompt frozen: from the position before its first trained label."""
            return len(c[0]) - max(0, prompt_frozen.answer_start(c[1].unsqueeze(0)) - 1)

        def frozen(c) -> bool:
            return frozen_ok and len(c[0]) > fit_len

        def windows(c) -> list:
            """A frozen-prompt example whose answer part is longer than what fits: in windows (answer_windows)."""
            if not frozen(c) or answer_tail(c) <= fit_len:
                return [c]
            return answer_windows(c, max(1, fit_len - 1))

        def micro_for(items) -> int:
            L = -(-max(len(c[0]) for c in items) // 64) * 64
            if planner is not None:
                return planner.micro_batch(micro, L)     # 0: not even one fits the room left now
            n = max(1, min(micro, budget // L))
            return 1 << (n.bit_length() - 1)    # powers of two: few distinct shapes (RAM)

        def route_term(r_ex, stay):
            """Routing margin loss on the batch's route scores (before weighting)."""
            relu = torch.nn.functional.relu
            lr_ = relu(r_ex[stay] - self.route_lo).sum() + relu(self.route_hi - r_ex[~stay]).sum()
            if stay.any() and (~stay).any():          # gap between the two kinds in this batch
                lr_ = lr_ + len(r_ex) * relu(self.route_gap - (r_ex[~stay].min() - r_ex[stay].max()))
            return lr_

        def local_gradients(ids, lab, att, stay, n_stay, n_new):
            """With gradient checkpointing: what each layer's gate and route scores contribute to the
            gradient, given to the layers as they are reached in backward (see _Inject). Same gradient
            as the loss terms themselves. Gate terms are linear in the mean gate (a constant per
            example; zero when the gate is pinned open). The route term needs this batch's route
            scores first: one forward pass without gradients (cheap in VRAM, slower)."""
            count = len(wrapped)                     # each wrapped layer adds one score and one gate
            out = {"gate": None, "route": None}
            if self.gated:
                c = torch.full((len(ids),), self.gate_sparsity / (n_stay + n_new), device=device)
                if stay.any():
                    c = c + stay.float() * self.gate_penalty / n_stay
                out["gate"] = c / count
            if self.route:
                ctx["inject"], ctx["gates"], ctx["record"] = None, [], True
                ctx["scores"], ctx["pmask"] = {}, ((lab == -100) & (att == 1)).float()
                with torch.no_grad():
                    model.model(input_ids=ids, attention_mask=att)
                r = torch.stack(ctx["scores"][len(wrapped[0][1].A) - 1]).mean(0).detach().requires_grad_(True)
                ctx["scores"], ctx["gates"], ctx["record"] = None, [], False
                term = self.route_weight * route_term(r, stay) / (n_stay + n_new)
                (grad,) = torch.autograd.grad(term, r, allow_unused=True)
                out["route"] = (grad if grad is not None else torch.zeros_like(r)) / count
            return out

        def run_micro(items, W, n_stay, n_new, frozen_prompt: bool = False, share: float = 1.0):
            """Forward/backward one micro-batch; terms scaled so a full batch gives the same loss. frozen_prompt: one
            example, its prompt read without gradients (prompt_frozen.py)."""
            nonlocal tokens
            L = -(-max(len(c[0]) for c in items) // 64) * 64             # few distinct shapes
            ids = torch.full((len(items), L), pad)
            lab = torch.full((len(items), L), -100)
            att = torch.zeros((len(items), L), dtype=torch.long)
            for j, (a, b, _, _) in enumerate(items):
                ids[j, :len(a)], lab[j, :len(b)], att[j, :len(a)] = a, b, 1
            ids, lab, att = ids.to(device), lab.to(device), att.to(device)
            stay = torch.tensor([c[3] for c in items], device=device, dtype=torch.bool)
            ref_hidden = None
            if self.kl_anchor > 0 and stay.any() and not frozen_prompt:
                # The reference: the same stay-out examples through the model as it was before tonight's expert.
                saved = {k: ctx.get(k) for k in ("record", "inject", "scores")}
                ctx["record"], ctx["inject"], ctx["scores"], ctx["skip_new"] = False, None, None, True
                try:
                    with torch.no_grad():
                        ref_hidden = model.model(input_ids=ids[stay], attention_mask=att[stay]).last_hidden_state[:, :-1]
                finally:
                    ctx["skip_new"] = False
                    ctx.update(saved)
            ctx["inject"] = local_gradients(ids, lab, att, stay, n_stay, n_new) if ckpt_on else None
            ctx["gates"] = []
            ctx["record"] = True
            if self.route:
                ctx["scores"], ctx["pmask"] = {}, ((lab == -100) & (att == 1)).float()
            # Vocabulary scores only at answer positions (full logits were the largest allocation).
            if frozen_prompt:
                split = max(0, prompt_frozen.answer_start(lab) - 1)   # hidden[split] predicts the first answer token
                inject = ctx["inject"]
                ctx["record"], ctx["inject"] = False, None             # the prompt read records nothing

                def on_tail():
                    ctx["record"], ctx["inject"] = True, inject
                hidden = prompt_frozen.forward(model.model, ids, att, split, on_tail=on_tail)[:, :-1]
            else:
                hidden = model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
            # Recording stays on until backward is done: with gradient checkpointing each layer's
            # forward runs again during backward and must do the same work (2026-11-22: "A different
            # number of tensors was saved during the original forward and recomputation", 130 vs
            # 102, when scoring was off by then). Without checkpointing there is no second run.
            r_ex = None
            if self.route:
                r_ex = torch.stack(ctx["scores"][len(wrapped[0][1].A) - 1]).mean(0)   # (batch,)
                ctx["scores"] = {}                  # the recomputation writes here, unread
            target = lab[:, 1:]
            sel = target != -100
            h, t = hidden[sel], target[sel]
            n = len(t)
            pad_rows = -(-n // 64) * 64 - n
            if pad_rows:
                h = torch.cat([h, h.new_zeros(pad_rows, h.size(-1))])
                t = torch.cat([t, t.new_full((pad_rows,), -100)])
            tok_loss = vocab_loss(h, t)[:n]
            per_ex = torch.zeros(len(items), device=device).index_add(0, sel.nonzero()[:, 0], tok_loss)
            per_ex = per_ex / sel.sum(1).clamp(min=1)
            w = torch.tensor([c[2] for c in items], device=device)
            loss = (per_ex * w).sum() / W
            g_ex = torch.stack(ctx["gates"]).mean(0)                     # (batch,) mean gate
            ctx["gates"] = []
            if ref_hidden is not None:
                sel_s = sel[stay]
                kl_tok = chunked_kl(model.lm_head, hidden[stay][sel_s], ref_hidden[sel_s])
                kl_ex = torch.zeros(int(stay.sum()), device=device).index_add(0, sel_s.nonzero()[:, 0], kl_tok)
                kl_ex = kl_ex / sel_s.sum(1).clamp(min=1)
                loss = loss + share * self.kl_anchor * kl_ex.sum() / n_stay
                kl_log.append(kl_ex.mean().item())
            if stay.any():
                loss = loss + share * self.gate_penalty * g_ex[stay].sum() / n_stay   # stay out of old skills
            loss = loss + share * self.gate_sparsity * g_ex.sum() / (n_stay + n_new)  # open only where needed
            if r_ex is not None:
                loss = loss + self.route_weight * route_term(r_ex, stay) / (n_stay + n_new)
                route_log.append((r_ex[~stay].mean().item() if (~stay).any() else None,
                                  r_ex[stay].mean().item() if stay.any() else None))
            loss.backward()
            ctx["record"], ctx["gates"], ctx["inject"] = False, [], None
            if self.route:
                ctx["scores"] = None
            tokens += int(att.sum())
            return (loss.item(), g_ex[stay].sum().item() if stay.any() else 0.0,
                    g_ex[~stay].sum().item() if (~stay).any() else 0.0)

        def vocab_loss(h, t):
            return chunked_vocab_loss(model.lm_head, h, t)

        def measured_micro(items, W, n_stay, n_new, share: float = 1.0):
            """run_micro, with the step's added peak VRAM given to the planner (frozen-prompt examples: run alone,
            not given to it; their cost was measured on the worst ones before training, see try_frozen)."""
            if planner is None or (len(items) == 1 and frozen(items[0])):
                return run_micro(items, W, n_stay, n_new, frozen_prompt=bool(items) and frozen(items[0]),
                                 share=share)
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            out = run_micro(items, W, n_stay, n_new)
            torch.cuda.synchronize()
            L = -(-max(len(c[0]) for c in items) // 64) * 64
            planner.observe(len(items), L, torch.cuda.max_memory_allocated() - before)
            return out

        def calibrate() -> int:
            """Measure VRAM per token on a ladder of lengths (smallest first, each only if the ones below predict it
            fits), without training: gradients are dropped. Returns the longest length that fits alone."""
            nonlocal tokens
            src = max(data, key=lambda c: len(c[0]))[0]
            longest = -(-len(src) // 64) * 64
            fit = 0
            for length in planner.ladder(longest):
                length = -(-length // 64) * 64
                if planner.per_token is not None and not planner.fits(1, length):
                    break
                ids = src.repeat(-(-length // len(src)))[:length]
                lab = torch.full_like(ids, -100)
                lab[-min(64, length // 4):] = ids[-min(64, length // 4):]
                kept = tokens
                try:
                    measured_micro([(ids, lab, 1.0, False)], 1.0, 1, 1)
                except torch.OutOfMemoryError:
                    # The process's hard cap refused it (the card itself stays under the cap): this length does
                    # not fit like this. No retry here; the caller turns on checkpointing or plans around it.
                    opt.zero_grad(set_to_none=True)
                    ctx["gates"], ctx["record"], ctx["scores"], ctx["inject"] = [], False, None, None
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()
                    tokens = kept
                    print(f"[resources] {length} tokens refused by the VRAM cap while measuring", flush=True)
                    break
                tokens = kept
                print(f"[resources] measured {length} tokens: {planner.per_token / 2**20:.2f} MB a token (worst) "
                      f"+ {planner.fixed / 2**20:.0f} MB fixed, "
                      f"pool {torch.cuda.memory_reserved() / 2**30:.1f} GB", flush=True)
                opt.zero_grad(set_to_none=True)
                ctx["gates"], ctx["record"], ctx["scores"] = [], False, None
                if not planner.fits(1, length):          # measured over the line: this length is too long
                    break
                fit = length
                torch.cuda.empty_cache()                 # the pool shrinks back between rungs
            torch.cuda.empty_cache()
            return fit

        def try_frozen(fit: int) -> bool:
            """Can examples longer than `fit` train with their prompt frozen? Measured on the worst ones before
            training: the longest example (prompt cache, attention over it) and the one with the longest answer
            part, both as the last window answer_windows makes. Both must stay under the planner's line; then every
            long example trains, its answer in windows if it is longer than `fit`."""
            nonlocal tokens
            long_ones = [c for c in data if len(c[0]) > fit]
            if not long_ones:
                return False
            # The worst windows: the longest example's last one (longest prefix) and the longest answer part.
            nonlocal frozen_ok, fit_len
            was = frozen_ok, fit_len
            frozen_ok, fit_len = True, fit
            cands = [windows(c)[-1] for c in long_ones]
            frozen_ok, fit_len = was
            cands = [c for c in cands if len(c[0]) > fit]
            if not cands:
                return False
            worst = {id(c): c for c in (max(cands, key=lambda c: len(c[0])), max(cands, key=answer_tail))}
            for c in worst.values():
                kept = tokens
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                try:
                    run_micro([c], 1.0, 1, 1, frozen_prompt=True)
                    torch.cuda.synchronize()
                    added = torch.cuda.max_memory_allocated() - before
                except torch.OutOfMemoryError:
                    added = None
                opt.zero_grad(set_to_none=True)
                ctx["gates"], ctx["record"], ctx["scores"], ctx["inject"] = [], False, None, None
                tokens = kept
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                if added is None or added > planner.target():
                    print(f"[resources] prompt-frozen training does not fit for {len(c[0])} tokens "
                          f"({answer_tail(c)} trained): long examples skipped", flush=True)
                    return False
                print(f"[resources] measured prompt-frozen {len(c[0])} tokens ({answer_tail(c)} trained): "
                      f"{added / 2**30:.2f} GB", flush=True)
            return True

        if device == "cuda":
            from ..resources import VramPlanner, vram_room
            baseline = torch.cuda.memory_allocated()
            room = vram_room(baseline)
            planner = VramPlanner(room if room is not None else 0.0, start_tokens=64)
            print(f"[resources] VRAM room for training above the model: {planner.room / 2**30:.1f} GB "
                  f"(steps planned to stay under {planner.target() / 2**30:.1f} GB)", flush=True)
            if planner.target() < 0.5 * 2**30:
                raise ResumableStop(too_big(f"the GPU has only {planner.room / 2**30:.1f} GB free for training; run "
                                            "again when other programs have released it"))
            longest = max(len(c[0]) for c in data)
            fit = calibrate()
            if fit < longest and not ckpt_on:
                # The longest examples do not fit as they are: gradient checkpointing (activations recomputed in
                # backward) costs far less VRAM per token; measured again from the start.
                ckpt_on = True
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                model.enable_input_require_grads()
                planner = VramPlanner(planner.room, start_tokens=64)
                fit = calibrate()
                print("[resources] gradient checkpointing on: the longest examples need it", flush=True)
            if planner.per_token is None:
                raise ResumableStop(too_big("not even 64 tokens fit the free VRAM with checkpointing; run again when "
                                            "the GPU is free"))
            print(f"[resources] measured {planner.per_token / 2**20:.2f} MB per training token + "
                  f"{planner.fixed / 2**20:.0f} MB per step; longest that fits "
                  f"alone: {fit} tokens (longest example {longest})", flush=True)
            if fit < min(SHORT_EXAMPLE, longest):
                raise ResumableStop(too_big("not even a short example fits the free VRAM; run again when the GPU is "
                                            "free"))
            if fit < longest and not self.route and try_frozen(fit):
                # Longer than what fits whole: trained with the prompt read without gradients (one at a time).
                frozen_ok, fit_len = True, fit
                n_frozen = sum(1 for c in data if frozen(c))
                too_long = fit + 1                      # only for examples whose answer part alone is too long
                print(f"[resources] {n_frozen} examples over {fit} tokens train with their prompt frozen "
                      f"(read without gradients; only the answer trains)", flush=True)
            elif fit < longest:
                # Planned, not discovered by running out: examples with retrieved memories are trimmed to fit, others
                # longer than what fits are skipped (counted in the result).
                context_limit = fit
                too_long = fit + 1
                print(f"[resources] examples over {fit} tokens: trimmed if they carry memories, otherwise skipped",
                      flush=True)
        ooms = 0

        last_save = last_rest = time.time()
        finished_early, rested_at = False, -1
        finish = Path(self.stop_file).with_name("FINISH") if self.stop_file is not None else None
        if finish is not None and finish.exists() and not resumed:
            # Left from before this run started (asked for after a run had ended): not for this one. A run going on
            # from a save keeps it: a finish asked for while it was paused is meant for it.
            print(f"[resumable] {finish} is left from before this run: removed", flush=True)
            finish.unlink(missing_ok=True)

        def asked() -> bool:                # a stat each step: a stop or finish is seen at once, not 20 steps later
            return (self.stop_file is not None and Path(self.stop_file).exists()) or \
                (finish is not None and finish.exists())
        while step < len(schedule):
            if step % 20 == 0 or asked():
                # FINISH beside the stop file (2026-12-08, the user: "once i say stop we keep however many finished
                # and train the rest next time"): end now with what is learned so far, as a finished adapter; the
                # progress is kept as continue.pt, and the same run started again later goes on from this step.
                if step and finish is not None and finish.exists():
                    save_progress()
                    import shutil
                    shutil.copyfile(resume_file, out_dir / "continue.pt")
                    print(f"[resumable] asked to finish ({finish}): ending at step {step}/{len(schedule)}; "
                          f"the rest goes on from here next time", flush=True)
                    finished_early = True
                    try:
                        finish.unlink()     # used up: the next run trains the rest instead of finishing again at once
                    except OSError:
                        pass
                    break
                if self.stop_file is not None and Path(self.stop_file).exists():
                    print(f"[resumable] asked to stop ({self.stop_file}): saving and stopping", flush=True)
                    save_progress()
                    raise ResumableStop(f"asked to stop; progress saved at step {step}")
                if self.save_every_s and time.time() - last_save >= self.save_every_s and step:
                    save_progress()
                    last_save = time.time()
                    print(f"[resumable] progress saved at step {step}", flush=True)
                if self.rest_every_s and self.rest_s and rested_at != step and \
                        time.time() - last_rest >= self.rest_every_s:
                    rested_at = step
                    if device == "cuda":
                        torch.cuda.synchronize()
                    print(f"[resources] resting the GPU {self.rest_s:.0f} s at step {step}", flush=True)
                    rest_end = time.time() + self.rest_s
                    while time.time() < rest_end:   # in slices: a pause or finish is still seen within seconds
                        if asked():
                            break
                        time.sleep(min(5.0, max(0.0, rest_end - time.time())))
                    last_rest = time.time()
                    continue                        # back to the checks above: stop or finish before training on
                gov.wait_if_pc_busy()
                if planner is not None and step:
                    # Other programs may have taken VRAM (a game, Studio's model) or given it back: steps follow.
                    room = vram_room(baseline)
                    if room is not None and planner.update_room(room):
                        print(f"[resources] VRAM room now {room / 2**30:.1f} GB: smaller steps", flush=True)
                    if planner.target() < 0.5 * 2**30:
                        save_progress()
                        raise ResumableStop(f"other programs took the GPU's memory; progress saved at step {step}")
                if not gov.own_usage_ok():
                    if micro > 1:
                        micro = max(1, micro // 2)
                        print(f"[resources] training at {gov.rss():.1f} GB RAM: micro-batch -> {micro}",
                              flush=True)
                    if not gov.own_usage_ok():
                        save_progress()
                        raise ResumableStop(f"training process at {gov.rss():.1f} GB RAM (limit "
                                            f"{gov.ram_limit:.1f} GB); progress saved at step {step}")
            if context_limit is not None:      # trimmed to what fits (see the OOM handler)
                for i in schedule[step]:
                    if examples[i].context and len(data[i][0]) > context_limit and i not in untrimmable:
                        trimmed = encode(examples[i], context_limit)
                        if len(trimmed[0]) < len(data[i][0]) and int((trimmed[1] != -100).sum()) == \
                                int((data[i][1] != -100).sum()):          # the whole answer is still there
                            data[i] = trimmed
                            trims += 1
                        else:
                            untrimmable.add(i)
            idx = [i for i in schedule[step] if too_long is None or len(data[i][0]) < too_long or frozen(data[i])]
            idx = [i for i in idx if not frozen(data[i])] + [i for i in idx if frozen(data[i])]   # frozen ones last
            chunk = [data[i] for i in idx]
            if not chunk:                       # every example of this step is too long for the GPU
                skipped += len(schedule[step])
                step += 1
                continue
            skipped += len(schedule[step]) - len(chunk)
            W = sum(c[2] for c in chunk)
            n_stay = sum(1 for c in chunk if c[3])
            n_new = len(chunk) - n_stay
            whole = [c for c in chunk if not frozen(c)]
            mb = micro_for(whole) if whole else 1
            if mb == 0 and frozen_ok and planner is not None:
                # Less room than when fit_len was measured (2026-12-08: room 3.4 -> 2.0 GB and step 80 stopped the
                # run on every retry): what no longer fits whole trains with its prompt frozen, as the longer ones do.
                shorter = max((L for L in range(64, fit_len, 64) if planner.fits(1, L)), default=0)
                if shorter >= SHORT_EXAMPLE and try_frozen(shorter):   # measured again for the smaller room
                    fit_len = shorter
                    print(f"[resources] room shrank: examples over {fit_len} tokens now train with their prompt "
                          f"frozen", flush=True)
                    continue
            if mb == 0:
                # The plan says not even one of these fits the room left now (other programs took VRAM): never
                # tried, saved and stopped, run again later.
                save_progress()
                raise ResumableStop(f"step {step} does not fit the VRAM free now; progress saved")
            try:
                tot, gs, gn = 0.0, 0.0, 0.0
                for m in range(0, len(whole), mb):
                    a, b, c = measured_micro(whole[m:m + mb], W, max(1, n_stay), max(1, n_new))
                    tot, gs, gn = tot + a, gs + b, gn + c
                for one in chunk[len(whole):]:                    # prompt frozen: one at a time
                    for win in windows(one):                      # a long answer: window by window
                        a, b, c = measured_micro([win], W, max(1, n_stay), max(1, n_new), share=win[2] / one[2] if one[2] else 1.0)
                        tot, gs, gn = tot + a, gs + b, gn + c
            except torch.OutOfMemoryError:
                if planner is not None:
                    # With a plan this should not happen: something else took VRAM between checks, or the plan is
                    # wrong. Never hammer the card with retries (2026-12-03: a retry loop ended in a driver fault):
                    # once, smaller and with a worse cost per token; a second time, save and stop.
                    opt.zero_grad(set_to_none=True)
                    ctx["gates"], ctx["record"], ctx["scores"] = [], False, None
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()
                    ooms += 1
                    print(f"[resources] out of VRAM at step {step} despite the plan ({ooms})", flush=True)
                    if ooms >= 2:
                        save_progress()
                        raise ResumableStop(f"out of VRAM twice despite the plan; progress saved at step {step}")
                    planner.distrust(1.5)
                    continue
                # Out of VRAM (another program, e.g. the teacher's server, holds some): drop this
                # step's partial gradients, free memory, retry the SAME step with half the
                # micro-batch. Same math, just slower. At micro-batch 1: save and stop.
                longest = max(len(c[0]) for c in chunk)
                answer = max(int((c[1] != -100).sum()) for c in chunk)
                print(f"[resources] out of VRAM at step {step}: {len(chunk)} examples, longest {longest} "
                      f"tokens ({answer} answer tokens), micro-batch {mb}; VRAM allocated "
                      f"{torch.cuda.memory_allocated() / 2**30:.2f} GB, peak "
                      f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
                opt.zero_grad(set_to_none=True)
                ctx["gates"], ctx["record"], ctx["scores"] = [], False, None
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                if mb == 1:
                    # One example alone does not fit. Measured on a 4B model (2026-11-22): ~9 MB of
                    # VRAM per training token, with or without gradient checkpointing (the routing
                    # and gate terms reach every layer at once), so with 3 GB above the model an
                    # example over ~300 tokens never fits, and it stopped the whole night. A long
                    # example is skipped from now on (counted in the result; the gates judge what
                    # was learned). A short one not fitting means the GPU is busy: save and stop.
                    failed = len(chunk[m][0])
                    if not ckpt_on and device == "cuda":
                        # First: gradient checkpointing (layer activations recomputed in backward, gate
                        # and route gradients given per layer). Same training, ~9x less VRAM per token
                        # on a 4B model, slower. Then trimming, then skipping.
                        ckpt_on = True
                        budget = vram_micro * self.max_len_context   # far less VRAM per token now
                        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                        model.enable_input_require_grads()
                        print("[resources] out of VRAM: training on with gradient checkpointing (less VRAM, slower)",
                              flush=True)
                        continue
                    if failed <= SHORT_EXAMPLE:
                        save_progress()
                        raise ResumableStop(f"out of VRAM even at micro-batch 1; progress saved at step {step}")
                    if examples[idx[m]].context and idx[m] not in untrimmable and \
                            (context_limit is None or failed <= context_limit):
                        # First: fewer retrieved memories (the cited one stays), so the example is
                        # still trained, reading its memory. Only if that cannot help: skip.
                        context_limit = max(SHORT_EXAMPLE, failed * 3 // 4)
                        print(f"[resources] examples with retrieved memories are trimmed to {context_limit} "
                              f"tokens to fit the free VRAM", flush=True)
                        continue
                    too_long = failed if too_long is None else min(too_long, failed)
                    print(f"[resources] examples of {too_long}+ tokens do not fit in the free VRAM: "
                          f"skipped from now on", flush=True)
                    continue
                budget = max(64, budget // 2)
                print(f"[resources] out of VRAM at step {step}: token budget -> {budget}, retrying", flush=True)
                continue
            for group in opt.param_groups:
                group["lr"] = self.lr_at(step, len(schedule))
            opt.step()
            opt.zero_grad()
            losses.append(tot)
            if n_stay:
                gate_out.append(gs / n_stay)
            if n_new:
                gate_in.append(gn / n_new)
            step += 1
            if step <= 3 and device == "cuda":     # what one step leaves on the GPU, and its peak
                print(f"[resources] after step {step}: VRAM allocated {torch.cuda.memory_allocated() / 2**30:.2f} GB,"
                      f" step peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB "
                      f"(longest {max(len(c[0]) for c in chunk)} tokens, {len(chunk)} examples)", flush=True)
                torch.cuda.reset_peak_memory_stats()
            if step % 200 == 0:
                save_progress()
            if step % 100 == 0:
                print(f"[train] step {step}/{len(schedule)} loss {sum(losses[-100:]) / 100:.3f} "
                      f"gate new {sum(gate_in[-100:]) / max(1, len(gate_in[-100:])):.3f} "
                      f"stay-out {sum(gate_out[-100:]) / max(1, len(gate_out[-100:])):.3f} "
                      f"({time.time() - t0:.0f} s) RAM {gov.rss():.1f} GB micro {micro} budget {budget}"
                      + (_route_line(route_log[-400:]) if self.route else "")
                      + (f" kl {sum(kl_log[-100:]) / len(kl_log[-100:]):.4f}" if kl_log else ""), flush=True)
        self.runs += 1
        if resume_file.exists():
            resume_file.unlink()
        if not finished_early and not keep_continue and (out_dir / "continue.pt").exists():
            (out_dir / "continue.pt").unlink()            # the rest is trained: nothing left to go on with
        tail = lambda xs: round(sum(xs[-50:]) / max(1, len(xs[-50:])), 4)
        route_info = {}
        earlier = thresholds.pop() if same_sleep and thresholds else None
        if self.route and any(d[3] for d in data) and any(not d[3] for d in data):
            model.eval()
            eps, route_info = calibrate_route(model, ctx, data, len(wrapped[0][1].A) - 1, device, pad,
                                              random.Random(self.seed))
            thresholds.append(eps)
            print(f"[route] threshold {eps:.4f}; {route_info}", flush=True)
        else:
            # Without both kinds of prompt there is nothing to calibrate on: keep tonight's
            # earlier threshold (dreaming continues the same expert), never 0 (= always on).
            thresholds.append(earlier)
        save(wrapped, out_dir, self.targets, {"rank": self.rank, "lr": self.lr,
                                               "gate_penalty": self.gate_penalty, "route": thresholds,
                                               "route_calibration": route_info})
        self._sleep_dirs.add(str(out_dir))
        if student is not None and hasattr(student, "adapter_dir"):
            student.adapter_dir = str(out_dir)
        release(model)
        del model, opt, wrapped
        secs = time.time() - t0
        if trims:
            print(f"[resources] trimmed the retrieved memories of {trims} examples to {context_limit} tokens",
                  flush=True)
        if skipped:
            print(f"[resources] skipped {skipped} example uses of {too_long}+ tokens (too long for the free VRAM)",
                  flush=True)
        return {"skipped_too_long": skipped, "too_long_tokens": too_long, "context_trimmed": trims,
                "context_limit": context_limit, "loss": tail(losses), "gate_new": tail(gate_in), "gate_stay_out": tail(gate_out),
                "examples": len(examples), "adapter": str(out_dir), "from_base": from_base,
                "route": route_info,
                "device": device, "seconds": round(secs, 1),
                "tokens_per_second": round(tokens / secs, 1) if secs else None,
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None}


def release(model) -> None:
    """Free a trained model's memory now. `del` alone left it on the card: transformers models hold reference
    cycles, so 7 GB stayed allocated after training and the evaluation's load ran out of VRAM (Somni Studio,
    2026-12-03 05:52, a whole night lost). As hf.clear_cache does: weights to "meta", a full collection, the cache
    emptied."""
    import gc

    import torch
    try:
        model.to("meta")
    except Exception:  # noqa: BLE001 - 4-bit models refuse .to(): empty their tensors in place (2026-12-04)
        from .hf import drop_tensors
        drop_tensors(model)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _route_line(log) -> str:
    mem = [a for a, _ in log if a is not None]
    reh = [b for _, b in log if b is not None]
    f = lambda xs: f"{sum(xs) / len(xs):.3f}" if xs else "-"
    return f" route new {f(mem)} rehearsal {f(reh)}"


def calibrate_route(model, ctx, data, k, device, pad, rng, n: int = 400, micro: int = 8):
    """Threshold for expert k from its scores on (a sample of) its own training prompts: memory
    prompts vs rehearsal prompts. The rule is fixed in advance, never tuned on the evaluation:
    the geometric midpoint between the rehearsal 95th and memory 5th percentiles when they
    separate, else between the two medians."""
    import torch
    mem = [d for d in data if not d[3]]
    reh = [d for d in data if d[3]]

    def scores(items):
        # An out-of-memory error halves the batch and tries again with the same sample (the random state is put
        # back), so the threshold is the same one (Somni Studio, 2026-11-24: a night trained all 352 steps and then
        # died here, with long how-to contexts in the prompts and other programs holding ~6 GB).
        nonlocal micro
        state = rng.getstate()
        while True:
            try:
                return scores_once(items)
            except Exception as exc:  # noqa: BLE001 - only an out-of-memory error is retried
                if "out of memory" not in str(exc).lower() or micro <= 1:
                    raise
                micro //= 2
                rng.setstate(state)
                ctx["scores"] = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f"[resources] out of VRAM setting the route; batch -> {micro}", flush=True)

    def scores_once(items):
        items = rng.sample(items, min(n, len(items)))
        out = []
        for j in range(0, len(items), micro):
            part = items[j:j + micro]
            prompts = [d[0][d[1] == -100] for d in part]             # prompt tokens only
            L = max(len(x) for x in prompts)
            ids = torch.full((len(part), L), pad)
            att = torch.zeros((len(part), L), dtype=torch.long)
            for i, x in enumerate(prompts):
                ids[i, L - len(x):], att[i, L - len(x):] = x, 1      # left padded, as at inference
            ids, att = ids.to(device), att.to(device)
            ctx["scores"], ctx["pmask"] = {}, att.float()
            with torch.no_grad():
                model.model(input_ids=ids, attention_mask=att)
            out += torch.stack(ctx["scores"][k]).mean(0).tolist()
            ctx["scores"] = None
        return sorted(out)

    sm, sr = scores(mem), scores(reh)
    if not sm or not sr:
        return 0.0, {}
    pct = lambda xs, q: xs[min(len(xs) - 1, int(q * len(xs)))]
    lo, hi = pct(sr, 0.95), pct(sm, 0.05)
    eps = (lo * hi) ** 0.5 if hi > lo else (pct(sr, 0.5) * pct(sm, 0.5)) ** 0.5
    info = {"memory": [round(pct(sm, q), 4) for q in (0.05, 0.5, 0.95)],
            "rehearsal": [round(pct(sr, q), 4) for q in (0.05, 0.5, 0.95)],
            "train_memory_on": round(sum(x >= eps for x in sm) / len(sm), 3),
            "train_rehearsal_on": round(sum(x >= eps for x in sr) / len(sr), 3)}
    return float(eps), info
