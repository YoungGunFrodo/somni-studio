"""In-process student for SLEEP on the real backend: a Hugging Face base model plus the LoRA
adapter of a checkpoint, run with PyTorch (GPU when available).

Sleep needs two versions of the student at once (current checkpoint and candidate) to run the
paired evaluation gates; a server would have to swap adapters for every probe. Wake still uses
llama-server (models/llm.py) with the approved adapter converted to GGUF.

A checkpoint folder holds `adapter/` (PEFT) and, once approved, `adapter.gguf`. The base
checkpoint has no adapter.
"""
from __future__ import annotations

import time

import shutil
import threading
from pathlib import Path

from .base import ABSTAIN, Answer, normalize
from .llm import MEMORY_PREAMBLE, cited_memory

_CACHE: dict = {}          # (base_model, adapter_dir[, dtype]) -> (model, tok); at most cache_limit() kept
ONE_MODEL_BELOW_GB = 24    # a card smaller than this holds one 4B model at a time
_LOAD_DTYPE = None         # set_load_dtype(): what models load in when no dtype is asked for

# ROCm architectures with native bf16 matrix math: CDNA2/3 (MI200/MI300) and RDNA3/4.
_ROCM_FAST_BF16 = ("gfx90a", "gfx94", "gfx95", "gfx11", "gfx12")


def cache_limit(total_gb: float | None = None) -> int:
    """How many models the cache holds. Two 4B models are 15.2 GB: on a card under 24 GB they do not fit beside
    training (2026-11-22, Somni Studio: dreaming loaded the teacher next to the just-trained student and ran out of
    VRAM), so there one is loaded at a time, the other freed first. Dreaming asks all teacher questions, then all
    student ones, so the switches are few."""
    if total_gb is None:
        try:
            import torch
            if not torch.cuda.is_available():
                return 2
            total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
        except ImportError:
            return 2
    return 1 if total_gb < ONE_MODEL_BELOW_GB else 2


def text_dtype():
    """The dtype for writing text (the teacher) on this machine: bf16 where the GPU has fast bf16 math, else fp16
    with the same words (measured on an RX 6800, RDNA2: Qwen3-1.7B 5.5 tok/s in bf16, 26.1 in fp16), fp32 on CPU.
    Training and the student keep pick_device()'s dtype."""
    import torch
    if not torch.cuda.is_available():
        return torch.float32
    if torch.version.hip:
        arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "") or ""
        return torch.bfloat16 if arch.startswith(_ROCM_FAST_BF16) else torch.float16
    major, _ = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if major >= 8 else torch.float16       # NVIDIA: bf16 from Ampere on


def _register_release() -> None:
    from .. import gpu
    gpu.register("student", clear_cache)


def clear_cache() -> None:
    # Free the weights themselves, not just our reference: a real night kept a whole 3.2 GB model
    # alive through a finished answer_many() frame that something still referenced, so dropping
    # the cache entry freed nothing. Moving the weights to the "meta" device frees the VRAM even
    # if a stale reference survives (traced 2026-11-10 with the ExpertTrainer diagnostic).
    for model, _tok in list(_CACHE.values()):
        try:
            model.to("meta")
        except Exception:
            # A 4-bit (bitsandbytes) model refuses .to(): its weights stayed on the card, and the next load of the
            # 9B found 0.0 GB free and faulted the GPU (2026-12-04, the first Qwen3.5-9B sleep). Empty every
            # tensor in place instead.
            drop_tensors(model)
    _CACHE.clear()
    # Transformers models hold reference cycles: without a full collection the dropped models
    # stay in VRAM (a real night trained next to a leftover 3.4 GB copy and ran out of VRAM).
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def drop_tensors(model) -> None:
    """Free a model's weights where they are, for models that cannot be moved to "meta" (4-bit ones): every
    parameter and buffer becomes an empty tensor, so a stale reference to the model holds no memory."""
    try:
        import torch
    except ImportError:
        return
    for module in model.modules():
        for name, prm in list(module._parameters.items()):
            if prm is not None:
                module._parameters[name] = torch.nn.Parameter(torch.empty(0), requires_grad=False)
        for name, buf in list(module._buffers.items()):
            if buf is not None:
                module._buffers[name] = torch.empty(0)


_LOAD_LOCK = threading.RLock()      # two threads must never load the same model twice


def set_load_dtype(dtype) -> None:
    """The dtype models load in when _load is given none, for a process that only answers (Somni Studio: fp16 on
    GPUs without fast bf16 math, 4.7x faster generation on an RX 6800). Training keeps pick_device()'s dtype: a
    sleep runs in its own process. Set it before the first load; the cache key stays (base, adapter), so
    HFStudent finds the model loaded this way. None: pick_device()'s again."""
    global _LOAD_DTYPE
    _LOAD_DTYPE = dtype


_LOAD_BITS = None          # set_load_bits(): 4 loads base weights at 4 bits on the GPU (QLoRA-style)


def set_load_bits(bits: int | None) -> None:
    """Load base models onto the GPU at 4 bits (nf4, bf16 compute; bitsandbytes), for answering and training alike,
    so a base twice the card's size in bf16 still trains (a 9B: 19 GB in bf16, ~6 GB at 4 bits). Experts are trained
    against the 4-bit weights and may be served on a higher-precision copy of the base (usual QLoRA practice).
    None (default): full precision. Added in Somni Studio's copy, 2026-12-03 (was a runtime patch, somni/four_bit.py,
    measured 2026-11-28: Qwen3-4B loaded in 2.85 GB and trained on the RX 6800)."""
    if bits not in (None, 4):
        raise ValueError("only 4-bit loading is supported")
    global _LOAD_BITS
    _LOAD_BITS = bits


MIN_TRAIN_ROOM = 1.5 * 2 ** 30   # bytes above the weights a training run needs at least (checkpointing, short steps)
FALLBACK_FILE = "load_bits.json"   # in a trainer's output folder: full precision failed there, 4 bits next time


def weights_bytes(model: str) -> int | None:
    """Size of a model's weight files (a folder, or a Hugging Face name already in the local cache), read from disk
    without loading anything. None if unknown."""
    folder = Path(model)
    if not folder.is_dir():
        try:
            from huggingface_hub import snapshot_download
            folder = Path(snapshot_download(model, local_files_only=True))
        except Exception:  # noqa: BLE001 - not cached / no hub: unknown
            return None
    files = list(folder.glob("*.safetensors")) or list(folder.glob("*.bin"))
    return sum(f.stat().st_size for f in files) or None


def can_load_4bit() -> bool:
    try:
        import bitsandbytes  # noqa: F401
        return True
    except Exception:  # noqa: BLE001 - not installed, or no build for this GPU
        return False


def choose_load_bits(model: str, free_bytes: float | None, out_dir: str | None = None, log=print) -> int | None:
    """The training precision for this model on this machine, decided BEFORE loading (a model larger than the card
    must never be loaded onto it at full precision: Windows spills it into shared memory). set_load_bits() given
    explicitly wins. Otherwise: full precision if the weights plus MIN_TRAIN_ROOM fit what is free (free_bytes: the
    card's free memory less what must stay free), else 4 bits if bitsandbytes works here. A run that failed at full
    precision for lack of room (FALLBACK_FILE in out_dir, see record_load_failure) loads at 4 bits.
    Added in Somni Studio's copy, 2026-12-03 (the user: training should recognise a model too big for the machine
    and change method, for anyone's model)."""
    if _LOAD_BITS is not None:
        return _LOAD_BITS
    if out_dir and (Path(out_dir) / FALLBACK_FILE).exists() and can_load_4bit():
        log(f"[resources] loading at 4 bits: full precision did not fit last time ({FALLBACK_FILE})")
        return 4
    size = weights_bytes(model)
    if size is None or free_bytes is None:
        return None
    gb = 2 ** 30
    if size + MIN_TRAIN_ROOM <= free_bytes:
        log(f"[resources] full precision: weights {size / gb:.1f} GB + {MIN_TRAIN_ROOM / gb:.1f} GB to train fit "
            f"the {free_bytes / gb:.1f} GB free")
        return None
    if can_load_4bit():
        log(f"[resources] 4-bit loading: weights {size / gb:.1f} GB at full precision + {MIN_TRAIN_ROOM / gb:.1f} GB "
            f"to train do not fit the {free_bytes / gb:.1f} GB free (~{size / 4 / gb:.1f} GB at 4 bits)")
        return 4
    log(f"[resources] weights {size / gb:.1f} GB do not fit the {free_bytes / gb:.1f} GB free and 4-bit loading "
        "(bitsandbytes) is not available here")
    return None


def record_load_failure(out_dir: str, why: str) -> bool:
    """Full precision did not leave room to train: the next run loads at 4 bits (if it can). True if recorded."""
    if _LOAD_BITS is not None or not can_load_4bit():
        return False
    import json
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / FALLBACK_FILE).write_text(json.dumps({"bits": 4, "why": why}), encoding="utf-8")
    return True


def refuse_unsafe_gpu_load(base_model: str, device: str) -> None:
    """Never this model on this GPU through PyTorch where the training backends rate PyTorch unsafe (score 0: the
    ROCm preview on Windows with linear-attention layers took the PC down, docs: gpu-crashes). Every caller, not only
    the trainer: on 2026-12-16 a reading-answers fallback loaded the 9B this way in a sleep that trained on Vulkan."""
    if device in ("cpu", "", None):
        return
    from .backends import _experts_suit, detect
    score, why = _experts_suit(detect(), type("C", (), {"base_model": base_model})())
    if score <= 0:
        raise RuntimeError(f"refusing to load {base_model} on the GPU through PyTorch: {why}")


def load_kwargs(device: str, dtype, bits: int | None = None) -> dict:
    """from_pretrained's precision arguments for this device: `bits` (choose_load_bits) or set_load_bits."""
    if (bits or _LOAD_BITS) == 4 and device not in (None, "cpu"):
        import torch
        from transformers import BitsAndBytesConfig
        return {"torch_dtype": torch.bfloat16, "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True)}
    return {"torch_dtype": dtype}


def _load(base_model: str, adapter_dir: str | None, dtype=None):
    """dtype: load in this dtype instead of pick_device()'s (the teacher's own copy, text_dtype())."""
    with _LOAD_LOCK:
        return _load_locked(base_model, adapter_dir, dtype)


def _load_locked(base_model: str, adapter_dir: str | None, dtype=None):
    key = (base_model, adapter_dir) if dtype is None else (base_model, adapter_dir, str(dtype))
    if key in _CACHE:
        return _CACHE[key]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .. import gpu
    from .peft_trainer import pick_device
    gpu.acquire("student")                   # the teacher's server (if any) leaves the GPU first
    device, default_dtype = pick_device()
    refuse_unsafe_gpu_load(base_model, device)
    dtype = dtype or _LOAD_DTYPE or default_dtype
    if cache_limit() == 1:
        # Frees the weights themselves, not just the entry; and with nothing cached it still collects, so a model
        # dropped elsewhere but kept by reference cycles (a finished training, 2026-12-03) is gone before this loads.
        clear_cache()
    while len(_CACHE) >= 2:
        _CACHE.pop(next(iter(_CACHE)))
    tok = AutoTokenizer.from_pretrained(base_model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bits = None
    if device == "cuda":                                # never a model bigger than the card at full precision
        from ..resources import vram_free_for_loading
        bits = choose_load_bits(base_model, vram_free_for_loading(4.0))
    model = AutoModelForCausalLM.from_pretrained(base_model, low_cpu_mem_usage=True, device_map=device,
                                                 **load_kwargs(device, dtype, bits))
    from .experts import is_expert_dir, load_into
    if adapter_dir and is_expert_dir(adapter_dir):      # gated experts (models/experts.py)
        model._expert_ctx = {}
        load_into(model, adapter_dir, model._expert_ctx)
    elif adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir).to(device)
    model.eval()
    _CACHE[key] = (model, tok)
    return _CACHE[key]


_ANSWERS: dict = {"path": None, "known": {}}


def use_answer_cache(path) -> None:
    """Keep every answer HFStudent.answer_many gives in `path` (JSON lines) and give it again, without the model,
    for the same question to the same model: a sleep stopped during its self-test (a game wanted the GPU) picks up
    where it stopped instead of answering everything again (the user, 2026-12-04: every step must be pausable).
    Answers are greedy, so a cached answer is the one the model would give. None turns it off."""
    _ANSWERS["path"], _ANSWERS["known"] = (Path(path) if path else None), {}
    if not path or not Path(path).exists():
        return
    import json
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            k, v = json.loads(line)
            _ANSWERS["known"][k] = v
        except (ValueError, TypeError):
            continue                              # a line cut off by the stop


def _model_identity(base_model: str, adapter_dir: str | None) -> str:
    """The base and the adapter's files as they are now (name, size, time): a retrained adapter is another model."""
    parts = [str(base_model), str(adapter_dir)]
    if adapter_dir and Path(adapter_dir).exists():
        for f in sorted(Path(adapter_dir).rglob("*")):
            if f.is_file():
                st = f.stat()
                parts.append(f"{f.relative_to(adapter_dir)}:{st.st_size}:{st.st_mtime_ns}")
    return "|".join(parts)


def _answer_key(identity: str, mode: bool, max_new: int, prompt: str) -> str:
    import hashlib
    return hashlib.sha256(f"{identity}\x00{mode}\x00{max_new}\x00{prompt}".encode()).hexdigest()[:32]


def _remember_answers(pairs) -> None:
    import json
    path = _ANSWERS["path"]
    if path is None or not pairs:
        return
    with open(path, "a", encoding="utf-8") as f:
        for k, v in pairs:
            _ANSWERS["known"][k] = v
            f.write(json.dumps([k, v]) + "\n")


class HFTeacher:
    """In-process teacher: an HF model (by default the student's own base model, no adapter)
    reading the memory in context and writing training data for the student without it. This is
    context distillation, the design review's answer to a slow big teacher. Same prompts as
    LLMTeacher; only the transport differs."""

    def __new__(cls, model_name: str):
        from .llm import LLMTeacher

        class _T(LLMTeacher):
            def _chat(self, messages, temperature: float = 0.2, max_tokens: int = 1024) -> str:
                import torch
                # Its own copy in the dtype that writes fastest (text_dtype), unless that is the student's own.
                from .peft_trainer import pick_device
                fast = text_dtype()
                model, tok = _load(model_name, None, dtype=None if fast == pick_device()[1] else fast)
                prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)
                enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=max_tokens, do_sample=temperature > 0.3,
                                         temperature=max(temperature, 0.01), top_p=0.95,
                                         pad_token_id=tok.pad_token_id)
                return tok.decode(gen[0, enc.input_ids.shape[1]:], skip_special_tokens=True)

        return _T(url="in-process", model=model_name)


class HFStudent:
    # Lookup routing (SQuAD finding): trained experts make the model worse at READING memory
    # (given the right passage: base 82% vs trained 45%), so when recall found a strong match
    # the base model answers with the experts switched off. None = always use the experts.
    route_threshold: float | None = None

    def __init__(self, base_model: str, max_new_tokens: int = 48, batch_size: int = 16):
        self.base_model = base_model
        self.adapter_dir: str | None = None
        self.max_new_tokens, self.batch_size = max_new_tokens, batch_size
        self._fit: dict = {}          # max_new_tokens -> the batch that fitted after running out of VRAM

    # -------------------------------------------------- checkpoints
    def load_checkpoint(self, path: str) -> None:
        a = Path(path) / "adapter"
        ok = (a / "adapter_config.json").exists() or (a / "experts.json").exists()
        self.adapter_dir = str(a) if ok else None

    def save_checkpoint(self, path: str) -> None:
        dst = Path(path) / "adapter"
        Path(path).mkdir(parents=True, exist_ok=True)
        if self.adapter_dir and Path(self.adapter_dir).resolve() != dst.resolve():
            shutil.copytree(self.adapter_dir, dst, dirs_exist_ok=True)
            self.adapter_dir = str(dst)

    # -------------------------------------------------- inference
    def _prompts(self, items):
        from .peft_trainer import chat_prompt
        _, tok = _load(self.base_model, self.adapter_dir)
        out = []
        for q, context in items:
            out.append(chat_prompt(tok, q, context))   # exactly the training format
        return out

    def answer_many(self, questions, contexts=None, max_new_tokens: int | None = None) -> list[Answer]:
        import torch
        contexts = contexts or [None] * len(questions)
        max_new = max_new_tokens or self.max_new_tokens
        model, tok = _load(self.base_model, self.adapter_dir)
        prompts = self._prompts(list(zip(questions, contexts)))
        ectx = getattr(model, "_expert_ctx", None)
        read = [False] * len(prompts)
        if ectx is not None and self.route_threshold is not None:
            from ..wake.orchestrator import match_strength
            read = [bool(c) and match_strength(q, c) >= self.route_threshold for q, c in zip(questions, contexts)]
        self.last_routed = sum(read)
        texts = [""] * len(prompts)
        t_start = time.time()
        for mode in (False, True):                   # experts on, then off (reading memory)
            idx = [i for i in range(len(prompts)) if read[i] == mode]
            keys = {}
            if _ANSWERS["path"] is not None and idx:
                ident = _model_identity(self.base_model, self.adapter_dir)
                keys = {i: _answer_key(ident, mode, max_new, prompts[i]) for i in idx}
                for i in [i for i in idx if keys[i] in _ANSWERS["known"]]:
                    texts[i] = _ANSWERS["known"][keys[i]]
                idx = [i for i in idx if keys[i] not in _ANSWERS["known"]]
            if ectx is not None:
                ectx["off"] = mode
            try:
                fit = self.__dict__.setdefault("_fit", {})
                j, size = 0, min(self.batch_size, fit.get(max_new, self.batch_size))
                while j < len(idx):
                    part = idx[j:j + size]
                    try:
                        enc = tok([prompts[i] for i in part], return_tensors="pt", padding=True,
                                  add_special_tokens=False).to(model.device)
                        if ectx is not None and not mode:
                            self._route(model, ectx, enc)
                        with torch.no_grad():
                            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                                 pad_token_id=tok.pad_token_id)
                    except torch.OutOfMemoryError:
                        if size == 1:                    # one question does not fit: nothing to shrink
                            raise
                        enc = gen = None
                        torch.cuda.empty_cache()
                        size = max(1, size // 2)         # long prompts (memories in context) need smaller batches
                        # Remembered for the rest of this process: re-learning it by running out of memory on
                        # every call wasted a partial generation each time (9B transfer sleep, 2026-12-04).
                        fit[max_new] = size
                        print(f"[resources] out of VRAM answering {len(part)} questions; batch -> {size} "
                              f"(kept for later calls)", flush=True)
                        continue
                    for i, t in zip(part, tok.batch_decode(gen[:, enc.input_ids.shape[1]:],
                                                           skip_special_tokens=True)):
                        texts[i] = t
                    if keys:
                        _remember_answers([(keys[i], texts[i]) for i in part])
                    j += len(part)
            finally:
                if ectx is not None:
                    ectx["off"], ectx["route"], ectx["scores"] = False, None, None
        print(f"[timing] answered {len(prompts)} questions (up to {max_new} tokens each) in "
              f"{time.time() - t_start:.0f} s", flush=True)
        out = []
        for text, context in zip(texts, contexts):
            text, used = cited_memory(text.strip(), context)
            value = ABSTAIN if "not sure" in text.lower() else normalize(text)
            caveat = bool(used) and any(m.id == used and m.status == "disputed" for m in context or [])
            out.append(Answer(text, value, 1.0, used_memory=used, caveat=caveat))
        return out

    route_stats = (0, 0)      # (questions with an expert on, questions scored); reset by callers

    def _route(self, model, ectx, enc) -> None:
        """Per-question routing (models/experts.py): score the prompt once, then switch each
        expert on only for the questions where its score reaches its saved threshold."""
        import torch
        ectx["route"] = None
        th = ectx.get("thresholds") or []
        if not any(t is not None for t in th):
            return
        ectx["scores"], ectx["pmask"] = {}, enc.attention_mask.float()
        with torch.no_grad():
            model.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask)
        cols = []
        for k, t in enumerate(th):
            if t is None:
                cols.append(torch.ones(enc.input_ids.size(0), device=enc.input_ids.device))
            else:
                cols.append((torch.stack(ectx["scores"][k]).mean(0) >= t).float())
        ectx["scores"] = None
        ectx["route"] = torch.stack(cols, 1)                       # (batch, experts)
        on, n = self.route_stats
        on_now = (ectx["route"][:, [k for k, t in enumerate(th) if t is not None]].amax(1) > 0).sum().item()
        self.route_stats = (on + int(on_now), n + enc.input_ids.size(0))

    def answer(self, question: str, context=None) -> Answer:
        return self.answer_many([question], [context])[0]


_register_release()
