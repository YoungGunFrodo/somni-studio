"""Training backends: the sleep trains with whatever this machine can train safely (2026-12-12).

A sleep must run on anyone's computer. Each way of training the weights is a backend: what it needs to run here
(`available`), how well it suits this machine and this model (`suits`, 0 = not at all, higher = better), and how to
build its trainer and the student the sleep evaluates with (`build`). With `trainer: "auto"` (the default for real
models) the sleep takes the available backend that suits best, and the dream report says which and why. A named
trainer ("experts", "peft", "llamacpp") is used as asked.

Built in:
  experts   PyTorch, a new LoRA expert each night (models/experts.py). Best where PyTorch's GPU support is solid:
            NVIDIA with CUDA, AMD with ROCm on Linux. On Windows, AMD's ROCm builds are previews; training a model
            with linear-attention (DeltaNet) layers on an RDNA2 card took the PC down repeatedly (2026-12-03..11),
            so that combination is not suited.
  llamacpp  llama.cpp's LoRA trainer over Vulkan (models/llamacpp_trainer.py): any GPU with a Vulkan driver (AMD,
            Intel, NVIDIA), on the model's own GGUF file, evaluated through llama-server the way the model runs.
  peft      the original single-adapter PyTorch trainer; only when named.

To add one (a new trainer, other hardware): write a TrainingBackend and call register(); `suits` sees the
Hardware below and the Config, so it can prefer itself exactly where it is the better choice.
"""
from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


@dataclass
class Hardware:
    os: str                                  # "Windows", "Linux", "Darwin"
    gpus: list[str] = field(default_factory=list)   # display adapter names
    torch_gpu: str = ""                      # "cuda" (NVIDIA), "rocm" (AMD), "" (none, or torch not installed)
    torch_arch: str = ""                     # e.g. "gfx1030" for ROCm, "sm_86" for CUDA

    @property
    def vendor(self) -> str:
        names = " ".join(self.gpus).lower()
        for v, words in (("nvidia", ("nvidia", "geforce", "rtx", "quadro", "tesla")),
                         ("amd", ("amd", "radeon")), ("intel", ("intel arc", "intel(r) arc"))):
            if any(w in names for w in words):
                return v
        return ""

    def describe(self) -> str:
        return (f"{self.os}; GPU {', '.join(self.gpus) or 'none found'}; PyTorch GPU "
                f"{self.torch_gpu or 'none'}{' ' + self.torch_arch if self.torch_arch else ''}")


def detect() -> Hardware:
    """What this machine has. Never raises: what cannot be read is left empty."""
    hw = Hardware(os=platform.system())
    try:
        if hw.os == "Windows":
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_VideoController).Name"],
                                 capture_output=True, text=True, timeout=30).stdout
        else:
            out = subprocess.run(["sh", "-c", "lspci 2>/dev/null | grep -i -E 'vga|3d|display' | cut -d: -f3"],
                                 capture_output=True, text=True, timeout=30).stdout
        hw.gpus = [x.strip() for x in out.splitlines() if x.strip()]
    except Exception:                        # noqa: BLE001 - no GPU list
        pass
    try:
        import torch
        if torch.cuda.is_available():
            hip = getattr(torch.version, "hip", None)
            hw.torch_gpu = "rocm" if hip else "cuda"
            props = torch.cuda.get_device_properties(0)
            hw.torch_arch = str(getattr(props, "gcnArchName", "") or "").split(":")[0] or \
                (f"sm_{props.major}{props.minor}" if not hip else "")
    except Exception:                        # noqa: BLE001 - no torch, or no GPU for it
        pass
    return hw


def linear_attention(base_model: str) -> bool:
    """Whether the model has linear-attention (DeltaNet) layers: their training falls back to slow reference code
    where the fused kernels do not exist (AMD on Windows)."""
    try:
        from huggingface_hub import hf_hub_download
        p = Path(base_model) / "config.json"
        cfg = json.loads((p if p.exists() else Path(hf_hub_download(base_model, "config.json"))).read_text(
            encoding="utf-8"))
    except Exception:                        # noqa: BLE001 - unknown: assume plain attention
        return False
    text = json.dumps(cfg).lower()
    return "linear_attention" in text or "gated_delta" in text or "deltanet" in text


def weights_gb(base_model: str) -> float | None:
    """The model's weight files in GB (local snapshot, else the Hugging Face index), or None if unknown."""
    try:
        local = Path(base_model)
        if local.is_dir():
            files = list(local.glob("*.safetensors")) or list(local.glob("*.bin"))
            if files:
                return sum(f.stat().st_size for f in files) / 1e9
        from huggingface_hub import hf_hub_download
        index = json.loads(Path(hf_hub_download(base_model, "model.safetensors.index.json")).read_text(
            encoding="utf-8"))
        return float(index["metadata"]["total_size"]) / 1e9
    except Exception:                        # noqa: BLE001 - one file, or offline: unknown
        return None


# Training on the processor is for small models only (the framework's own self-test models). A real model needs its
# weights plus gradients, optimizer state and activations in RAM: a 9B (18 GB of weights) would take 40+ GB and
# days, and filling the RAM can take the whole PC down. My own line: 2 GB of weights (about 1B parameters).
CPU_TRAIN_MAX_GB = 2.0


@dataclass
class TrainingBackend:
    name: str
    available: Callable[["object"], tuple[bool, str]]           # (config) -> (can run here, why not)
    suits: Callable[[Hardware, "object"], tuple[int, str]]       # (hardware, config) -> (score, why)
    build: Callable[["object"], tuple[object, Callable]]         # (config) -> (trainer, student factory)


REGISTRY: dict[str, TrainingBackend] = {}


def register(backend: TrainingBackend) -> None:
    REGISTRY[backend.name] = backend


def choose(config, hw: Hardware | None = None) -> tuple[TrainingBackend, str]:
    """The backend this sleep trains with, and why (for the dream report)."""
    if config.trainer not in ("auto", "", None):
        b = REGISTRY.get(config.trainer)
        if b is None:
            raise ValueError(f"unknown trainer {config.trainer!r} (known: {', '.join(REGISTRY)}, auto)")
        return b, f"{b.name}: named in the config"
    hw = hw or detect()
    ranked = []
    for b in REGISTRY.values():
        ok, why_not = b.available(config)
        score, why = b.suits(hw, config) if ok else (0, why_not)
        ranked.append((score, b, why))
    ranked.sort(key=lambda x: -x[0])
    lines = "; ".join(f"{b.name} {s} ({w})" for s, b, w in ranked)
    if not ranked or ranked[0][0] <= 0:
        raise RuntimeError(f"no way to train on this machine ({hw.describe()}): {lines}")
    best = ranked[0][1]
    return best, f"{best.name} on {hw.describe()}. Considered: {lines}"


# ---------------------------------------------------------------- the built-in backends

def _torch_available(config) -> tuple[bool, str]:
    try:
        import peft  # noqa: F401
        import torch  # noqa: F401
        return True, ""
    except ImportError as exc:
        return False, f"PyTorch/PEFT not installed ({exc.name})"


def _experts_suit(hw: Hardware, config) -> tuple[int, str]:
    if hw.torch_gpu == "cuda":
        return 100, "NVIDIA with CUDA"
    if hw.torch_gpu == "rocm" and hw.os == "Linux":
        return 90, "AMD with ROCm on Linux"
    if hw.torch_gpu == "rocm":
        if linear_attention(config.base_model) and hw.torch_arch.startswith("gfx103"):
            return 0, (f"ROCm preview on {hw.os}, {hw.torch_arch}, a model with linear-attention layers: "
                       "training took the PC down (docs: gpu-crashes)")
        return 30, f"ROCm preview on {hw.os}"
    size = weights_gb(config.base_model)
    if size is not None and size > CPU_TRAIN_MAX_GB:
        return 0, (f"no GPU for PyTorch, and a {size:.0f} GB model is too big to train on the processor "
                   "(install Somni's llama.cpp trainer: setup.ps1)")
    return 5, "no GPU for PyTorch: the processor (slow)"


def _build_experts(config):
    from .experts import ExpertTrainer
    from .hf import HFStudent
    trainer = ExpertTrainer(config.base_model, str(config.home_path / "adapters"),
                            gated=config.expert_gate, route=config.expert_route)
    trainer.kl_anchor = float(getattr(config.sleep, "kl_anchor", 0.0) or 0.0)
    if not config.expert_gate and not config.expert_route:
        # An always-on adapter (no gate or router keeps general questions away from it): the recipe that kept
        # general, reasoning and reading unchanged on the llama.cpp backend (LlamaCppTrainer, 2026-12-19), where
        # lr 2e-4 in 4-example steps, this trainer's defaults, broke reasoning 0.85 -> 0.2 and coding 1.0 -> 0.0.
        from .llamacpp_trainer import LlamaCppTrainer
        trainer.lr = 1e-4
        trainer.schedule = LlamaCppTrainer.SCHEDULE
    return trainer, lambda: HFStudent(config.base_model)


def _build_peft(config):
    from .hf import HFStudent
    from .peft_trainer import PeftTrainer
    return PeftTrainer(config.base_model, str(config.home_path / "adapters")), lambda: HFStudent(config.base_model)


def _llamacpp_available(config) -> tuple[bool, str]:
    missing = [k for k in ("llamacpp_trainer", "llamacpp_server", "gguf_model")
               if not getattr(config, k, "") or not Path(getattr(config, k)).exists()]
    return (False, "not set up (" + ", ".join(missing) + ")") if missing else (True, "")


def _llamacpp_suit(hw: Hardware, config) -> tuple[int, str]:
    if not hw.gpus:
        return 0, "no GPU"
    if hw.vendor == "nvidia":
        return 60, "Vulkan on NVIDIA (PyTorch with CUDA is better when installed)"
    return 95, f"Vulkan on {hw.vendor or 'this GPU'}"


def _build_llamacpp(config):
    from .llamacpp_student import LlamaCppStudent
    from .llamacpp_trainer import LlamaCppTrainer
    trainer = LlamaCppTrainer(config)
    return trainer, lambda: LlamaCppStudent(config)


register(TrainingBackend("experts", _torch_available, _experts_suit, _build_experts))
register(TrainingBackend("llamacpp", _llamacpp_available, _llamacpp_suit, _build_llamacpp))
register(TrainingBackend("peft", _torch_available, lambda hw, c: (0, "only when named"), _build_peft))
