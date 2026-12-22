"""Where the lab's things are."""
from __future__ import annotations

import os
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[2]
SOMNI = Path(os.environ.get("SOMNI_REPO", STUDIO.parent / "sleep-learning-ai")).resolve()   # tools, environment (read only)
FRAMEWORK = STUDIO / "framework"                 # the framework code Studio runs (inside Studio)
PY = sys.executable
TEACH = STUDIO / "data" / "home" / "teach"
PRACTICE = STUDIO / "data" / "sim" / "practice"
LORAS = STUDIO / "data" / "models" / "gguf" / "loras"
API = "http://127.0.0.1:8765/api"
CLAUDE = Path.home() / ".local" / "bin" / ("claude.exe" if os.name == "nt" else "claude")
# The active night's adapter and the standing adapter that measurements compare against.
NIGHT = LORAS / "ckpt-0010-adapter-1795856915" / "lora-0.gguf"
K4 = LORAS / "teach-k4.gguf"
K7 = LORAS / "teach-k7.gguf"


def base(model: str | None = None) -> str:
    """The base model the lab practises, trains and examines (2026-12-10: one place, so another model is plugged in
    by naming it, not by editing scripts): `model` if given, else SOMNI_BASE, else the home's own base_model
    (data/home/config.json). A hub id becomes its local snapshot folder (never downloaded here)."""
    name = model or os.environ.get("SOMNI_BASE", "").strip()
    if not name:
        from ..somni.home import HomePaths, base_model
        name = base_model(HomePaths(STUDIO / "data" / "home"))
    if Path(name).exists():
        return str(Path(name))
    snaps = Path.home() / ".cache" / "huggingface" / "hub" / ("models--" + name.replace("/", "--")) / "snapshots"
    if snaps.exists() and any(snaps.iterdir()):
        return str(sorted(snaps.iterdir())[-1])
    return name


# ---------------------------------------------------------------- this install's trainer (any machine, 2026-12-20)
# The skills step and the lab used to name the trainer and their work folders by this PC's paths (<train-work>);
# they come from the install instead: the Somni home's config.json (the same file the facts trainer reads), else
# the trainer the setup script puts in tools/vulkan-trainer/bin. Environment variables override for experiments.
EXE = ".exe" if os.name == "nt" else ""
BUNDLED_TRAINER = STUDIO / "tools" / "vulkan-trainer" / "bin"


def home() -> Path:
    return Path(os.environ.get("SOMNI_HOME", STUDIO / "data" / "home")).resolve()


def home_config(at: Path | None = None) -> dict:
    import json
    try:
        return json.loads(((at or home()) / "config.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}


def trainer_exe(at: Path | None = None) -> Path:
    """llama-finetune-lora: SOMNI_TRAINER, else the home's llamacpp_trainer, else the bundled one."""
    named = os.environ.get("SOMNI_TRAINER") or home_config(at).get("llamacpp_trainer", "")
    return Path(named) if named else BUNDLED_TRAINER / f"llama-finetune-lora{EXE}"


def trainer_tool(name: str, at: Path | None = None) -> Path:
    """Another program built with the trainer (llama-somni-logprob), next to it."""
    return trainer_exe(at).parent / f"{name}{EXE}"


def trainer_device(at: Path | None = None) -> str:
    """The GPU the trainer uses (llama.cpp -dev, e.g. Vulkan0); empty lets llama.cpp choose."""
    return os.environ.get("SOMNI_DEVICE") or home_config(at).get("llamacpp_device", "") or ""


def work_dir(name: str, at: Path | None = None) -> Path:
    """Scratch space for training runs: SOMNI_WORK/<name>, else <home>/train-work/<name> (the home is where the
    user chose to keep Somni's large files)."""
    root = os.environ.get("SOMNI_WORK")
    return Path(root) / name if root else (at or home()) / "train-work" / name

