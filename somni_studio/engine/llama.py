"""The waking assistant on llama.cpp (docs/architecture-review-2026-11-24.md, option B).

Somni learns at night in PyTorch; what it learned is a plain adapter (an expert with no router and its gate pinned
open is exactly a LoRA), which llama.cpp loads directly. While awake, one llama-server runs the base model with the
active checkpoint's adapters, for everything: chat, tools, the mind's thoughts. Measured 2026-11-24: 89 tokens/s
writing against 12.8 in PyTorch on this card, 4.3 GB on the card against 8, and on a simulated week the same answers
from the same adapter (recall, two-fact questions, general knowledge, coding; scripts/llama_parity.py).

This module: where llama.cpp is, the base model in its format (converted locally from the Hugging Face snapshot,
once), the active checkpoint's adapters in its format (exported once per checkpoint), and the server process.
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)

PORT = 8091
CONTEXT = 32768                   # tokens, shared by the slots: 16K each. 2026-12-06: 8K a slot was too small for
                                  # an own turn (28 tool schemas ~4K tokens + the goal and its history): the
                                  # prompt filled the slot, every reply was cut off, and free time came back empty
SLOTS = 2                         # chat and the mind, side by side
CACHE_REUSE = 256                 # reuse a cached prompt piece this long (the fixed start of every prompt)
# Flash attention off: on this card's Vulkan driver (RX 6800, RDNA2) it made reading 3-7x slower (measured
# 2026-11-25, llama-bench, 1,500-token prompt: 494 tokens/s on, 1,694 off; with 1,000 tokens already in context
# 204 on, 1,472 off), writing unchanged (95 tokens/s). "auto" turned it on.
FLASH_ATTENTION = "off"
# No copy of old prompts in system memory: with it (the default, 8 GB) each new request waited ~2.8 s while the
# slot's previous prompt was saved before reuse (measured 2026-11-25). Reuse on the card stays (the slot keeps the
# longest common start of the last prompt).
CACHE_RAM_MB = 0
START_TIMEOUT_S = 180


SETTLE_S = 10.0                  # seconds between a server stopping and the next starting (start's comment)
_LAST_STOP = [-1e9]              # when the last server stopped (time.monotonic)

class LlamaUnavailable(RuntimeError):
    """llama.cpp cannot run here (message is shown to the user)."""


class RoutedExperts(LlamaUnavailable):
    """The active checkpoint's experts switch on per question; llama.cpp can only run plain adapters."""


STUDIO_TOOLS = Path(__file__).resolve().parents[2] / "tools"     # where setup.ps1 puts llama.cpp (2026-12-20)


def tools_dir(somni_repo: Path) -> Path:
    """llama.cpp's programs and converter: Studio's own tools/ (setup.ps1), else the Somni checkout's (older setups)."""
    if (STUDIO_TOOLS / "llama.cpp-bin").exists():
        return STUDIO_TOOLS
    return Path(somni_repo) / "tools"


# Graphics built into the processor share system memory, so they can report as much as a real card (here: 16 GB
# for an RX 6800 and 16 GB for the processor's Radeon graphics); they are told apart by name.
INTEGRATED = re.compile(r"\(TM\) Graphics|Radeon Graphics|Vega \d+ Graphics|UHD|Iris|Intel\(R\) (?:HD )?Graphics",
                        re.I)


def list_devices(server: Path) -> list[tuple[str, str, int]]:
    """(id, name, MiB) for each device llama.cpp sees (llama-server --list-devices)."""
    try:
        out = subprocess.run([str(server), "--list-devices"], capture_output=True, text=True, timeout=60,
                             encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return []
    found = re.findall(r"^\s*(\w+\d+):\s*(.+?)\s*\((\d+) MiB", (out.stdout or "") + (out.stderr or ""), re.M)
    return [(i, n, int(m)) for i, n, m in found]


def pick_device(devices: list[tuple[str, str, int]]) -> str:
    """The card to train and judge on: the largest that is not the processor's own graphics; "" if none is known
    (llama.cpp then chooses)."""
    real = [d for d in devices if not INTEGRATED.search(d[1])] or devices
    return max(real, key=lambda d: d[2])[0] if real else ""


def server_exe(somni_repo: Path) -> Path:
    exe = tools_dir(somni_repo) / "llama.cpp-bin" / ("llama-server.exe" if sys.platform == "win32" else "llama-server")
    if not exe.exists():
        raise LlamaUnavailable(f"llama.cpp is not installed ({exe} is missing)")
    return exe


TEMPLATES = Path(__file__).resolve().parent / "templates"


def model_name(model: Path) -> str:
    """The model's name: a Hugging Face cache snapshot (.../models--Qwen--Qwen3-4B-Instruct-2507/snapshots/<hash>)
    gives the repository's name, anything else (a GGUF file, a folder) its own name."""
    parts = Path(model).parts
    return parts[parts.index("snapshots") - 1].split("--")[-1] if "snapshots" in parts else Path(model).name


def tokenizer(model_dir):
    """The model's tokenizer with the chat template Somni serves it with (chat_template_for), so training formats
    turns exactly as llama-server does."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    template = chat_template_for(Path(model_dir))
    if template is not None:
        tok.chat_template = template.read_text(encoding="utf-8")
    return tok


THINK_TOKENS = 1024                  # the most a thought before a tool step may take (SOMNI_THINKING)


def thinking() -> bool:
    """Thinking before each tool step (Qwen3.5's thinking mode), on trial (2026-12-04: the user, "test thinking mode";
    the live model answered "I couldn't finish that" where it needed to reason over several tool results). Set by
    SOMNI_THINKING=1 for the exams that compare it; off otherwise. Checks and plain completions never think."""
    return os.environ.get("SOMNI_THINKING", "").strip().lower() in ("1", "on", "true", "yes")


def chat_template_for(model: Path) -> Path | None:
    """A chat template Somni brings for this model family (templates/<family>.jinja, matched on the file name), or
    None to use the model's own. Qwen3.5's own template refuses a system message after the first and a request with
    no user message, both of which Somni sends (live notes, the mind thinking alone); templates/qwen3.5.jinja is its
    template with those two checks removed, rendering a later system message the way Qwen3's template does."""
    name = model_name(Path(model)).lower()
    for t in sorted(TEMPLATES.glob("*.jinja"), key=lambda p: -len(p.stem)):
        if name.startswith(t.stem.lower()):
            return t
    return None


def _python() -> str:
    return sys.executable


def model_folder(model: Path | str) -> Path:
    """The model's files on disk: a folder as given, or a Hugging Face id ("Qwen/Qwen3.5-9B", what setup.ps1 writes)
    as its snapshot in the Hugging Face cache, downloaded if it is not there yet."""
    if Path(model).exists():
        return Path(model)
    from huggingface_hub import snapshot_download
    repo_id = str(model).replace("\\", "/")
    try:
        return Path(snapshot_download(repo_id, local_files_only=True))
    except Exception:
        log.info("downloading %s from Hugging Face, once", repo_id)
        return Path(snapshot_download(repo_id))


def base_gguf(model_dir: Path, out_dir: Path, somni_repo: Path, outtype: str = "q8_0") -> Path:
    """The base model in llama.cpp's format, converted once from its local snapshot."""
    name = model_name(Path(model_dir))
    out = Path(out_dir) / f"{name}-{outtype.upper()}.gguf"
    if out.exists():
        return out
    model_dir = model_folder(model_dir)
    convert = tools_dir(somni_repo) / "llama.cpp-src" / "convert_hf_to_gguf.py"
    if not convert.exists():
        raise LlamaUnavailable(f"llama.cpp's converter is missing ({convert})")
    out.parent.mkdir(parents=True, exist_ok=True)
    log.info("converting %s to llama.cpp's format (%s), once", model_dir, outtype)
    tmp = out.with_suffix(".partial")
    subprocess.run([_python(), str(convert), str(model_dir), "--outtype", outtype, "--outfile", str(tmp)],
                   check=True, capture_output=True)
    tmp.replace(out)
    return out


def export_peft(expert_dir: Path, out_root: Path, base_id: str) -> list[Path]:
    """One PEFT LoRA folder per expert in `expert_dir` (stacked experts become several adapters, all on). Refuses
    experts with a router or a working gate: those are not plain adapters."""
    import torch
    from safetensors.torch import save_file
    cfg = json.loads((Path(expert_dir) / "experts.json").read_text(encoding="utf-8"))
    if any(t is not None for t in (cfg.get("route") or [])):
        raise RoutedExperts("this checkpoint's experts have routers (they switch on per question); llama.cpp can "
                            "only run plain adapters. Nights trained with expert_route off make plain ones.")
    sd = torch.load(Path(expert_dir) / "experts.pt", map_location="cpu")
    folders = []
    for k in range(cfg["experts"]):
        tensors, scale, rank = {}, None, None
        for name, layer in sd.items():
            if torch.sigmoid(layer["b"][k].float()).min().item() < 0.999:
                raise RoutedExperts(f"expert {k} has a working gate on {name}; it is not a plain adapter")
            a, b = layer["A"][k].float().contiguous(), layer["B"][k].float().contiguous()   # (r, in), (out, r)
            tensors[f"base_model.model.{name}.lora_A.weight"] = a
            tensors[f"base_model.model.{name}.lora_B.weight"] = b
            scale, rank = float(layer["scales"][k]), a.shape[0]
        out = Path(out_root) / f"lora-{k}"
        out.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(out / "adapter_model.safetensors"))
        (out / "adapter_config.json").write_text(json.dumps({
            "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": str(base_id), "r": rank,
            "lora_alpha": scale * rank, "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": False,
            "target_modules": cfg["targets"]}, indent=1), encoding="utf-8")
        folders.append(out)
    return folders


def lora_ggufs(expert_dir: Path | None, model_dir: Path, out_root: Path, somni_repo: Path) -> list[Path]:
    """The active checkpoint's adapters in llama.cpp's format, exported once per checkpoint folder. A night trained
    by the llama.cpp backend (framework models/llamacpp_trainer.py) is already in that format: lora.gguf."""
    if expert_dir is not None and (Path(expert_dir) / "lora.gguf").exists():
        return [Path(expert_dir) / "lora.gguf"]
    if expert_dir is None or not (Path(expert_dir) / "experts.json").exists():
        return []
    stamp = int((Path(expert_dir) / "experts.pt").stat().st_mtime)
    root = Path(out_root) / f"{Path(expert_dir).parent.name}-{Path(expert_dir).name}-{stamp}"
    done = sorted(root.glob("lora-*.gguf"))
    n = json.loads((Path(expert_dir) / "experts.json").read_text(encoding="utf-8"))["experts"]
    if len(done) == n:
        return done
    convert = tools_dir(somni_repo) / "llama.cpp-src" / "convert_lora_to_gguf.py"
    model_dir = model_folder(model_dir)
    out = []
    for folder in export_peft(Path(expert_dir), root, model_dir):
        gguf = folder.with_suffix(".gguf")
        subprocess.run([_python(), str(convert), "--base", str(model_dir), "--outtype", "f16", "--outfile",
                        str(gguf), str(folder)], check=True, capture_output=True)
        out.append(gguf)
    return out


class LlamaServer:
    """One llama-server process for the waking assistant."""

    def __init__(self, exe: Path, model: Path, loras: list[Path], port: int = PORT, log_path: Path | None = None):
        self.exe, self.model, self.loras, self.port = exe, model, list(loras), port
        self.log_path = log_path
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return
            # Give the graphics driver time to release the last server's device before a new one is made: on this
            # AMD card under Windows a start right after a stop has failed with "ErrorDeviceLost" (12-10, 12-14).
            # SETTLE_S is my own number (no published value found); it costs seconds only on a restart.
            wait = SETTLE_S - (time.monotonic() - _LAST_STOP[0])
            if wait > 0:
                time.sleep(wait)
            cmd = [str(self.exe), "-m", str(self.model), "-ngl", "99", "--port", str(self.port), "-c", str(CONTEXT),
                   "-np", str(SLOTS), "--cache-reuse", str(CACHE_REUSE), "--jinja", "--no-webui",
                   "--flash-attn", FLASH_ATTENTION, "--cache-ram", str(CACHE_RAM_MB),
                   # The assistant never thinks out loud (every prompt it builds says enable_thinking=False); a
                   # model that thinks by default (Qwen3-8B) would otherwise spend its answer budget thinking.
                   *(["--reasoning", "on", "--reasoning-format", "deepseek", "--reasoning-budget",
                      str(THINK_TOKENS)] if thinking() else ["--reasoning", "off"])]
            template = chat_template_for(Path(self.model))
            if template is not None:
                cmd += ["--chat-template-file", str(template)]
            for lora in self.loras:                          # a path, or (path, strength)
                if isinstance(lora, tuple) and lora[1] != 1.0:
                    # FNAME:SCALE, split at the first ':', so a Windows drive letter breaks it: a relative path
                    try:
                        name = os.path.relpath(lora[0])
                    except ValueError:                   # another drive: no relative path exists
                        name = str(lora[0])
                    cmd += ["--lora-scaled", f"{name}:{lora[1]}"]
                else:
                    cmd += ["--lora", str(lora[0] if isinstance(lora, tuple) else lora)]
            out = open(self.log_path, "ab") if self.log_path else subprocess.DEVNULL   # noqa: SIM115 - kept open
            flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            self._proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, creationflags=flags)
        deadline = time.monotonic() + START_TIMEOUT_S
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise LlamaUnavailable(f"llama-server stopped at start (exit {self._proc.returncode}); see "
                                       f"{self.log_path or 'its output'}")
            if self.healthy():
                from . import model_profile
                model_profile.forget_server(self.url)    # it may serve another model than last time
                log.info("llama-server ready on %s with %d adapter(s)", self.url, len(self.loras))
                return
            time.sleep(0.5)
        self.stop()
        raise LlamaUnavailable("llama-server did not start in time")

    def set_scales(self, scales: list[float]) -> None:
        """Every loaded adapter's strength when a request does not say (one per adapter, in load order). A request
        can name its own (`lora` in the body: engine/agent.py routing)."""
        body = json.dumps([{"id": i, "scale": float(s)} for i, s in enumerate(scales)]).encode()
        req = urllib.request.Request(  # noqa: S310 - our own server
            self.url + "/lora-adapters", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:   # noqa: S310 - our own server
            r.read()

    def healthy(self) -> bool:
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=2) as r:  # noqa: S310 - our own server
                return json.loads(r.read()).get("status") == "ok"
        except (OSError, ValueError):
            return False

    def stop(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=15)
            _LAST_STOP[0] = time.monotonic()
