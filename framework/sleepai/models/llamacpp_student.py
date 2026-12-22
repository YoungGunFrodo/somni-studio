"""The student of the "llamacpp" training backend (models/backends.py): answers through llama-server, on the model's
own GGUF file with the checkpoint's GGUF LoRA (<checkpoint>/adapter/lora.gguf), the way the model runs at wake.

Same interface and same answers as HFStudent: the one prompt format (peft_trainer.chat_prompt), greedy, the answer
post-processed the same way (cited memory, "not sure" as abstain). The server starts when first asked, restarts when
the adapter changes, and gives up the GPU when anything else takes it (gpu.py turn-taking).
"""
from __future__ import annotations

import json
import shutil
import socket
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SLOTS = 4
CONTEXT_PER_SLOT = 4096


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]



DEVICE_LOST_RETRIES = 2
DEVICE_LOST_WAIT_S = 60


class DeviceLost(RuntimeError):
    """The server could not make its Vulkan device (VK_ERROR_DEVICE_LOST)."""

class LlamaCppStudent:
    def __init__(self, config, max_new_tokens: int = 48):
        self.config = config
        self.base_model = config.base_model
        self.max_new_tokens = max_new_tokens
        self.adapter_dir: str | None = None
        self._proc = None
        self._served: str | None = "-"               # the adapter the running server has ("-": none running)
        self._port = 0
        self._tok = None
        from .. import gpu
        self._gpu_name = f"llamacpp-student-{id(self)}"
        gpu.register(self._gpu_name, self.stop)

    # ---------------------------------------------------------------- checkpoints
    @staticmethod
    def carries(path: str) -> bool:
        """Whether this student can load what a checkpoint learned (a llama.cpp adapter)."""
        return (Path(path) / "adapter" / "lora.gguf").exists()

    def load_checkpoint(self, path: str) -> None:
        a = Path(path) / "adapter"
        self.adapter_dir = str(a) if (a / "lora.gguf").exists() else None

    def save_checkpoint(self, path: str) -> None:
        dst = Path(path) / "adapter"
        if self.adapter_dir and Path(self.adapter_dir).resolve() != dst.resolve():
            shutil.copytree(self.adapter_dir, dst, dirs_exist_ok=True)
            self.adapter_dir = str(dst)

    # ---------------------------------------------------------------- the server
    def _start(self) -> None:
        from .. import gpu
        gpu.acquire(self._gpu_name)
        if self._proc is not None and self._proc.poll() is None and self._served == self.adapter_dir:
            return
        # Vulkan reports a lost device when the driver had a moment it could not
        # serve (seen on sleep 14: the card was healthy, the next start failed in
        # createDevice). The Vulkan answer to VK_ERROR_DEVICE_LOST is to make a new
        # device, which here is a new server after a pause. Other failures raise.
        for attempt in range(DEVICE_LOST_RETRIES + 1):
            try:
                return self._start_once()
            except DeviceLost:
                if attempt == DEVICE_LOST_RETRIES:
                    raise
                time.sleep(DEVICE_LOST_WAIT_S)

    def _start_once(self) -> None:
        self.stop()
        self._port = free_port()
        lora = Path(self.adapter_dir) / "lora.gguf" if self.adapter_dir else None
        device = getattr(self.config, "llamacpp_device", "") or ""
        cmd = [str(self.config.llamacpp_server), "-m", str(self.config.gguf_model), "--port", str(self._port),
               "-ngl", "999", "-c", str(SLOTS * CONTEXT_PER_SLOT), "--parallel", str(SLOTS), "--no-webui",
               *(["-dev", device] if device else []), *(["--lora", str(lora)] if lora else [])]
        log = Path(self.config.home_path) / "llamacpp-student.log"
        start_at = log.stat().st_size if log.exists() else 0
        self._proc = subprocess.Popen(cmd, stdout=open(log, "a", encoding="utf-8"), stderr=subprocess.STDOUT)
        deadline = time.time() + 600
        while time.time() < deadline:
            if self._proc.poll() is not None:
                with open(log, "rb") as f:
                    f.seek(start_at)
                    said = f.read().decode("utf-8", "replace")
                if "DeviceLost" in said or "device lost" in said.lower():
                    raise DeviceLost(f"the graphics card was lost while llama-server started; see {log}")
                raise RuntimeError(f"llama-server stopped while starting; see {log}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self._port}/health", timeout=5) as r:  # noqa: S310
                    if r.status == 200:
                        self._served = self.adapter_dir
                        return
            except OSError:
                pass
            time.sleep(2)
        self.stop()
        raise RuntimeError("llama-server did not start within 10 minutes")

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc, self._served = None, "-"

    def _complete(self, prompt: str, max_new: int) -> str:
        body = json.dumps({"prompt": prompt, "n_predict": max_new, "temperature": 0, "top_k": 1,
                           "cache_prompt": False}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self._port}/completion", body,
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:  # noqa: S310 - local
            return json.loads(r.read())["content"]

    def tokenizer(self):
        if self._tok is None:
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.base_model)
        return self._tok

    # ---------------------------------------------------------------- answers
    def answer_many(self, questions, contexts=None, max_new_tokens: int | None = None):
        from .base import ABSTAIN, Answer, normalize
        from .llm import cited_memory
        from .peft_trainer import chat_prompt
        contexts = contexts or [None] * len(questions)
        max_new = max_new_tokens or self.max_new_tokens
        self._start()
        tok = self.tokenizer()
        prompts = [chat_prompt(tok, q, c) for q, c in zip(questions, contexts)]
        with ThreadPoolExecutor(SLOTS) as pool:
            texts = list(pool.map(lambda p: self._complete(p, max_new), prompts))
        out = []
        for text, context in zip(texts, contexts):
            text, used = cited_memory(text.strip(), context)
            value = ABSTAIN if "not sure" in text.lower() else normalize(text)
            caveat = bool(used) and any(m.id == used and m.status == "disputed" for m in context or [])
            out.append(Answer(text, value, 1.0, used_memory=used, caveat=caveat))
        return out

    def answer(self, question: str, context=None):
        return self.answer_many([question], [context])[0]

    def __del__(self):
        try:
            self.stop()
        except Exception:                            # noqa: BLE001 - shutting down
            pass
