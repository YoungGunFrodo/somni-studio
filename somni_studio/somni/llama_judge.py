"""The sleep's self-test, answered the way Somni really runs: llama.cpp, the 8-bit base, the standing adapters and the
night's experts (2026-12-04).

The framework's evaluation (sleepai/sleep/evaluation.py) asks the current checkpoint and the candidate the same
questions through `answer_many`. In PyTorch that is the 4-bit training copy of the base without the standing
adapters, which is not the model Somni answers with (llama.cpp: 8-bit base + standing + night), and on the 9B it
took about 2 hours a night (~20 s for an answer of 192 tokens, HF generation with the DeltaNet layers' slow
fallback). Here one llama-server holds the base, the standing adapters and every expert either side has, and each
question is sent with the scales of the side asking, so both are judged the same way and side by side.

Nothing about what is asked or how it is graded changes: the prompt is the training format (chat_prompt), the
answer is post-processed exactly as HFStudent does, greedy. Off by default (somni.llama_self_test) until
scripts/experiments/judge_parity.py has compared it with the PyTorch answers on the same candidate.
"""
from __future__ import annotations

import json
import logging
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

log = logging.getLogger(__name__)

PORT = 8096
SLOTS = 8
CONTEXT_PER_SLOT = 4096


class JudgeServer:
    """One llama-server for one evaluation: base + standing (always on) + the experts of each side (on per side)."""

    def __init__(self, base_model: str, gguf_dir: Path, repo: Path, standing: list[tuple[Path, float]],
                 log_path: Path | None = None):
        self.base_model, self.gguf_dir, self.repo = str(base_model), Path(gguf_dir), Path(repo)
        self.standing = [(Path(p), float(s)) for p, s in standing if Path(p).exists()]
        self.log_path = log_path
        self.loras: list[Path] = []          # standing first, then each side's experts
        self.sides: dict[str, list[int]] = {}
        self._proc = None
        self._tok = None

    def add_side(self, adapter_dir: str | None) -> str:
        """The experts of one checkpoint folder, exported once (llama.lora_ggufs); returns the side's key."""
        from ..engine import llama
        key = str(adapter_dir)
        if key in self.sides:
            return key
        ggufs = llama.lora_ggufs(Path(adapter_dir) if adapter_dir else None, Path(self.base_model),
                                 self.gguf_dir / "loras", self.repo)   # raises RoutedExperts: not plain adapters
        if not self.loras:
            self.loras = [p for p, _s in self.standing]
        ids = []
        for g in ggufs:
            self.loras.append(Path(g))
            ids.append(len(self.loras) - 1)
        self.sides[key] = ids
        return key

    def scales(self, side: str) -> list[dict]:
        on = set(self.sides.get(side, []))
        out = []
        for i in range(len(self.loras)):
            if i < len(self.standing):
                out.append({"id": i, "scale": self.standing[i][1]})
            else:
                out.append({"id": i, "scale": 1.0 if i in on else 0.0})
        return out

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{PORT}"

    def start(self) -> None:
        import subprocess
        from ..engine import llama
        if self._proc is not None and self._proc.poll() is None:
            return
        try:                                              # the PyTorch copies leave the GPU first
            from sleepai.models import hf
            hf.clear_cache()
        except Exception:  # noqa: BLE001
            pass
        model = llama.base_gguf(Path(self.base_model), self.gguf_dir, self.repo)
        cmd = [str(llama.server_exe(self.repo)), "-m", str(model), "-ngl", "99", "--port", str(PORT),
               "-c", str(SLOTS * CONTEXT_PER_SLOT), "-np", str(SLOTS), "--no-webui", "--reasoning", "off",
               "--lora-init-without-apply"]
        for p in self.loras:
            cmd += ["--lora", str(p)]
        out = open(self.log_path, "w", encoding="utf-8") if self.log_path else subprocess.DEVNULL
        self._proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        t0 = time.time()
        while time.time() - t0 < 600:
            if self._proc.poll() is not None:
                raise RuntimeError(f"the self-test's llama-server stopped at start (exit {self._proc.returncode})")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:  # noqa: S310 - local
                    if r.status == 200:
                        print(f"[self-test] llama-server ready with {len(self.loras)} adapter(s) "
                              f"({time.time() - t0:.0f} s)", flush=True)
                        return
            except Exception:  # noqa: BLE001 - not up yet
                pass
            time.sleep(1)
        self.stop()
        raise RuntimeError("the self-test's llama-server did not start in time")

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(20)
            except Exception:  # noqa: BLE001
                self._proc.kill()
        self._proc = None

    def tokenizer(self):
        if self._tok is None:
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.base_model)
        return self._tok

    def complete(self, prompt: str, side: str, max_new: int) -> str:
        body = json.dumps({"prompt": prompt, "n_predict": max_new, "temperature": 0, "top_k": 1,
                           "cache_prompt": False, "lora": self.scales(side)}).encode()
        req = urllib.request.Request(self.url + "/completion", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:  # noqa: S310 - local
            return json.loads(r.read())["content"]


class LlamaJudge:
    """Stands in for an HFStudent in evaluate(): the same answer_many, answered by the JudgeServer."""

    def __init__(self, student, server: JudgeServer):
        self.student, self.server = student, server
        self.side = server.add_side(getattr(student, "adapter_dir", None))

    def __getattr__(self, name):
        return getattr(self.student, name)

    def answer_many(self, questions, contexts=None, max_new_tokens: int | None = None):
        from sleepai.models.base import ABSTAIN, Answer, normalize
        from sleepai.models.llm import cited_memory
        from sleepai.models.peft_trainer import chat_prompt
        contexts = contexts or [None] * len(questions)
        max_new = max_new_tokens or getattr(self.student, "max_new_tokens", 48)
        self.server.start()
        tok = self.server.tokenizer()
        prompts = [chat_prompt(tok, q, c) for q, c in zip(questions, contexts)]
        t0 = time.time()
        with ThreadPoolExecutor(SLOTS) as pool:
            texts = list(pool.map(lambda p: self.server.complete(p, self.side, max_new), prompts))
        print(f"[timing] llama.cpp answered {len(prompts)} questions (up to {max_new} tokens each) in "
              f"{time.time() - t0:.0f} s", flush=True)
        out = []
        for text, context in zip(texts, contexts):
            text, used = cited_memory(text.strip(), context)
            value = ABSTAIN if "not sure" in text.lower() else normalize(text)
            caveat = bool(used) and any(m.id == used and m.status == "disputed" for m in context or [])
            out.append(Answer(text, value, 1.0, used_memory=used, caveat=caveat))
        return out


def judge_pair(system, current, candidate, settings, home: Path):
    """(current, candidate) answered by one llama-server, and the server (stop it after the evaluation); or the two
    students unchanged when their experts are not plain adapters (routed)."""
    from ..engine import llama
    from ..settings import STUDIO_ROOT
    server = JudgeServer(system.config.base_model, STUDIO_ROOT / "data" / "models" / "gguf",
                         settings.somni.repo_path, settings.somni.standing_paths,
                         log_path=Path(home) / "llama-self-test.log")
    try:
        return LlamaJudge(current, server), LlamaJudge(candidate, server), server
    except llama.RoutedExperts as exc:
        log.warning("self-test in PyTorch: %s", exc)
        return current, candidate, None
