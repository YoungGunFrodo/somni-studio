"""The engine worker: one thread that owns the provider and runs every model call in order."""
from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..events import EventBus, EventType
from ..settings import StudioSettings
from .types import Emitter, Provider

if TYPE_CHECKING:
    from ..speech.service import SpeechService

log = logging.getLogger(__name__)

MAX_PENDING = 4                 # questions waiting at once; more is refused (HTTP 429)
MAX_QUESTION_CHARS = 4000


class EngineState(str, Enum):
    UNLOADED = "unloaded"
    LOADING = "loading"
    READY = "ready"
    BUSY = "busy"
    ERROR = "error"


class EngineBusy(RuntimeError):
    """Too many questions are already waiting."""


ProviderFactory = Callable[[StudioSettings], Provider]


class SpeakingEmitter(Emitter):
    """Also feeds generated text to text-to-speech, so sentences are spoken while the model writes."""

    def __init__(self, bus: EventBus, request_id: str, session) -> None:
        super().__init__(bus, request_id)
        self._session = session

    def __call__(self, kind: EventType, **payload: Any) -> None:
        super().__call__(kind, **payload)
        try:
            if kind is EventType.TOKEN:
                self._session.feed(payload.get("text", ""), bool(payload.get("replace")))
            elif kind is EventType.TOOL_CALL:
                # The answer has to wait for a tool: say so, unless something was said already.
                from ..tools.catalog import BY_NAME
                tool = BY_NAME.get(str(payload.get("name", "")))
                self._session.acknowledge(bool(tool and tool.acts))
        except Exception:
            log.exception("speech feed failed")


def _provider_key(s: StudioSettings) -> tuple:
    """Settings that require a different provider (everything else applies without a reload)."""
    return (s.provider, s.somni)


class GraphicsCardTaken(RuntimeError):
    """Something else has the graphics card (a sleep learning, a game); the model is not loaded onto it."""


class EngineWorker:
    _held = False                      # see __init__ (held)
    _hold_file: Path | None = None

    def __init__(self, bus: EventBus, settings: StudioSettings, factory: ProviderFactory,
                 speech: SpeechService | None = None, tool_env=None, hold_file: Path | None = None) -> None:
        # Who else has the graphics card right now, in words ("" when it is free). Every load asks, whoever
        # wants the model: a question, a scheduled job, the mind, the GPU guard bringing things back after a
        # game (2026-11-26: after a game the model was loaded beside a running sleep, its evaluation ran out of
        # graphics memory and fell back to the CPU for an hour).
        self.gpu_taken: Callable[[], str] = lambda: ""
        self._bus = bus
        self._speech = speech
        self._tool_env = tool_env
        self._settings = settings
        self._factory = factory
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="somni-engine")
        self._lock = threading.Lock()
        self._provider: Provider | None = None
        self._state = EngineState.UNLOADED
        self._detail = ""
        self._pending = 0
        self._thoughts = 0
        # Unloaded on purpose (the user, or a training run asking for the card): only a question or an explicit
        # load brings the model back, never a thought, the GPU guard or the end of a sleep (2026-11-26: an
        # unload before practice training was undone within minutes by the mind's next thought, and the
        # model held 6.9 GB of the card all through the training). The hold is kept in hold_file, so a restart of
        # Studio keeps it (2026-12-02: a restart during a training run forgot it, the next thought loaded the
        # model, and the training paused with the PC short of memory).
        self._hold_file = hold_file
        self._held = bool(hold_file is not None and hold_file.exists())

    @property
    def held(self) -> bool:
        return self._held

    @held.setter
    def held(self, value: bool) -> None:
        self._held = bool(value)
        if self._hold_file is None:
            return
        try:
            if self._held:
                self._hold_file.write_text("held: unloaded on purpose (engine/worker.py)", encoding="utf-8")
            else:
                self._hold_file.unlink(missing_ok=True)
        except OSError:
            log.warning("could not keep the engine's hold in %s", self._hold_file)

    # ------------------------------------------------------------ status
    def status(self) -> dict:
        with self._lock:
            info = self._provider.describe() if self._provider is not None else {}
            return {"state": self._state.value, "detail": self._detail, "pending": self._pending, "held": self.held,
                    "provider": self._settings.provider.kind, "read_only": self._settings.somni.read_only,
                    **{k: v for k, v in info.items() if k not in ("provider", "read_only")}}

    def _set(self, state: EngineState, detail: str = "") -> None:
        with self._lock:
            self._state, self._detail = state, detail
        self._bus.publish(EventType.ENGINE_STATUS, **self.status())

    # ------------------------------------------------------------ provider lifecycle (worker thread)
    def _ensure_loaded(self) -> Provider:
        if self._provider is not None:
            return self._provider
        taken = self.gpu_taken()
        if taken:
            raise GraphicsCardTaken(f"not loading the model: {taken}")
        self._set(EngineState.LOADING, f"loading {self._settings.provider.kind} provider")
        started = time.monotonic()
        provider = self._factory(self._settings)
        if hasattr(provider, "tool_env"):
            provider.tool_env = self._tool_env
        try:
            provider.load()
        except Exception as exc:
            try:
                provider.close()
            finally:
                self._set(EngineState.ERROR, f"{type(exc).__name__}: {exc}")
            raise
        # Checked again once loaded: a sleep (or a game) that took the card while the model was loading would
        # otherwise find it there (2026-12-16: a load already under way when Sleep was clicked finished 10 s
        # into the sleep and held 9 GB of the card; the trainer then ran out of memory and the sleep failed).
        taken = self.gpu_taken()
        if taken:
            provider.close()
            self._set(EngineState.UNLOADED, f"let go of the card: {taken}")
            raise GraphicsCardTaken(f"unloaded the model again: {taken}")
        with self._lock:
            self._provider = provider
        self._set(EngineState.READY, f"loaded in {time.monotonic() - started:.1f}s")
        return provider

    def _close(self) -> None:
        with self._lock:
            provider, self._provider = self._provider, None
        if provider is not None:
            try:
                provider.close()
            except Exception:
                log.exception("closing the provider failed")
        self._set(EngineState.UNLOADED)

    def _run_load(self) -> None:
        try:
            self._ensure_loaded()
        except GraphicsCardTaken as exc:
            log.info("%s", exc)
        except Exception:
            log.exception("loading the provider failed")

    def _run_ask(self, request_id: str, question: str, scheduled: str | None = None, on_done=None,
                 history: list[dict] | None = None) -> None:
        from .. import jobs
        session = self._speech.session(request_id) if self._speech is not None else None
        emit = SpeakingEmitter(self._bus, request_id, session) if session else Emitter(self._bus, request_id)
        try:
            self.held = False                              # someone wants Somni
            provider = self._ensure_loaded()
            self._set(EngineState.BUSY, "answering")
            emit(EventType.CHAT_START, question=question, scheduled=scheduled)
            started = time.monotonic()
            jobs._running.name = scheduled
            try:
                outcome = provider.ask(question, emit, history) if history is not None else \
                    provider.ask(question, emit)
            finally:
                jobs._running.name = None
            emit(EventType.CHAT_DONE, text=outcome.text, used_node=outcome.used_node, caveat=outcome.caveat,
                 episode_id=outcome.episode_id, recall=[r.to_wire() for r in outcome.recall], tools=outcome.tools,
                 elapsed_ms=round((time.monotonic() - started) * 1000), spoken=session is not None)
            if session is not None:
                session.finish(outcome.text)
            if on_done is not None:
                try:
                    on_done(outcome.text)
                except Exception:                      # delivering must not fail the answer
                    log.exception("delivering a scheduled answer failed")
            self._set(EngineState.READY)
        except Exception as exc:
            from .gpu_memory import OutOfGraphicsMemory
            log.exception("answering failed")
            emit(EventType.CHAT_ERROR, message=str(exc) if isinstance(exc, (OutOfGraphicsMemory, GraphicsCardTaken))
                 else f"{type(exc).__name__}: {exc}")
            with self._lock:
                failed_to_load = self._provider is None
            if not failed_to_load:
                self._set(EngineState.READY, "last question failed")
        finally:
            with self._lock:
                self._pending -= 1

    def _run_step(self, messages: list[dict], tools: list[dict], max_new: int, should_stop):
        """One step of the mind's own turn (mind/own_turn.py): the model's reply with native tool calls, the same
        form as an answer to the user. One step at a time, so a question waits at most one step. None if a
        question arrived first, the model is away, or the card is taken."""
        return self._run_think(messages, max_new, should_stop, tools=tools)

    def _run_think(self, messages: list[dict], max_new: int, should_stop, tools: list[dict] | None = None):
        """One of the mind's thoughts (mind/loop.py): plain text from the loaded model, never an episode,
        no recall, no tools, nothing streamed (mind review A2). None if a question arrived first."""
        stop = lambda: self.busy or bool(should_stop and should_stop())  # noqa: E731
        if stop() or (self.held and self._provider is None):
            return None                                # unloaded on purpose: a thought waits
        try:
            provider = self._ensure_loaded()
        except GraphicsCardTaken:
            return None                                # no thought while something else has the card
        if stop():
            return None
        think_backend = getattr(provider, "_think_backend", None)   # llama.cpp: the mind thinks on the base model
        backend = think_backend() if think_backend else provider._tool_backend()
        self._set(EngineState.BUSY, "thinking")
        # The brain view shows the model at work while it thinks, as it does for an answer: the same activity
        # and routing events (telemetry), framed by mind.thinking start/end. The text itself is not streamed.
        self._thoughts += 1
        emit = Emitter(self._bus, f"mind-{self._thoughts}")
        emit(EventType.MIND_THINKING, state="start")
        try:
            provider._before_answer(emit)
        except Exception:
            log.exception("could not watch the model while it thinks")
        try:
            if tools is not None:
                if hasattr(backend, "max_new_tokens"):
                    backend.max_new_tokens = max(backend.max_new_tokens, max_new)
                text = backend.step(messages, tools, first=False)
            else:
                text = backend.complete(messages, max_new, should_stop=stop)
        finally:
            try:
                provider._after_answer()
            except Exception:
                log.exception("could not stop watching the model")
            emit(EventType.MIND_THINKING, state="end")
            self._set(EngineState.READY)
        return None if stop() else text

    # ------------------------------------------------------------ public API (any thread)
    def step(self, messages: list[dict], tools: list[dict], max_new: int, should_stop=None) -> Future:
        """One tool-calling step of the mind's own turn, behind any question already waiting."""
        return self._pool.submit(self._run_step, messages, tools, max_new, should_stop)

    def think(self, messages: list[dict], max_new: int, should_stop=None) -> Future:
        """Run a thought on the engine thread, behind any question already waiting. It ends early (None)
        when a question arrives, so the user never waits long for the mind."""
        return self._pool.submit(self._run_think, messages, max_new, should_stop)

    def load(self) -> Future:
        self.held = False
        return self._pool.submit(self._run_load)

    def unload(self, hold: bool = False) -> Future:
        """`hold`: unloaded on purpose, so it stays unloaded until a question or load() (see `held`)."""
        if hold:
            self.held = True
        return self._pool.submit(self._close)

    def bring_back(self) -> Future | None:
        """Load again after something that only borrowed the card (a game, a sleep), unless it was unloaded on
        purpose."""
        return None if self.held else self.load()

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._pending > 0

    def ask(self, question: str, scheduled: str | None = None, on_done=None,
            history: list[dict] | None = None) -> str:
        """Answer a question (`scheduled`: the name of the job asking, shown in the chat; `on_done`
        gets the answer's text; `history`: the conversation it belongs to, if not the current one)."""
        question = question.strip()
        if not question:
            raise ValueError("the question is empty")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"the question is longer than {MAX_QUESTION_CHARS} characters")
        with self._lock:
            if self._pending >= MAX_PENDING:
                raise EngineBusy(f"{self._pending} questions are already waiting")
            self._pending += 1
        request_id = uuid.uuid4().hex[:12]
        self._pool.submit(self._run_ask, request_id, question, scheduled, on_done, history)
        return request_id

    def reconfigure(self, settings: StudioSettings) -> Future | None:
        """Apply new settings. The loaded provider is closed only if it depends on what changed;
        the next question loads the new one."""
        old = self._settings
        self._settings = settings
        if _provider_key(old) != _provider_key(settings):
            return self._pool.submit(self._close)
        return None

    def shutdown(self) -> None:
        self._pool.submit(self._close)
        self._pool.shutdown(wait=True, cancel_futures=True)
