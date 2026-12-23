"""The FastAPI application: REST for state and commands (api/routes/), one WebSocket for live
events, and the static UI. Commands are REST because they have answers and errors; everything that
streams is an event.
"""
from __future__ import annotations

import os

import asyncio
import base64
import hashlib
import logging
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from ..devices.hub import DeviceHub
from ..engine.providers import ToolEnvironment, make_provider
from ..engine.worker import EngineWorker
from ..events import EventBus, EventType
from ..gpu_guard import GpuGuard, GuardHooks
from ..graph.service import GraphService
from ..integrations.service import ConnectionsService, ConnectionStore
from ..jobs import JobBook, JobRunner
from ..news_taste import NewsTaste
from ..settings import DATA_DIR, STUDIO_ROOT, SettingsError, StudioSettings
from ..somni.bootstrap import init_home
from ..somni.home import HomePaths
from ..somni.howto import ensure_howto
from ..somni.identity import ensure_identity, note_connection
from ..somni.runtime import SomniNotFound, ensure_sleepai
from ..somni.sleep_runner import SleepRunner
from ..speech.listen import Transcriber
from ..speech.service import SpeechService
from .routes import ROUTERS
from .state import Studio

log = logging.getLogger(__name__)

WEB_ROOT = STUDIO_ROOT / "web"


# ---------------------------------------------------------------- security helpers
def _import_map_hash() -> str:
    """CSP hash of the inline import map in index.html (the only inline script)."""
    html = (WEB_ROOT / "index.html").read_text(encoding="utf-8")
    m = re.search(r'<script type="importmap">(.*?)</script>', html, re.S)
    if not m:
        return ""
    return "'sha256-" + base64.b64encode(hashlib.sha256(m.group(1).encode("utf-8")).digest()).decode() + "'"


def _csp() -> str:
    return "; ".join([
        "default-src 'self'",
        f"script-src 'self' {_import_map_hash()}".strip(),
        "style-src 'self'",
        "img-src 'self' data: blob:",
        "media-src 'self' blob:",
        "connect-src 'self'",
        "object-src 'none'",
        "base-uri 'none'",
        "frame-ancestors 'none'",
    ])


def _same_origin(origin: str | None, host_header: str | None) -> bool:
    """Browsers always send Origin on WebSocket upgrades; a page on another site must not be able
    to listen in on (or drive) the studio."""
    if not origin:
        return True
    return urlparse(origin).netloc == (host_header or "")


def prepare_home(settings: StudioSettings) -> str | None:
    """Create the assistant's blank home on first run. Returns a problem to report, or None."""
    try:
        ensure_sleepai(settings.somni.framework_path)
    except SomniNotFound as exc:
        return str(exc)
    paths = HomePaths(settings.somni.home_path)
    if settings.somni.read_only:
        return None
    if init_home(paths):
        log.info("created a new, empty Somni home at %s", paths.home)
    from ..engine import failures
    failures.install(paths.home)                       # Studio's own failures, where Somni can look (failures.py)
    if paths.config.exists() and ensure_identity(paths):
        log.info("added the assistant's core identity memories")
    if paths.config.exists() and ensure_howto(paths):
        log.info("added the assistant's know-how memories")
    return None


def _gpu_hooks(studio: Studio) -> GuardHooks:
    from .routes.sleep import begin_sleep

    async def unload() -> None:
        await asyncio.wrap_future(studio.engine.unload())

    async def stop_sleep(reason: str) -> None:
        await asyncio.to_thread(studio.sleep.stop, reason)

    return GuardHooks(
        model_loaded=lambda: studio.engine.status()["state"] in ("ready", "busy", "loading"),
        unload_model=unload, load_model=studio.engine.bring_back,
        sleeping=lambda: studio.sleep.running, stop_sleep=stop_sleep,
        start_sleep=lambda: begin_sleep(studio))


def say_on_speaker(speech: SpeechService, devices: DeviceHub, device, message: str) -> None:
    """Somni's own voice, played on a speaker or display in the house."""
    from ..devices.base import DeviceError
    from ..devices.share import share_once
    voice = speech.status()
    if not voice["ready"]:
        raise DeviceError(f"my voice is not set up ({voice['problem']}), so I cannot speak on a speaker")
    try:
        audio = speech.clip(speech.preview(message))
    except Exception as exc:                       # missing voice model, nothing speakable
        raise DeviceError(f"I could not make the voice for that: {exc}") from None
    link = next((x for x in devices.links if x["id"] == device.link), None)
    if link is None or audio is None:
        raise DeviceError(f"{device.name} is not connected")
    devices.play(device, share_once(audio, link["address"]), "Somni")


HA_BOOT_WAIT_S = 240


async def start_home_assistant(connections) -> None:
    """Start the Home Assistant VM (if there is one) and check the connections once it answers."""
    from ..integrations import ha_vm
    config = connections.config("home_assistant")
    try:
        vm = await asyncio.to_thread(ha_vm.find_vm, config.get("vm", ""))
        if vm is not None and await asyncio.to_thread(ha_vm.state, vm) != "running":
            log.info("starting the Home Assistant VM %r", vm)
            await asyncio.to_thread(ha_vm.start, vm)
            await _wait_for_home_assistant(config.get("url") or "http://homeassistant.local:8123")
    except Exception as exc:                        # a VM problem must never stop the studio
        log.warning("could not start the Home Assistant VM: %s", exc)
    await asyncio.to_thread(connections.check_all)


async def keep_home_assistant_healthy(studio, connections) -> None:
    """Every few minutes: Home Assistant's VM still on the home network, its devices reachable (ha_health.py).
    Fixes are logged and noted in the mind's journal, so the user can see what was repaired and when."""
    from ..integrations import ha_features, ha_vm
    from ..integrations.base import State
    from ..integrations.ha_health import CHECK_EVERY_S, HomeAssistantHealth
    from ..tools.catalog import HOME

    def cfg() -> dict:
        return connections.config("home_assistant")

    def vm_tools():
        name = ha_vm.find_vm(cfg().get("vm", ""))
        return (lambda: ha_vm.machine_info(name), lambda nic: ha_vm.relink(name, nic)) if name else None

    health = HomeAssistantHealth(ws=lambda m: ha_features._ws(cfg(), m),
                                 call=lambda method, path: ha_features._call(cfg(), method, path),
                                 states=lambda: HOME.states(cfg(), limit=1000))
    from ..integrations.ha_health import RecurringFixes
    recurring = RecurringFixes()
    await asyncio.sleep(90)                          # let the VM boot and the connections settle first
    while True:
        try:
            if connections.status_of(HOME).state is State.CONNECTED:
                health.vm = await asyncio.to_thread(vm_tools)
                for fix in await asyncio.to_thread(health.check):
                    log.warning("Home Assistant fixed: %s", fix)
                    mind = getattr(studio, "mind", None)
                    if mind is not None:
                        from ..mind.journal import Event
                        mind.journal.add_event(Event("connection", "home_assistant", f"fixed: {fix}", "system"))
                        again = recurring.add(fix, time.time())
                        if again:                    # a fix that does not hold: a problem for the mind to raise
                            mind.journal.add_event(Event("device", "home_assistant", again, "system", attention=0.8))
        except Exception as exc:                     # a check must never stop the studio
            log.warning("Home Assistant health check failed: %s", exc)
        await asyncio.sleep(CHECK_EVERY_S)


async def _wait_for_home_assistant(url: str) -> None:
    import urllib.error
    import urllib.request

    def answers() -> bool:
        try:
            urllib.request.urlopen(url.rstrip("/") + "/api/", timeout=3)  # noqa: S310 - the configured address
        except urllib.error.HTTPError as exc:
            return exc.code == 401                  # up (and wants a token)
        except (urllib.error.URLError, OSError, ValueError):
            return False
        return True
    loop = asyncio.get_running_loop()
    end = loop.time() + HA_BOOT_WAIT_S
    while loop.time() < end and not await asyncio.to_thread(answers):
        await asyncio.sleep(5)


def system_info(studio) -> dict:
    """Somni's own systems, for its system_status tool."""
    import sqlite3
    engine = studio.engine.status()
    info = {"model": engine.get("model", ""), "precision": engine.get("dtype"),
            "learned_experts": engine.get("experts", 0)}
    try:
        with sqlite3.connect(f"file:{studio.paths.memory_db}?mode=ro", uri=True) as db:
            info["memories"] = db.execute("SELECT COUNT(*) FROM memories WHERE status = 'active'").fetchone()[0]
            info["conversations_logged"] = db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
            info["not_yet_learned_in_sleep"] = db.execute(
                "SELECT COUNT(*) FROM episodes WHERE formed = 0").fetchone()[0]
    except sqlite3.Error:
        pass
    from ..engine import lessons
    tool_turns = lessons.summary(studio.paths.home)
    if tool_turns.get("lessons"):
        info["tool_turns"] = tool_turns
    sleep = studio.sleep.status()
    info["sleep"] = sleep["state"] + (f", last woke {_ago(sleep['ended_at'])}" if sleep.get("ended_at") else "")
    info["voice"] = "ready" if studio.speech.status()["ready"] else "not set up"
    info["listening"] = "ready" if studio.listen.status()["ready"] else "not set up"
    if studio.gpu is not None:
        gpu = studio.gpu.status()
        info["graphics_card"] = (f"paused for {gpu['by']['name']}" if gpu.get("paused") and gpu.get("by")
                                 else "free" if gpu.get("available") else "not watched")
    info["connections"] = {c["title"]: c["status"]["state"] for c in studio.connections.list()}
    info["devices"] = [link["name"] for link in studio.devices.links] if studio.devices else []
    return info


def _ago(when: float) -> str:
    import time
    minutes = int((time.time() - when) / 60)
    return f"{minutes} minutes ago" if minutes < 120 else f"{minutes // 60} hours ago"


# ---------------------------------------------------------------- scheduled jobs
def _deliver(studio, job, text: str) -> None:
    """A scheduled answer is in the chat already; also say it on the speaker the user named."""
    if not job.deliver or not text or studio.devices is None:
        return
    found = [d for d in studio.devices.find(job.deliver) if d.kind == "speaker"]
    if len(found) != 1:
        log.warning("job %s: no single speaker called %r", job.name, job.deliver)
        return
    try:
        say_on_speaker(studio.speech, studio.devices, found[0], text[:600])
    except Exception as exc:                          # the chat still has it
        log.warning("job %s: could not speak on %s: %s", job.name, job.deliver, exc)


def run_job(studio, job) -> None:
    """A scheduled request, run as if the user had just asked it. Not while Somni sleeps: the sleep
    holds the GPU, and a job loading the chat model next to training starves both (2026-11-22: the
    13:00 job ran in the middle of training). The chat says it was missed, without the model."""
    if getattr(getattr(studio, "sleep", None), "running", False):
        remind(studio, job, missed=True, why="I was asleep")
        return
    try:
        def done(text: str) -> None:
            studio.jobs.book.note(job.id, text)
            _deliver(studio, job, text)
        studio.engine.ask(job.do, scheduled=job.name, on_done=done, history=list(job.context) or None)
    except Exception as exc:                          # busy or unloaded: say so in the chat
        remind(studio, job, missed=True, why=str(exc))


def tell(studio, text: str, label: str) -> None:
    """Something Somni says in the chat without being asked (the teacher's work being done, ...)."""
    import uuid
    request_id = uuid.uuid4().hex[:12]
    studio.bus.publish(EventType.CHAT_START, request_id=request_id, question=label, scheduled=label)
    studio.bus.publish(EventType.CHAT_DONE, request_id=request_id, text=text, tools=[], recall=[], spoken=False,
                       elapsed_ms=0, used_node=None, caveat=False, episode_id=None)


def remind(studio, job, missed: bool, why: str = "") -> None:
    """A reminder (said as it is), or a job that could not run on time."""
    import uuid
    if missed:
        text = f"I missed a scheduled job: {job.describe()}" + (f" ({why})" if why else "") + "."
    else:
        plain = job.say.lower().startswith(("remember", "reminder", "time to", "don't"))
        text = job.say if plain else f"A reminder: {job.say}"
    request_id = uuid.uuid4().hex[:12]
    studio.bus.publish(EventType.CHAT_START, request_id=request_id, question=job.name, scheduled=job.name)
    studio.bus.publish(EventType.CHAT_DONE, request_id=request_id, text=text, tools=[], recall=[], spoken=False,
                       elapsed_ms=0, used_node=None, caveat=False, episode_id=None)
    if not missed:
        _deliver(studio, job, text)
        if job.say and not studio.settings.somni.read_only:
            try:                                      # what the user does next is linked to the turn that set it
                import datetime as dt

                from ..engine import feedback
                feedback.reminder_went_off(studio.paths.home, job.describe(), job.say, dt.date.today().toordinal())
            except Exception as exc:                  # never stops a reminder
                log.warning("could not note the reminder: %s", exc)


# ---------------------------------------------------------------- application
def create_app(settings: StudioSettings, settings_path: Path, provider_factory=make_provider,
               graph_builder=None, data_dir: Path = DATA_DIR, gpu_monitor=None) -> FastAPI:
    if "SOMNI_THINKING" not in os.environ:            # engine/llama.thinking(); an explicit setting in the env wins
        os.environ["SOMNI_THINKING"] = "1" if getattr(settings.somni, "thinking", False) else "0"
    bus = EventBus()
    speech = SpeechService(settings.voice, lambda payload: bus.publish(EventType.SPEECH, **payload))
    sleep_events = {"status": EventType.SLEEP_STATUS, "log": EventType.SLEEP_LOG, "phase": EventType.SLEEP_PHASE}
    after_sleep: list = []                         # set below, once the studio exists

    def sleep_notify(kind: str, payload: dict) -> None:
        bus.publish(sleep_events[kind], **payload)
        if kind == "status" and payload.get("state") in ("finished", "failed", "idle") and after_sleep:
            after_sleep[0]()
    sleep = SleepRunner(sleep_notify)
    sleep.watch_home(settings.somni.home_path)       # a sleep left running by an earlier studio is ours
    connections = ConnectionsService(ConnectionStore(data_dir / "connections.json"),
                                     lambda payload: bus.publish(EventType.CONNECTION, **payload))
    devices = DeviceHub(data_dir / "devices.json")
    jobs = JobBook(data_dir / "jobs.json")
    tool_env = ToolEnvironment(connections, devices=devices, jobs=jobs,
                               news_taste=NewsTaste(data_dir / "news_taste.json"),
                               say_on=lambda device, message: say_on_speaker(speech, devices, device, message))
    note = lambda thing, sentence: note_connection(HomePaths(settings.somni.home_path), thing, sentence)  # noqa: E731
    connections.on_change = devices.on_change = note
    studio = Studio(
        settings=settings, settings_path=settings_path, bus=bus,
        graph=GraphService(bus, settings, **({"builder": graph_builder} if graph_builder else {})),
        engine=EngineWorker(bus, settings, provider_factory, speech, tool_env, hold_file=data_dir / "engine.held"),
        speech=speech, sleep=sleep,
        connections=connections, listen=Transcriber(settings.listen), devices=devices)
    studio.gpu = GpuGuard(bus, settings.gpu, _gpu_hooks(studio), monitor=gpu_monitor)
    tool_env.system_info = lambda: system_info(studio)
    studio.engine.gpu_taken = lambda: (
        "a sleep is using the graphics card to learn" if studio.sleep.running
        else "the graphics card dropped out during the sleep; it gets a few minutes before anything loads on it"
        if time.time() < getattr(studio.sleep, "gpu_fault_until", 0.0)
        else studio.gpu.pause_message() if studio.gpu is not None and studio.gpu.paused else "")

    def reload_after_sleep() -> None:
        """A sleep unloads the chat model (training needs the GPU); bring it back when the sleep ends,
        unless it ended because a game needs the GPU (the guard brings it back later)."""
        if studio.gpu is not None and studio.gpu.paused:
            return
        if time.time() < getattr(studio.sleep, "gpu_fault_until", 0.0):
            return                       # the card dropped out: not straight back onto it (2026-12-17)
        if studio.engine.status()["state"] == "unloaded" and not studio.sleep.running:
            studio.engine.bring_back()
    after_sleep.append(reload_after_sleep)
    studio.jobs = JobRunner(jobs, lambda job: run_job(studio, job), lambda job, missed: remind(studio, job, missed))
    from ..mind.service import build_mind
    studio.mind = build_mind(studio, data_dir)
    from ..mind.service import camera_look
    from ..tools.diagnose import RealMachine
    tool_env.machine = RealMachine()                   # diagnose/fix_part: this PC (never in practice or exams)
    from ..tools import self_look
    tool_env.look_at_self = lambda part, name="": self_look.look(studio, part, name)

    def take_on(what: str, why: str = "") -> str:
        """Something agreed in chat for its own time: a goal from the user, so it outranks its own goals."""
        goal = studio.mind.goals.create(what, "user", [], ["user"], 1.0)
        return goal.id
    tool_env.take_on = take_on
    tool_env.log_problem = lambda what, tried="": studio.mind.log_problem(what, tried, "self")
    tool_env.look = lambda: camera_look(studio)        # chat sees through the same camera the mind does
    from ..full_access import FullAccess
    studio.full_access = FullAccess(studio.paths.home)  # the user's danger switch, off by default
    tool_env.full_access = studio.full_access.on
    from ..tools.programs import Programs
    studio.programs = Programs(studio.paths.home, studio.full_access.on)
    tool_env.programs = studio.programs
    tool_env.show = lambda path: os.startfile(str(path))   # noqa: S606 - its own file, checked inside its workspace
    tool_env.view_picture = lambda png, question: (
        studio.mind.presence.scene_model.look_at(png, question)
        if studio.mind is not None and getattr(studio.mind, "presence", None) is not None
        and studio.mind.presence.scene_model.available() else "")
    from ..workspace import service as workspace_service
    studio.workspace = workspace_service.build_workspace(studio)
    # What is going on, in every answer (mind/now.py), and what Somni is aware of when the note is on.
    tool_env.now = lambda: " ".join(x for x in (studio.mind.presence.now.line(), workspace_service.note(studio)) if x)
    from ..teacher.workshop import Workshop
    studio.teacher = Workshop(studio.paths.home, say=lambda text: tell(studio, text, "teacher"))
    if not settings.somni.read_only:
        tool_env.teacher = studio.teacher.ask          # ask_teacher: help in the background (teacher/workshop.py)
        studio.mind.env.ask_teacher = studio.teacher.ask   # a problem its free time could not work out
        studio.teacher.on_problem = studio.mind.problem_answered

    background: set[asyncio.Task] = set()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        loop = asyncio.get_running_loop()
        bus.attach(loop)
        from .routes.sleep import sleep_when_idle
        # The "go to sleep" tool runs on the engine thread, mid-answer: hand it to the event loop.
        tool_env.request_sleep = lambda: loop.call_soon_threadsafe(
            lambda: background.add(asyncio.create_task(sleep_when_idle(studio))))
        problem = await asyncio.to_thread(prepare_home, studio.settings)
        if problem:
            log.warning("%s", problem)
        await studio.graph.refresh(force=True)
        studio.graph.start()
        studio.gpu.start()
        studio.jobs.start()
        studio.mind.start()
        life = None
        if not studio.settings.somni.read_only:
            # What happens to Somni itself, as its own experiences (mind/life.py): off since when, a sudden end,
            # a different model.
            from ..mind.life import FILE as LIFE_FILE, Life
            from ..somni.home import base_model
            life = Life(studio.paths.home / "mind" / LIFE_FILE, studio.mind.journal,
                        lambda: base_model(studio.paths))
            await asyncio.to_thread(life.wake)
            studio.life = life

            async def heartbeat() -> None:
                from ..mind.life import BEAT_S
                while True:
                    await asyncio.sleep(BEAT_S)
                    await asyncio.to_thread(life.beat)
            background.add(asyncio.create_task(heartbeat()))
        workspace_service.start(studio)
        if not studio.settings.somni.read_only:
            await asyncio.to_thread(studio.teacher.start)
        speech.warm_up()
        background.add(asyncio.create_task(start_home_assistant(connections)))
        from ..somni.nightly import NightlySleep
        from .routes.sleep import begin_sleep
        studio.nightly = NightlySleep(studio, lambda: begin_sleep(studio))
        background.add(asyncio.create_task(studio.nightly.run()))
        background.add(asyncio.create_task(keep_home_assistant_healthy(studio, connections)))
        background.add(asyncio.create_task(asyncio.to_thread(studio.listen.warm_up)))
        try:
            yield
        finally:
            for task in background:
                task.cancel()
            studio.jobs.stop()
            workspace_service.stop(studio)
            studio.mind.stop()
            studio.teacher.stop()
            await studio.graph.stop()
            await studio.gpu.stop()
            sleep.shutdown()
            speech.shutdown()
            await asyncio.to_thread(studio.listen.shutdown)
            await asyncio.to_thread(studio.engine.shutdown)
            if life is not None:
                life.stop()
            studio.mind.journal.close()
            studio.mind.env.ledger.close()

    app = FastAPI(title="Somni Studio", version=__version__, lifespan=lifespan, docs_url="/api/docs",
                  redoc_url=None, openapi_url="/api/openapi.json")
    app.state.studio = studio
    app.add_middleware(GZipMiddleware, minimum_size=2048)
    csp = _csp()

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("Content-Security-Policy", csp)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if not request.url.path.startswith("/vendor/"):
            response.headers.setdefault("Cache-Control", "no-cache")
        return response

    @app.exception_handler(SettingsError)
    async def settings_error(_request: Request, exc: SettingsError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.get("/api/health")
    async def health():
        return {"ok": True, "version": __version__, "revision": studio.graph.revision,
                "graph_error": studio.graph.last_error, "clients": bus.client_count}

    for router in ROUTERS:
        app.include_router(router)

    @app.websocket("/ws")
    async def events(ws: WebSocket):
        if not _same_origin(ws.headers.get("origin"), ws.headers.get("host")):
            await ws.close(code=1008)
            return
        await ws.accept()
        queue = bus.subscribe()
        try:
            await ws.send_json({"type": EventType.HELLO.value, "version": __version__,
                                "revision": studio.graph.revision, "engine": studio.engine.status(),
                                "sleep": {k: v for k, v in studio.sleep.status().items() if k != "log"},
                                "speech": studio.speech.status(), "listen": studio.listen.status(),
                                "gpu": studio.gpu.status()})

            async def pump() -> None:
                while True:
                    await ws.send_json(await queue.get())

            async def drain() -> None:            # we never expect messages; this sees the close
                while True:
                    await ws.receive_text()

            tasks = [asyncio.create_task(pump()), asyncio.create_task(drain())]
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            for t in done:
                if t.exception() and not isinstance(t.exception(), WebSocketDisconnect):
                    log.debug("websocket closed: %r", t.exception())
        except WebSocketDisconnect:
            pass
        finally:
            bus.unsubscribe(queue)

    app.mount("/", StaticFiles(directory=WEB_ROOT, html=True), name="web")
    return app
