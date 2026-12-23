"""Looking into a problem: what Somni's own parts and this computer report right now, as plain facts.

Measured 2026-12-04 (live, the 9B): the camera and Home Assistant were both down. Somni called camera_look five
times, said "I couldn't finish that", told the user the lights "aren't connected" when the tool had said Home
Assistant was not answering, and on "you should be trying to troubleshoot that" gave up. It had no way to look
further than one tool's error. The user: "i need somni to be able to reason the same way" (as Claude did, by
reading the evidence and checking each part).

So these tools give facts, never conclusions: what Windows sees (cameras, microphones), whether Home Assistant's
VM runs and whether its address answers, what went wrong lately in Somni's own log. Somni reasons from them.

The PC is reached only through ctx.machine: Studio hands in RealMachine; practice, teaching and exams hand in a
SimMachine (broken on purpose for a lesson) or nothing, so no lesson or exam can restart the real Home Assistant.
"""
from __future__ import annotations

import collections
import json
import logging
import subprocess
import time
import urllib.error
import urllib.request

from .base import ToolContext, ToolFailed

PARTS = ("camera", "microphone", "home_assistant", "recent_errors", "all")
RECENT_LINES = 12
RECENT_S = 3 * 3600


class _Recent(logging.Handler):
    """Somni's own warnings and errors, the last few hours (its log goes to a console it cannot read)."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.lines: collections.deque = collections.deque(maxlen=200)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.lines.append((record.created, f"{time.strftime('%H:%M', time.localtime(record.created))} "
                                               f"{record.levelname.lower()} {record.name.split('.')[-1]}: "
                                               f"{record.getMessage()[:240]}"))
        except Exception:  # noqa: BLE001 - logging must never fail
            pass


RECENT = _Recent()
if not any(isinstance(h, _Recent) for h in logging.getLogger().handlers):
    logging.getLogger().addHandler(RECENT)


def recent_errors(now: float | None = None) -> list[str]:
    now = time.time() if now is None else now
    return [line for at, line in RECENT.lines if now - at <= RECENT_S][-RECENT_LINES:]


def _powershell(script: str, timeout: float = 20.0) -> str:
    out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], capture_output=True,
                         text=True, timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return out.stdout.strip()


def windows_devices(classes: tuple[str, ...]) -> list[dict]:
    """What Windows itself sees, with each device's status (OK = present and working; Unknown = not plugged in
    now; Error = present but failing)."""
    script = (f"Get-PnpDevice -Class {','.join(classes)} -ErrorAction SilentlyContinue | "
              "Select-Object FriendlyName,Status,Class | ConvertTo-Json -Compress")
    try:
        raw = _powershell(script)
    except (OSError, subprocess.SubprocessError) as exc:
        return [{"error": f"could not ask Windows: {exc}"}]
    if not raw:
        return []
    items = json.loads(raw)
    items = items if isinstance(items, list) else [items]
    return [{"name": i.get("FriendlyName"), "status": {"Unknown": "not plugged in now"}.get(i.get("Status"),
                                                                                           i.get("Status")),
             "kind": i.get("Class")} for i in items if i.get("FriendlyName")]


def _answers(url: str) -> str:
    try:
        urllib.request.urlopen(url, timeout=4)  # noqa: S310 - the configured address
    except urllib.error.HTTPError as exc:
        return f"answers (HTTP {exc.code})"
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return f"does not answer ({getattr(exc, 'reason', exc)})"
    return "answers"


class RealMachine:
    """This PC, as Studio runs on it."""
    real = True                                       # full access runs any command only here, never in lessons

    def devices(self, classes: tuple[str, ...]) -> list[dict]:
        return windows_devices(classes)

    def ha_vm(self, name: str) -> dict:
        from ..integrations import ha_vm
        return ha_vm.status(name)

    def answers(self, url: str) -> str:
        return _answers(url)

    def recent_errors(self) -> list[str]:
        return recent_errors()

    def run_check(self, kind: str, argv: list[str]) -> str:
        from .checks import run_real
        return run_real(kind, argv)

    def restart_ha(self, name: str) -> str:
        from ..integrations import ha_vm
        vm = ha_vm.find_vm(name)
        if vm is None:
            raise ToolFailed("Home Assistant does not run in a VirtualBox VM on this PC, so it cannot be restarted "
                             "here")
        if ha_vm.state(vm) != "running":
            ha_vm.start(vm)
            return f"started the {vm} VM; Home Assistant takes a few minutes to come up"
        ha_vm._run("controlvm", vm, "reset")
        return f"restarted the {vm} VM; Home Assistant takes a few minutes (longer after a crash) to answer"


class SimMachine:
    """A made-up PC for lessons and exams, broken on purpose. faults: {"home_assistant": "hung" | "off",
    "camera": "unplugged" | "failing", "microphone": "unplugged"}. A restart fixes a hung or stopped Home Assistant,
    as it did for real on 2026-12-04."""
    CAMERA, MIC = "USB webcam", "Microphone (USB headset)"
    FAULTS = {"home_assistant": ("hung", "off"), "camera": ("unplugged", "failing"), "microphone": ("unplugged",),
              "network": ("switched",)}

    def __init__(self, faults: dict | None = None) -> None:
        for part, kind in (faults or {}).items():
            if kind not in self.FAULTS.get(part, ()):
                raise ValueError(f"no machine fault {part}={kind!r}")
        self.faults = dict(faults or {})
        self.restarts = 0

    def devices(self, classes: tuple[str, ...]) -> list[dict]:
        out = []
        if {"Camera", "Image"} & set(classes):
            st = {"unplugged": "not plugged in now", "failing": "Error"}.get(self.faults.get("camera"), "OK")
            out.append({"name": self.CAMERA, "status": st, "kind": "Camera"})
        if "AudioEndpoint" in classes:
            st = "not plugged in now" if self.faults.get("microphone") == "unplugged" else "OK"
            out.append({"name": self.MIC, "status": st, "kind": "AudioEndpoint"})
        return out

    def ha_vm(self, name: str) -> dict:
        return {"vm": name or "Home Assistant",
                "state": "powered off" if self.faults.get("home_assistant") == "off" else "running"}

    def answers(self, url: str) -> str:
        if self.faults.get("home_assistant") in ("hung", "off"):
            return "does not answer (timed out)"
        return "answers (HTTP 401)"

    def _network(self) -> dict:
        """What the made-up PC's network commands print (run_check)."""
        if self.faults.get("network") == "switched":
            return {"wifi": {"network": "Neighbour-Guest", "state": "connected", "signal": "60%"},
                    "networks_in_range": ["Neighbour-Guest"], "pc_addresses": {"Wi-Fi": "10.0.7.23"},
                    "recent_network_changes": ["Sat 13:41 joined Neighbour-Guest", "Sat 13:41 left HomeNet",
                                               "Sat 06:16 joined HomeNet"]}
        return {"wifi": {"network": "HomeNet", "state": "connected", "signal": "90%"},
                "networks_in_range": ["HomeNet"], "pc_addresses": {"Wi-Fi": "192.168.1.40"},
                "recent_network_changes": ["Sat 06:16 joined HomeNet"]}

    def run_check(self, kind: str, argv: list[str]) -> str:
        """A read-only command on the made-up PC: what the real one would print, for the faults it has."""
        cmd = " ".join(argv).lower()
        switched = self.faults.get("network") == "switched"
        net = self._network()
        if cmd.startswith(("ping", "test-connection")):
            target = argv[-1] if argv else ""
            down = (switched and target.startswith("192.168.1.")) or \
                (self.faults.get("home_assistant") == "off" and target.endswith(".25"))
            if down:
                return "Request timed out.\nPackets: Sent = 2, Received = 0, Lost = 2 (100% loss)"
            return f"Reply from {target}: bytes=32 time=4ms TTL=64\nPackets: Sent = 2, Received = 2, Lost = 0"
        if cmd.startswith("ipconfig") or "netipaddress" in cmd:
            return "\n".join(f"{k}: IPv4 Address . . . : {v}" for k, v in net["pc_addresses"].items())
        if cmd.startswith("netsh"):
            return (f"SSID : {net['wifi']['network']}\nState : connected\nNetworks in range: "
                    + ", ".join(net["networks_in_range"]))
        if "winevent" in cmd or "wlan" in cmd:
            return "\n".join(net["recent_network_changes"])
        if "pnpdevice" in cmd:
            return "\n".join(f"{d['name']}: {d['status']}" for d in self.devices(("Camera", "Image", "AudioEndpoint")))
        if "vboxmanage" in cmd:
            return f'VMState="{"poweroff" if self.faults.get("home_assistant") == "off" else "running"}"'
        return "(no output)"

    def recent_errors(self) -> list[str]:
        out = []
        if self.faults.get("home_assistant"):
            out.append("09:12 warning home_assistant: Home Assistant did not answer (timed out)")
        if self.faults.get("camera"):
            out.append("09:14 warning camera: could not open the camera")
        return out

    def restart_ha(self, name: str) -> str:
        self.restarts += 1
        was = self.faults.pop("home_assistant", None)
        vm = name or "Home Assistant"
        if was == "off":
            return f"started the {vm} VM; Home Assistant takes a few minutes to come up"
        return f"restarted the {vm} VM; Home Assistant takes a few minutes (longer after a crash) to answer"


def _machine(ctx: ToolContext):
    if ctx.machine is None:
        raise ToolFailed("this computer's devices and services cannot be looked at from here")
    return ctx.machine


def home_assistant(ctx: ToolContext) -> dict:
    m = _machine(ctx)
    cfg = ctx.integration_config("home_assistant") or {}
    url = (cfg.get("url") or "").rstrip("/")
    out: dict = {"connected_in_somni": bool(ctx.integration_ready("home_assistant"))}
    out["address"] = url or "not set up"
    if url:
        out["address_check"] = m.answers(url + "/api/")
    vm = m.ha_vm(cfg.get("vm", ""))
    out["virtual_machine"] = {"name": vm.get("vm"), "state": vm.get("state")}
    if vm.get("error"):
        out["virtual_machine"]["error"] = vm["error"]
    return out


def _camera(ctx: ToolContext) -> dict:
    ok, seen = ctx.look() if ctx.look else (False, "no camera is set up in Somni")
    return {"somni_camera_look": "works" if ok else f"fails: {seen}",
            "windows_sees": _machine(ctx).devices(("Camera", "Image"))}


def _microphone(ctx: ToolContext) -> dict:
    devices = [d for d in _machine(ctx).devices(("AudioEndpoint",))
               if "microphone" in str(d.get("name", "")).lower() or "mic" in str(d.get("name", "")).lower()]
    return {"windows_sees": devices or "no microphone"}


def _diagnose(args: dict, ctx: ToolContext) -> dict:
    part = (args.get("part") or "all").strip().lower().replace(" ", "_")
    if part not in PARTS:
        raise ToolFailed(f"part must be one of: {', '.join(PARTS)}")
    m = _machine(ctx)
    out: dict = {}
    if part in ("camera", "all"):
        out["camera"] = _camera(ctx)
    if part in ("microphone", "all"):
        out["microphone"] = _microphone(ctx)
    if part in ("home_assistant", "all"):
        out["home_assistant"] = home_assistant(ctx)
    if part in ("recent_errors", "all"):
        out["my_recent_errors"] = m.recent_errors() or "none in the last three hours"
    out["note"] = ("facts only: work out the cause from them, tell the user what you found, and what could fix it "
                   "(fix_part can restart Home Assistant if the user wants)")
    return out


def _look_at_myself(args: dict, ctx: ToolContext) -> dict:
    """Somni looking at itself (tools/self_look.py)."""
    if ctx.look_at_self is None:
        raise ToolFailed("I can't look at myself from here")
    return ctx.look_at_self(str(args.get("part") or ""), str(args.get("name") or ""))


def _fix_part(args: dict, ctx: ToolContext) -> dict:
    """Restarting Home Assistant's VM when it runs but does not answer (a hung Home Assistant; 2026-12-04 it hung
    after the PC crashed). A clean start if it is off; a reset if it is on but stuck."""
    part = (args.get("part") or "").strip().lower().replace(" ", "_")
    if part != "home_assistant":
        raise ToolFailed("only home_assistant can be restarted this way; for a camera or microphone, tell the user "
                         "what Windows reports (unplugged, failing) so they can replug it")
    cfg = ctx.integration_config("home_assistant") or {}
    return {"done": _machine(ctx).restart_ha(cfg.get("vm", ""))}
