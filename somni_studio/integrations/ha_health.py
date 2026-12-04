"""Keeps a Home Assistant VM reachable on the home network, so devices "just work" (the user, 2026-11-23).

Measured that day: Home Assistant runs in a VirtualBox VM with three cards (bridged to the PC's Wi-Fi, host-only,
NAT). HA Core's network setting had picked the NAT card (10.0.4.15) as its adapter, so the WiZ integration told the
bulbs to push their state there; they could not reach it and both lights were "unavailable" for hours while they
answered the PC at once. Bridging over Wi-Fi can also lose its address. Every CHECK_EVERY_S this looks, read-only
first, and fixes only what is wrong:

  1. HA Core's adapter is not the Supervisor's primary home-network card -> point it there (network/configure).
  2. That card has no IPv4 address -> unplug and replug the VM's bridged link (VBoxManage setlinkstate; no reboot).
  3. A device HA marks unavailable -> reload its integration entry (at most once per RELOAD_GAP_S per entry).
Each fix is returned in words for the log and the mind's journal.
"""
from __future__ import annotations

import logging
import re
import time

log = logging.getLogger(__name__)

CHECK_EVERY_S = 300
RELOAD_GAP_S = 1800
WATCHED_DOMAINS = ("light", "switch", "media_player", "fan", "cover", "climate")


def _primary(info: dict) -> dict | None:
    """The Supervisor's primary card, the one on the home network."""
    cards = [i for i in (info or {}).get("interfaces", []) if i.get("enabled")]
    return next((i for i in cards if i.get("primary")), None)


def _has_ipv4(card: dict) -> bool:
    """The card has its IPv4 setup. The Supervisor's address list can be empty on a working card (2026-12-03: enp0s3
    listed no address while "ready" was true, its DNS server set and the WiZ bulbs answering through it; read as "no
    address", the link was replugged every 5 minutes all night, cutting the network each time). "ready" counts too."""
    ipv4 = card.get("ipv4") or {}
    return bool(ipv4.get("address")) or bool(ipv4.get("ready"))


def bridged_nic(vm_info: str) -> int | None:
    """Which of the VM's network cards is bridged (VBoxManage showvminfo --machinereadable)."""
    m = re.search(r'^nic(\d+)="bridged"', vm_info, re.M)
    return int(m.group(1)) if m else None


# A fix that keeps being needed is not fixed (2026-12-03: the VM's network link was replugged every 5-7 minutes all
# morning, each fix logged quietly, and nobody was told). RECUR_TIMES fixes of one kind within RECUR_WINDOW_S are said
# once (again after RECUR_QUIET_S), as a problem worth the user's attention.
RECUR_TIMES = 3
RECUR_WINDOW_S = 3600
RECUR_QUIET_S = 6 * 3600


class RecurringFixes:
    def __init__(self) -> None:
        self.seen: dict[str, list[float]] = {}
        self.said: dict[str, float] = {}

    def add(self, fix: str, now: float) -> str | None:
        """The fix just made; a sentence for the user when it keeps recurring, else None."""
        kind = fix.split(":")[0].strip().lower()[:80]
        times = [t for t in self.seen.get(kind, []) if now - t < RECUR_WINDOW_S] + [now]
        self.seen[kind] = times
        if len(times) < RECUR_TIMES or now - self.said.get(kind, -RECUR_QUIET_S) < RECUR_QUIET_S:
            return None
        self.said[kind] = now
        return (f"a Home Assistant problem keeps coming back: {fix} ({len(times)} times in the last hour). "
                "Each fix works for a few minutes only, so something underneath is wrong")


class HomeAssistantHealth:
    def __init__(self, ws, call, states, vm=None, clock=time.time) -> None:
        """ws(message) / call(method, path) talk to Home Assistant; states() -> rows; vm: (show(), relink(nic))."""
        self.ws, self.call, self.states, self.vm, self.clock = ws, call, states, vm, clock
        self._reloaded: dict[str, float] = {}

    def check(self) -> list[str]:
        fixed: list[str] = []
        try:
            info = self.ws({"type": "supervisor/api", "endpoint": "/network/info", "method": "get"})
        except Exception as exc:                 # no Supervisor (HA Container or Core): nothing to do here
            log.debug("no supervisor network info: %s", exc)
            info = None
        card = _primary(info) if info else None
        if card is not None and not _has_ipv4(card) and self.vm is not None:
            show, relink = self.vm
            nic = bridged_nic(show())
            if nic is not None:
                relink(nic)
                fixed.append(f"the VM's home-network link ({card.get('interface')}) had no address: replugged it")
        if card is not None:
            try:
                core = self.ws({"type": "network"}) or {}
                configured = core.get("configured_adapters") or []
                default = [a.get("name") for a in core.get("adapters", []) if a.get("default")]
                name = card.get("interface")
                if name and (configured and name not in configured or not configured and name not in default):
                    self.ws({"type": "network/configure", "config": {"configured_adapters": [name]}})
                    fixed.append(f"Home Assistant was using another network card for devices: switched it to {name}")
            except Exception as exc:
                log.warning("could not check Home Assistant's network adapter: %s", exc)
        fixed += self._reload_unavailable()
        return fixed

    def _reload_unavailable(self) -> list[str]:
        out = []
        try:
            rows = [r for r in self.states() if str(r.get("entity_id", "")).split(".", 1)[0] in WATCHED_DOMAINS
                    and r.get("state") == "unavailable"]
        except Exception:
            return out
        now = self.clock()
        entries: dict[str, list[str]] = {}
        for r in rows:
            try:
                reg = self.ws({"type": "config/entity_registry/get", "entity_id": r["entity_id"]}) or {}
            except Exception as exc:
                log.debug("no registry entry for %s: %s", r["entity_id"], exc)
                continue
            entry = reg.get("config_entry_id")
            if entry:
                entries.setdefault(entry, []).append(str(r.get("name") or r["entity_id"]))
        for entry, names in entries.items():
            if now - self._reloaded.get(entry, -1e12) < RELOAD_GAP_S:
                continue
            self._reloaded[entry] = now
            try:
                self.call("POST", f"/api/config/config_entries/entry/{entry}/reload")
                out.append(f"{', '.join(names)} unavailable in Home Assistant: reloaded its integration")
            except Exception as exc:
                log.warning("could not reload %s: %s", entry, exc)
        return out
