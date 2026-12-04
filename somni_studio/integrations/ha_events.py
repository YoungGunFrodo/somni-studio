"""Home Assistant's state changes as they happen (2026-12-02, phase D of docs/target-architecture.md).

The mind read every state once a minute, so a door opening or someone coming home reached it up to a minute late,
and quick changes (a light on and off again) not at all. Home Assistant pushes every change over its websocket API
(`subscribe_events` / `state_changed`, the way its own frontend and HA-MCP servers listen). This keeps one such
subscription open and calls `on_change(entity_id, new_state)` for the changes `wants` cares about; what the change
means is still worked out by the reader (mind/senses.py diffs a full read), so a lost connection costs only speed:
the reader's own minute-by-minute read goes on regardless. Reconnects with a growing pause (5 s to 5 min).
"""
from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Callable

from .home_assistant import token_for

log = logging.getLogger(__name__)

OPEN_TIMEOUT_S = 10
RECV_TIMEOUT_S = 30          # also how often a stop is noticed
BACKOFF_S = (5, 10, 30, 60, 300)


class StateStream:
    def __init__(self, config_of: Callable[[], dict | None], on_change: Callable[[str, dict], None],
                 wants: Callable[[str, dict, dict | None], bool] = lambda entity, new, old: True,
                 connect=None) -> None:
        self.config_of, self.on_change, self.wants = config_of, on_change, wants
        self._connect = connect                      # tests: a fake websocket
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.connected = False
        self.events = 0                              # changes passed on, for the status page

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="ha-state-stream", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        failures = 0
        while not self._stop.is_set():
            config = None
            try:
                config = self.config_of()
            except Exception:
                log.debug("no Home Assistant config", exc_info=True)
            if not config or not config.get("url"):
                self._stop.wait(30)
                continue
            try:
                self.listen(config)
                failures = 0
            except Exception as exc:                 # never fatal: the minute-by-minute read goes on
                log.debug("Home Assistant's state stream dropped: %s", exc)
                failures += 1
            self.connected = False
            self._stop.wait(BACKOFF_S[min(failures, len(BACKOFF_S) - 1)] if failures else 1)

    def listen(self, config: dict) -> None:
        """One connection: sign in, subscribe, pass changes on until it drops or stop() is called."""
        if self._connect is None:
            from websockets.sync.client import connect
        else:
            connect = self._connect
        url = re.sub(r"^http", "ws", str(config["url"]).rstrip("/")) + "/api/websocket"
        with connect(url, open_timeout=OPEN_TIMEOUT_S, close_timeout=2) as ws:
            json.loads(ws.recv(timeout=OPEN_TIMEOUT_S))                          # auth_required
            ws.send(json.dumps({"type": "auth", "access_token": token_for(config)}))
            if json.loads(ws.recv(timeout=OPEN_TIMEOUT_S)).get("type") != "auth_ok":
                raise PermissionError("Home Assistant refused the sign-in")
            ws.send(json.dumps({"id": 1, "type": "subscribe_events", "event_type": "state_changed"}))
            self.connected = True
            while not self._stop.is_set():
                try:
                    msg = json.loads(ws.recv(timeout=RECV_TIMEOUT_S))
                except TimeoutError:
                    continue                                                     # a quiet house
                if msg.get("type") == "result" and not msg.get("success", True):
                    raise RuntimeError(f"subscribe refused: {msg.get('error')}")
                data = ((msg.get("event") or {}).get("data") or {}) if msg.get("type") == "event" else {}
                entity, new = data.get("entity_id"), data.get("new_state")
                if entity and isinstance(new, dict) and self.wants(entity, new, data.get("old_state")):
                    self.events += 1
                    self.on_change(entity, new)
