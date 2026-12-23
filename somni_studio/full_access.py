"""Full access: the user's danger switch (2026-12-23).

The user: "is there a setting to give it full access to do anything it wants? ... a danger button in the top right
... turned off by default", then "keep those blocked and add the auto-off". Off by default; only the user turns it on
(POST /api/full-access from Studio's page, never a tool), for a set time, after which it turns itself off.

While it is on:
  - code_run runs any Python (other programs, the network, files anywhere), not only sums and its own folder;
  - run_check runs any command, not only the read-only ones;
  - a program Somni wrote starts without asking first (tools/programs.py);
  - the mind acts on the home without the ladder's approvals (governance.decide_act), still never on someone
    else's text alone.
Always blocked, on or off (the user's four, checked where they can be): deleting or overwriting files outside its own
folder, passwords and logins (credential stores, saved browser logins, keys), sending messages as the user, and
payments. In code the checks are a guard (runner.lock_full, GUARD): deletes outside its folder, the credential files,
mail sending and native code are refused; commands are refused by their words (DANGER). Things that last longer than
the switch (a tool that changes things, tool_make) still wait for the user's OK.
"""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

FILE = "full_access.json"
CHOICES_MIN = (15, 60, 240)          # how long it stays on, the user's choice; then off by itself
DEFAULT_MIN = 60

# A command that is refused even with full access: deleting, wiping or formatting, credentials, payments, messages.
DANGER = re.compile(
    r"\b(del|erase|rd|rmdir|rm|remove-item|clear-content|clear-item|format-volume|diskpart|cipher|sdelete|"
    r"takeown|icacls|vssadmin|wbadmin|bcdedit|reg\s+delete|remove-itemproperty|set-content|out-file|"
    r"cmdkey|vaultcmd|get-credential|convertfrom-securestring|mimikatz|key=clear|"
    r"send-mailmessage|smtp|invoke-webrequest\s+.*-method\s+post|"
    r"pay|payment|purchase|checkout|stripe|paypal)\b|\bformat\s+[a-z]:", re.I)


class FullAccess:
    """<home>/full_access.json {"until": epoch seconds}. on() is false once `until` has passed."""

    def __init__(self, home: Path, clock=time.time) -> None:
        self.path = Path(home) / FILE
        self.clock = clock
        self._lock = threading.Lock()

    def _until(self) -> float:
        try:
            return float(json.loads(self.path.read_text(encoding="utf-8")).get("until", 0))
        except (OSError, ValueError, TypeError, AttributeError):
            return 0.0

    def on(self) -> bool:
        return self._until() > self.clock()

    def status(self) -> dict:
        until = self._until()
        left = max(0.0, until - self.clock())
        return {"on": left > 0, "until": until if left > 0 else None, "minutes_left": round(left / 60, 1),
                "choices_min": list(CHOICES_MIN)}

    def turn_on(self, minutes: int = DEFAULT_MIN) -> dict:
        minutes = int(minutes)
        if minutes not in CHOICES_MIN:
            raise ValueError(f"minutes must be one of {', '.join(map(str, CHOICES_MIN))}")
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"until": self.clock() + minutes * 60}), encoding="utf-8")
        return self.status()

    def turn_off(self) -> dict:
        with self._lock:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
        return self.status()


def command_refused(command: str) -> str:
    """Why a command stays refused with full access, or ""."""
    m = DANGER.search(command or "")
    return f"'{m.group(0)}' stays blocked even with full access (deleting, credentials, messages, payments)" if m else ""
