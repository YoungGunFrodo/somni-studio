"""The AMD card's temperatures, power and fan from the driver's own library (atiadlxx.dll, ADL), no admin needed.

    python gpu_temps.py            one line: edge, hotspot, memory °C, power W, fan %, GPU activity %
    python gpu_temps.py --watch 5  a line every 5 s

2026-12-10: the user saw the RX 6800's hotspot spike to the low 90s during training; the watchdog stops a job on it
(gpu_watchdog.ps1 -HotC). Sensor numbers are ADL's ADL_PMLOG_SENSORS (adl_defines.h).
"""

from __future__ import annotations

import ctypes
import sys
import time

SENSORS = {"edge": 8, "hotspot": 27, "power": 23, "busy": 19, "volts_mv": 14}   # matched to Adrenalin, see below
MALLOC = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_int)


class Single(ctypes.Structure):
    _fields_ = [("supported", ctypes.c_int), ("value", ctypes.c_int)]


class LogOut(ctypes.Structure):
    _fields_ = [("size", ctypes.c_int), ("sensors", Single * 256)]


_alloc = MALLOC(lambda n: ctypes.cast(ctypes.create_string_buffer(n), ctypes.c_void_p).value)
_keep = []


def _malloc(n):
    buf = ctypes.create_string_buffer(n)
    _keep.append(buf)
    return ctypes.addressof(buf)


_alloc = MALLOC(_malloc)


class Card:
    def __init__(self) -> None:
        self.adl = ctypes.WinDLL("atiadlxx.dll")
        self.ctx = ctypes.c_void_p()
        if self.adl.ADL2_Main_Control_Create(_alloc, 1, ctypes.byref(self.ctx)) != 0:
            raise OSError("ADL did not start")
        n = ctypes.c_int()
        self.adl.ADL2_Adapter_NumberOfAdapters_Get(self.ctx, ctypes.byref(n))
        self.index = None
        for i in range(n.value):
            got = self._read(i)
            if got and got[SENSORS["edge"]].supported and got[SENSORS["edge"]].value > 0:
                self.index = i
                break
        if self.index is None:
            raise OSError("no adapter reports temperatures")

    def _read(self, i):
        out = LogOut()
        out.size = ctypes.sizeof(LogOut)
        if self.adl.ADL2_New_QueryPMLogData_Get(self.ctx, i, ctypes.byref(out)) != 0:
            return None
        return out.sensors

    def raw(self) -> dict[int, int]:
        s = self._read(self.index)
        return {k: s[k].value for k in range(256) if s[k].supported}

    def now(self) -> dict[str, int]:
        r = self.raw()
        return {name: r.get(k, -1) for name, k in SENSORS.items()}


def main() -> int:
    card = Card()
    if "--raw" in sys.argv:
        print(card.raw())
        return 0
    every = float(sys.argv[sys.argv.index("--watch") + 1]) if "--watch" in sys.argv else 0
    while True:
        t = card.now()
        print(f"{time.strftime('%H:%M:%S')} edge {t['edge']} hotspot {t['hotspot']} C, "
              f"power {t['power']} W, busy {t['busy']}%", flush=True)
        if not every:
            return 0
        time.sleep(every)


if __name__ == "__main__":
    raise SystemExit(main())
