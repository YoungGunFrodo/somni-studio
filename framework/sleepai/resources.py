"""Resource governor for sleep: training adapts to the machine instead of taking it over.

The PC belongs to the user. Sleep training reads what is free when it starts and keeps checking:

  - the PC is short on RAM (the user opened something)  -> PAUSE until memory frees up
  - the training process itself grew past its limit      -> clean caches, then train in smaller
                                                            micro-batches (same math: gradients are
                                                            accumulated), and if that is not enough,
                                                            SAVE and stop; the next run resumes
  - progress is saved regularly, so a stop, crash or reboot costs minutes, not the night

Real finding behind this: one training run grew to 36 GB of system RAM and was killed; an
earlier one took the GPU driver down. Neither may cost the user their PC or the night's work.
"""
from __future__ import annotations

import gc
import math
import time

GB = 2 ** 30


class ResumableStop(RuntimeError):
    """Training saved its progress and stopped to protect the PC; run again to continue."""


class ResourceGovernor:
    def __init__(self, ram_limit_gb: float | None = None, min_free_gb: float = 3.0,
                 pause_max_s: float = 4 * 3600, log=print):
        import psutil
        self.psutil, self.proc, self.log = psutil, psutil.Process(), log
        avail = psutil.virtual_memory().available / GB
        own = self.rss()
        # Default limit: what the process uses now plus half of what is free, between 6 and 16 GB.
        self.ram_limit = ram_limit_gb or max(6.0, min(16.0, own + 0.5 * avail))
        self.min_free, self.pause_max = min_free_gb, pause_max_s
        self.paused_s = 0.0
        self.log(f"[resources] RAM free {avail:.1f} GB; training limit {self.ram_limit:.1f} GB; "
                 f"pause below {self.min_free:.1f} GB free")

    def rss(self) -> float:
        return self.proc.memory_info().rss / GB

    def free(self) -> float:
        return self.psutil.virtual_memory().available / GB

    @staticmethod
    def micro_batch_for_vram(batch_size: int) -> int:
        """Start with a micro-batch that fits the free VRAM."""
        try:
            import torch
            if not torch.cuda.is_available():
                return batch_size
            free = torch.cuda.mem_get_info()[0] / GB
        except Exception:
            return batch_size
        if free >= 12:
            return batch_size
        if free >= 8:
            return max(1, batch_size // 2)
        return 1

    def wait_if_pc_busy(self) -> None:
        """Yield to the user: pause while the PC is short on memory."""
        if self.free() >= self.min_free:
            return
        t0 = time.time()
        self.log(f"[resources] PC low on memory ({self.free():.1f} GB free): pausing")
        while self.free() < self.min_free + 1.0:
            if time.time() - t0 > self.pause_max:
                raise ResumableStop("PC stayed low on memory; progress saved")
            time.sleep(30)
        self.paused_s += time.time() - t0
        self.log(f"[resources] resumed after {time.time() - t0:.0f} s")

    def own_usage_ok(self) -> bool:
        """True if the process is within its limit (after cleaning caches if needed)."""
        if self.rss() <= self.ram_limit:
            return True
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        return self.rss() <= self.ram_limit


def windows_gpu_used_bytes() -> int | None:
    """Dedicated VRAM in use by ALL programs (Windows performance counters), or None if
    unavailable. Needed because torch.cuda.mem_get_info() on Windows/ROCm reports only this
    process (measured: a second process saw 0.1 GB used while training held 10 GB)."""
    import platform
    import subprocess
    if platform.system() != "Windows":
        return None
    cmd = ("(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage').CounterSamples | "
           "Measure-Object CookedValue -Maximum | ForEach-Object { [int64]$_.Maximum }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True,
                             text=True, timeout=30).stdout.strip()
        return int(out) if out else None
    except Exception:
        return None


def cap_vram(max_fraction: float = 0.7, headroom_gb: float = 1.0, log=print) -> float:
    """Cap this process's GPU memory to what is FREE now (minus headroom), at most max_fraction of
    the card. Measured: with the teacher's llama-server on the same GPU, a cap of 70% of the whole
    card over-committed VRAM and Windows moved the server's buffers into system RAM (11.3 GB),
    which starved the PC. Returns the fraction set (0 when there is no GPU)."""
    try:
        import torch
        if not torch.cuda.is_available():
            return 0.0
        free, total = torch.cuda.mem_get_info()
    except Exception:
        return 0.0
    used_by_all = windows_gpu_used_bytes()
    if used_by_all is not None:              # card-wide; torch on Windows/ROCm sees only itself
        # The counter includes THIS process (the model it just loaded): only the other
        # programs' share is unavailable to us.
        # The fraction caps this process's TOTAL use (its loaded model included), so what it may
        # use is the card minus everyone else.
        others = max(0, used_by_all - torch.cuda.memory_reserved())
        free = max(0, total - others)
    frac =max(0.05, min(max_fraction, (free / GB - headroom_gb) / (total / GB)))
    torch.cuda.set_per_process_memory_fraction(frac)
    log(f"[resources] VRAM free {free / GB:.1f} of {total / GB:.1f} GB; training may use "
        f"{frac * total / GB:.1f} GB")
    return frac


SAFETY_GROWTH = 1.25            # the least a planner assumes the cost per token grows per doubling of length


class VramPlanner:
    """Sizes each training step from MEASURED memory, so training stays under the room it has instead of finding the
    limit by running out of VRAM (the user, 2026-12-03, after an out-of-VRAM retry loop near 12 GB of a 16 GB card
    ended in a driver fault and a crashed PC: "training should always be done with only available ram and
    dynamically go up and down so things stay safe").

    room: bytes this process may add above what it holds when training starts (its cap minus the loaded model),
    kept current by update_room() as other programs take or give back VRAM. A step is planned only if its predicted
    peak stays under `use` of the room. The first steps are kept small (start_tokens) until a measurement exists.

    A step's peak is a FIXED part (the trainable weights' gradients and the like, the same at any length) plus a
    part per token. Until 2026-12-04 the whole peak was divided by the tokens, so a short measurement charged the
    fixed part to every token: the 9B measured "4.3 MB a token" at 64 tokens and long lessons were cut into
    128-token windows. The fixed part is now the intercept of the two shortest single-sequence measurements
    (never above 90% of the shorter one's peak; a cost that grows faster than linearly makes the intercept smaller,
    so it errs safe). The cost per token is the WORST seen after the fixed part (never averaged down). A sequence
    longer than any measured one is predicted from the measured trend: per doubling of length, the cost per token
    grows by what the last two measured lengths showed, at least SAFETY_GROWTH; with only one length measured, in
    proportion to length (the worst case for attention). Every rung of the calibration ladder is then measured for
    real. Pure arithmetic: no GPU needed.
    """

    def __init__(self, room: float, start_tokens: int = 256, use: float = 0.75, grow: float = 1.5) -> None:
        self.room, self.start_tokens, self.use, self.grow = float(room), start_tokens, use, grow
        self.per_token: float | None = None      # worst bytes per training token seen, after the fixed part
        self.fixed = 0.0                         # bytes a step adds whatever its length
        self.longest_seen = 0                    # longest sequence measured
        self.allowed_tokens = start_tokens       # grows step by step after measurements, never jumps
        self.costs: dict[int, float] = {}        # worst bytes per token (after the fixed part) at each length
        self.scale = 1.0                         # raised when a step ran out despite the plan (distrust())
        self._peaks: dict[tuple[int, int], float] = {}   # (n, length) -> worst peak seen

    def target(self) -> float:
        return max(0.0, self.room * self.use)

    def _per_token_room(self) -> float:
        return max(0.0, self.target() - self.fixed * self.scale)

    def predict(self, n: int, length: int) -> float | None:
        """Predicted peak bytes of a micro-batch of n sequences of `length` tokens (None: nothing measured yet)."""
        if self.per_token is None:
            return None
        var = n * length * self.per_token
        if length > self.longest_seen:
            lengths = sorted(self.costs)
            if len(lengths) >= 2:
                a, b = lengths[-2], lengths[-1]
                per_doubling = max(SAFETY_GROWTH, (self.costs[b] / max(self.costs[a], 1e-9))
                                   ** (1 / math.log2(b / a)))
            else:
                per_doubling = 2.0
            var *= per_doubling ** math.log2(length / self.longest_seen)
        return (self.fixed + var) * self.scale

    def fits(self, n: int, length: int) -> bool:
        if n * length > self.allowed_tokens and n > 1:
            return False
        p = self.predict(n, length)
        if p is None:                            # not measured yet: only the small start size
            return n * length <= self.start_tokens
        return p <= self.target()

    def ladder(self, longest: int) -> list[int]:
        """Sequence lengths to measure before training, smallest first, doubling up to `longest`: each is run only
        if the measurements below it predict it fits (the caller asks fits(1, length) before each)."""
        out, length = [], min(self.start_tokens, longest)
        while True:
            out.append(length)
            if length >= longest:
                return out
            length = min(longest, length * 2)

    def micro_batch(self, cap: int, length: int) -> int:
        """The largest power-of-two micro-batch (<= cap) of sequences this long that fits; 0 if none does."""
        n = 1 << (max(1, cap).bit_length() - 1)
        while n >= 1:
            if self.fits(n, length):
                return n
            n //= 2
        return 0

    def _refit(self) -> None:
        singles = sorted((L, pk) for (n, L), pk in self._peaks.items() if n == 1)
        if len(singles) >= 2:
            (a, pa), (b, pb) = singles[0], singles[1]
            slope = (pb - pa) / (b - a)
            self.fixed = max(0.0, min(pa - slope * a, 0.9 * pa))
        else:
            self.fixed = 0.0
        self.costs = {}
        for (n, L), pk in self._peaks.items():
            c = max(0.0, pk - self.fixed) / (n * L)
            self.costs[L] = max(c, self.costs.get(L, 0.0))
        self.per_token = max(self.costs.values())

    def observe(self, n: int, length: int, peak_added: float) -> None:
        """A step that ran: n sequences of `length` tokens raised the peak by peak_added bytes."""
        if n <= 0 or length <= 0:
            return
        key = (n, length)
        self._peaks[key] = max(float(peak_added), self._peaks.get(key, 0.0))
        self._refit()
        self.longest_seen = max(self.longest_seen, length)
        per = max(self.per_token * self.scale, 1.0)
        if peak_added <= self.target():          # it fitted: allow a little more next time, never a jump
            self.allowed_tokens = int(max(self.allowed_tokens, min(self.allowed_tokens * self.grow,
                                                                   self._per_token_room() / per)))
        else:                                    # over the line: back down at once
            self.allowed_tokens = max(64, int(self._per_token_room() / per))

    def distrust(self, factor: float = 1.5) -> None:
        """A step ran out of VRAM despite the plan: predict everything `factor` higher and halve the step."""
        self.scale *= factor
        self.allowed_tokens = max(64, self.allowed_tokens // 2)

    def update_room(self, room: float) -> bool:
        """Other programs changed what is free. Returns True if the room shrank (steps get smaller at once)."""
        shrank = room < self.room
        self.room = max(0.0, float(room))
        if shrank and self.per_token is not None:
            self.allowed_tokens = max(64, min(self.allowed_tokens,
                                              int(self._per_token_room() / max(self.per_token * self.scale, 1.0))))
        return shrank


def vram_others() -> float | None:
    """Bytes of VRAM other programs hold (Windows counters less this process's pool), None if unknown."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
    except Exception:  # noqa: BLE001
        return None
    used_by_all = windows_gpu_used_bytes()
    if used_by_all is None:
        return None
    return float(max(0, used_by_all - torch.cuda.memory_reserved()))


def vram_free_for_loading(headroom_gb: float = 4.0) -> float | None:
    """Bytes a model and its training may take before anything is loaded: the card less other programs less the
    headroom that always stays free (cap_vram's). None without a GPU."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        free, total = torch.cuda.mem_get_info()
    except Exception:  # noqa: BLE001
        return None
    others = vram_others()
    avail = total - others if others is not None else free
    return max(0.0, avail - torch.cuda.memory_reserved() - headroom_gb * GB)


def vram_room(baseline: float) -> float | None:
    """Bytes this process may still add above `baseline` (what it held when training started): its VRAM cap, or the
    card minus every other program (Windows counters) minus 1.5 GB, whichever is smaller. None without a GPU."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        free, total = torch.cuda.mem_get_info()
    except Exception:
        return None
    cap = total
    try:
        frac = torch.cuda.get_per_process_memory_fraction()
        cap = frac * total if frac else total
    except Exception:
        pass
    used_by_all = windows_gpu_used_bytes()
    if used_by_all is not None:
        others = max(0, used_by_all - torch.cuda.memory_reserved())
        cap = min(cap, total - others - 1.5 * GB)
    return max(0.0, cap - baseline)


def windows_restart_pending() -> bool:
    """True when Windows Update has a restart queued. A long run started now may be cut off
    by the automatic restart (this cost a finished 3-hour SQuAD training once)."""
    import sys
    if sys.platform != "win32":
        return False
    try:
        import winreg
    except ImportError:
        return False
    keys = [r"SOFTWARE\Microsoft\Windows\CurrentVersion\WindowsUpdate\Auto Update\RebootRequired",
            r"SOFTWARE\Microsoft\Windows\CurrentVersion\Component Based Servicing\RebootPending"]
    for k in keys:
        try:
            winreg.CloseKey(winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, k))
            return True
        except OSError:
            pass
    return False


def warn_if_restart_pending() -> None:
    if windows_restart_pending():
        print("[resources] WARNING: Windows has a restart pending (Windows Update). Restart first, or pause "
              "updates / set active hours, or this run may be cut off.", flush=True)
