"""Wait until a time of day (the next one), for a job queue step that must not start in the user's day.

    python -u scripts/wait_until.py 01:00
"""
from __future__ import annotations

import datetime as dt
import sys
import time


def seconds_until(hhmm: str, now: dt.datetime) -> float:
    h, m = (int(x) for x in hhmm.split(":"))
    at = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if at <= now:
        at += dt.timedelta(days=1)
    return (at - now).total_seconds()


def main(argv=None) -> int:
    hhmm = (argv if argv is not None else sys.argv[1:])[0]
    left = seconds_until(hhmm, dt.datetime.now())
    print(f"[wait] until {hhmm} ({left / 3600:.1f} h)", flush=True)
    time.sleep(left)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
