"""What a night shares: the home being slept on, and the narration lines the studio reads (`[studio] {json}`)."""
from __future__ import annotations

import json


MARK = "[studio] "


MAX_IDS = 300


def mark(**payload) -> None:
    print(MARK + json.dumps(payload, default=str), flush=True)


HOME: str = ""                       # the home being slept on (set by main)
