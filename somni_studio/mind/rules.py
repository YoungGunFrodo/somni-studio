"""The mind's timings and limits that several of its parts share (mind/loop.py and its mixins)."""
from __future__ import annotations


THINK_TIMEOUT_S = 240.0
MEMORIES = 4
IGNORED_AFTER_S = 86400
SCENE_WINDOW_S = 900             # what is happening now is seen beside the last 15 minutes only
QUIET_HOURS = (23, 7)                # no remarks at night unless urgent
# Read-only tools a thought may use to investigate or learn: they look, never change anything.
READ_ONLY_TOOLS = {"clock_now", "home_states", "system_status", "computer_info", "memory_search", "devices_find",
                   "camera_look", "weather", "news", "web_search", "web_read",
                   # itself (2026-12-04): its body, brain, history and design; what is wrong; its own files
                   "look_at_myself", "diagnose", "file_read", "file_list",
                   "run_check",   # read-only commands on this PC (tools/checks.py)
                   "investigate_later",   # writes only its own problem log (mind/books.ProblemBook)
                   "look_at_my_page"}     # its own pages, drawn with no window and described
# Its own things, made in its free time: files in its own folder, and code run there (code_run is always held to
# the folder; tools/workspace.py, teacher/runner.lock_to_folder). Nothing outside its folder changes.
MAKE_TOOLS = {"file_write", "code_run",
              "practice_later"}   # a try in a copy of the house tonight (somni/wishes.py), never the real one
