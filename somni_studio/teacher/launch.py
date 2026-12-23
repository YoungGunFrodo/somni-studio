"""Starts one of Somni's own programs in a window (tools/programs.py: run_my_program), under the guard that keeps
the user's four blocks even then (runner.lock_full): no deleting or changing files outside its folder, no saved
passwords or keys, no sending mail, no command that deletes, reads credentials, messages or pays.

    python launch.py <its folder> <program.py>
"""
import os
import runpy
import sys

if __name__ == "__main__":
    folder, program = sys.argv[1], sys.argv[2]
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(os.path.dirname(here)))       # the repo, for full_access.DANGER
    sys.path.insert(0, here)
    from runner import lock_full                                     # noqa: E402

    from somni_studio.full_access import DANGER                      # noqa: E402
    sys.path[:2] = []
    sys.path.insert(0, os.path.dirname(os.path.abspath(program)))    # the program's own imports, as python x.py
    sys.argv = [program]
    lock_full(folder, DANGER)
    runpy.run_path(program, run_name="__main__")
