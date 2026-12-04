"""A declared queue of long jobs that survives a restart (phase B of docs/target-architecture.md, 2026-12-02).

Overnight work used to be chained by hand: each script started with `--wait-pid <the one before>`, so a Windows Update
restart left nothing running and nothing to say what was next. Here the queue is a file (data/jobs/queue.json): each
job is a command, the jobs it waits for, and what happened to it. `run` takes the first job whose dependencies are
done, runs it (its output in data/jobs/<name>.log) and records the exit; a job that fails is tried again later (at
most MAX_ATTEMPTS times), and the jobs after it wait. Jobs must be resumable themselves (they keep their results file
and skip what is done, as the experiment scripts do), so running the queue again after a restart simply goes on.
One runner at a time (data/jobs/runner.pid).

    python -m somni_studio.lab.queue add k8 -- python -u scripts/k8.py
    python -m somni_studio.lab.queue add planner --after k8 -- python -u scripts/check_planner.py
    python -m somni_studio.lab.queue list
    python -m somni_studio.lab.queue run            (detached; again after a restart)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .paths import STUDIO

QUEUE_DIR = STUDIO / "data" / "jobs"
MAX_ATTEMPTS = 3
RETRY_WAIT_S = 600


def now() -> str:
    return dt.datetime.now().isoformat(timespec="minutes")


class JobQueue:
    def __init__(self, folder: Path = QUEUE_DIR, launch=None, alive=None, sleep=time.sleep) -> None:
        self.folder = folder
        self.file = folder / "queue.json"
        self._launch = launch or self._subprocess
        self._alive = alive
        self._sleep = sleep

    # ------------------------------------------------------------ the file
    def jobs(self) -> list[dict]:
        try:
            return json.loads(self.file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []

    def save(self, jobs: list[dict]) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(jobs, indent=1), encoding="utf-8")
        os.replace(tmp, self.file)

    def add(self, name: str, cmd: list[str], after: list[str] = ()) -> dict:
        jobs = self.jobs()
        if any(j["name"] == name for j in jobs):
            raise ValueError(f"a job called {name!r} is already queued")
        missing = [a for a in after if not any(j["name"] == a for j in jobs)]
        if missing:
            raise ValueError(f"no job called {', '.join(missing)} to wait for")
        job = {"name": name, "cmd": list(cmd), "after": list(after), "state": "waiting", "attempts": 0,
               "added": now()}
        self.save(jobs + [job])
        return job

    def next_job(self, jobs: list[dict]) -> dict | None:
        done = {j["name"] for j in jobs if j["state"] == "done"}
        for j in jobs:
            if j["state"] in ("waiting", "running", "failed") and j["attempts"] < MAX_ATTEMPTS \
                    and all(a in done for a in j["after"]):
                return j
        return None

    # ------------------------------------------------------------ running
    def run(self) -> int:
        """Run every job that can run, in order; returns how many are left undone."""
        if not self._claim():
            print("[queue] another runner is going", flush=True)
            return -1
        try:
            while True:
                jobs = self.jobs()
                job = self.next_job(jobs)
                if job is None:
                    break
                if job["state"] == "failed":
                    self._sleep(RETRY_WAIT_S)                 # a failure is often a moment (memory, a game)
                self._set(job["name"], state="running", started=now(), attempts=job["attempts"] + 1)
                print(f"[queue] {job['name']}: started (try {job['attempts'] + 1})", flush=True)
                code = self._launch(job, self.folder / f"{job['name']}.log")
                self._set(job["name"], state="done" if code == 0 else "failed", finished=now(), exit=code)
                print(f"[queue] {job['name']}: {'done' if code == 0 else f'failed ({code})'}", flush=True)
            left = [j["name"] for j in self.jobs() if j["state"] != "done"]
            print(f"[queue] nothing more can run; undone: {', '.join(left) or 'none'}", flush=True)
            return len(left)
        finally:
            (self.folder / "runner.pid").unlink(missing_ok=True)

    def _set(self, name: str, **fields) -> None:
        jobs = self.jobs()
        for j in jobs:
            if j["name"] == name:
                j.update(fields)
        self.save(jobs)

    def _claim(self) -> bool:
        pid_file = self.folder / "runner.pid"
        self.folder.mkdir(parents=True, exist_ok=True)
        try:
            other = int(pid_file.read_text())
        except (OSError, ValueError):
            other = 0
        if other and other != os.getpid() and self._is_alive(other):
            return False
        pid_file.write_text(str(os.getpid()))
        return True

    def _is_alive(self, pid: int) -> bool:
        if self._alive is not None:
            return self._alive(pid)
        from .jobs import alive
        return alive(pid)

    @staticmethod
    def _subprocess(job: dict, logfile: Path) -> int:
        cmd = [sys.executable if c in ("python", "python.exe") else c for c in job["cmd"]]
        with logfile.open("a", encoding="utf-8") as out:
            out.write(f"\n===== {now()} {' '.join(cmd)}\n")
            out.flush()
            return subprocess.run(cmd, cwd=str(STUDIO), stdout=out, stderr=subprocess.STDOUT).returncode


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("name")
    a.add_argument("--after", nargs="*", default=[])
    sub.add_parser("list")
    sub.add_parser("run")
    r = sub.add_parser("retry", help="try a failed job again from scratch (its attempts are reset)")
    r.add_argument("name")
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[argv.index("--") + 1:] if "--" in argv else []       # everything after -- is the job's command
    args = p.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    q = JobQueue(QUEUE_DIR)
    if args.cmd == "add":
        if not cmd:
            p.error("add NAME [--after ...] -- COMMAND ...")
        q.add(args.name, cmd, args.after)
        print(f"[queue] {args.name} added")
        return 0
    if args.cmd == "retry":
        q._set(args.name, state="waiting", attempts=0)
        return 0
    if args.cmd == "list":
        for j in q.jobs():
            print(f"{j['name']:16} {j['state']:8} tries {j['attempts']}  after {','.join(j['after']) or '-':12} "
                  f"{' '.join(j['cmd'])}")
        return 0
    return 0 if q.run() == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
