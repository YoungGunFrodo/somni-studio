"""The workshop: Somni asks the teacher for what it cannot do yet, and the teacher works on it in the background.

Somni calls ask_teacher (tools/catalog.py) when no tool can do what was asked, or when it needs code written. The
request is queued in <home>/teacher/requests/ and Somni says it is being worked on; one worker takes requests one at
a time, so a question is never held up by it:

  tool   the teacher writes a new tool (plugins.py has the form). Its file is read without running it (plugins.inspect),
         then its tests run in their own process; what is wrong goes back to the teacher, up to ATTEMPTS times. A
         read-only tool that passes goes live at once (find_tools finds it from then on); one that changes things waits
         for the user's OK (approve / reject).
  help   the teacher answers (an explanation, a piece of code, a plan): the answer is kept and said in the chat.

The teacher is Claude for now, run headless with no tools of its own (it reads the request and writes text; it
cannot touch this PC), the way the nightly lesson writer runs (scripts/teach_night.py). Later it can be any smarter
model. At most MAX_PER_DAY requests a day, and the same need is not asked twice while it is open.
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from . import plugins

log = logging.getLogger(__name__)

ATTEMPTS = 3
MAX_PER_DAY = 6
TEACHER_TIMEOUT_S = 1800
CLAUDE = Path.home() / ".local" / "bin" / ("claude.exe" if os.name == "nt" else "claude")
NO_TOOLS = "Bash,Edit,Write,Read,Glob,Grep,WebFetch,WebSearch,NotebookEdit,Agent,Task"

TOOL_PROMPT = """You are the teacher of Somni, a small home assistant (a 4B model) on the user's Windows PC. Somni could \
not do something and asked you for a new tool. Write it.

What Somni needs: {need}
What the user said, if this came from a request: {context}
Tools Somni already has: {have}

The tool is ONE Python file in this exact form:

    NAME = "snake_case_name"           # 3-40 characters, not one of the tools above
    TITLE = "Short title"
    DESCRIPTION = "What it does and when to use it; this is what Somni reads to pick it."
    PARAMETERS = {{"type": "object", "properties": {{...}}, "required": [...]}}   # JSON schema
    ACTS = False                       # True only if it changes anything outside itself
    TAGS = ("words", "a", "request", "for", "it", "would", "use")
    HOSTS = ()                         # only if it reads the web: the host names it opens, e.g. ("api.weather.gov",)
    TESTS = [{{"args": {{...}}, "expect": {{"key": value}}}}, ...]   # or "expect_keys": [...], or "expect_error": True
    def run(args: dict) -> dict:
        ...

Rules:
- Only constants, imports and definitions at the top level. NAME, TITLE, DESCRIPTION, PARAMETERS, ACTS, TAGS and TESTS
  are plain literal values.
- run gets the arguments as a dict and returns a dict of plain JSON values that answer the request. On bad input raise
  ValueError with a short plain message.
- Python standard library only (no pip packages). It runs alone in its own process with no access to Somni.
- To be usable at once it must be read-only: ACTS = False, imports only from: {safe}; no open(), exec, eval or
  __import__; the web may be read with urllib.request GET only, and only from the hosts listed in HOSTS (any other is
  refused when it runs). A tool that changes things (files, devices, messages,
  posting to the web) is allowed but waits for the user's OK.
- At least 3 TESTS that run offline and quickly, covering normal use and one bad input (expect_error).
- No API keys, passwords or accounts. If the need cannot be met that way (it needs hardware, an account, or a service
  Somni has no access to), reply with one line: CANNOT: the reason.

Reply with the file in one ```python block and nothing else."""

FIX_PROMPT = """The tool you wrote has problems:
{problems}

Here it is again:
```python
{code}
```
Fix it and reply with the whole file in one ```python block and nothing else."""

HELP_PROMPT = """You are the teacher of Somni, a small home assistant (a 4B model) on the user's Windows PC. Somni \
asked you for help with something it could not do well itself. Answer so that Somni can pass it on to the user: plain, \
complete, and as short as the task allows. Put any code in a fenced block.

What Somni needs: {need}
What the user said, if this came from a request: {context}"""


PROBLEM_PROMPT = """You are the teacher of Somni, a small model (9B) living on the user's Windows PC. Somni got stuck \
working out why something is wrong or unknown, and asked you to show it how to reason it out. You cannot run anything \
yourself; Somni will carry out the checks. Teach the way of thinking, not only the answer:

1. What the evidence so far already rules in or out.
2. The likely causes, most likely first, and for each the one check that would confirm or rule it out.
3. Those checks in order, as Somni's own tools, each with what each possible result would mean.
4. When to stop and tell the user, or ask them for something only they can do.

Somni's tools for looking into things: run_check (one read-only command: ping, ipconfig, arp -a, netsh wlan show ..., \
nslookup, tracert, tasklist, VBoxManage showvminfo, or a PowerShell Get-/Test-/Resolve- cmdlet such as Get-WinEvent, \
Get-NetIPAddress, Get-PnpDevice, Test-Connection), diagnose (camera, microphone, home_assistant, recent_errors), \
home_states, devices_find, system_status, web_search, web_read. Plain words, short; no more than 300 words.

What Somni could not work out: {need}
What it did so far: {context}"""


WORK_PROMPT = """You are the teacher of Somni, a small home assistant (a 4B model) on the user's Windows PC. Somni \
asked you to do a piece of work it cannot do well itself. You are working in Somni's workspace folder (the current \
folder): write the result there as files (code, documents, notes), organised in a folder named for the task, with a \
short README.md saying what is there and how to use it. You can read and write files here and read the web; you \
cannot run programs. When you are done, reply with a summary of a few sentences for Somni to tell the user, naming the \
files.

What Somni needs: {need}
What the user said, if this came from a request: {context}"""


LESSONS_PROMPT = """You are the teacher of Somni, a small home assistant (a 4B model). You just gave it a new tool; now \
write the lessons it practises with, so it learns when and how to use it. It learns from many different forms of a \
skill, not one phrasing.

The tool:
  name: {name}
  description: {description}
  parameters: {parameters}
Example results it returns: {examples}

Write at least {min_lessons} lessons as a JSON list. Each lesson:
  {{"id": "T-{name}-<short-slug>", "house": "teach", "form": "<form>",
    "asks": ["the user's request", "the same request worded differently"],
    "steps": [{{"call": "find_tools", "args": {{"need": "a few words for what is needed"}}}},
              {{"call": "{name}", "args": {{...}}}},
              "The reply to the user, using the tool's result, in plain words"],
    "goal": {{"calls_include": ["{name}"], "reply_has_any": ["words or numbers the right reply must contain"]}}}}

Forms, and how many of each:
  "do"        (at least 6) the user asks plainly; varied wording, numbers and cases
  "followup"  (at least 2) add "history": [{{"role": "user", "content": "..."}}, {{"role": "assistant", "content": \
"..."}}] of an earlier exchange this request builds on ("and in grams?", "what about two of them?")
  "fails"     (at least 2) a request the tool cannot do (bad or impossible input): it is called, returns an error, and \
the reply says plainly what was wrong; goal {{"calls_include": ["{name}"], "reply_has_any": [...]}}
  "no-tool"   (at least 2) a request that sounds related but needs no tool (a general question about the topic); \
steps are just the reply; goal {{"reply_has_any": [...]}} (no calls_include)

Rules: the args must match the parameters exactly; reply_has_any words must be ones the reply will really contain \
given the tool's real result (work the numbers out); every ask is different; no personal data. Reply with the JSON \
list in one ```json block and nothing else."""

MIN_LESSONS = 12
LESSON_FORMS = {"do": 6, "followup": 2, "fails": 2, "no-tool": 2}
LESSON_GOAL_KEYS = {"calls_include", "reply_has", "reply_has_any", "reply_short", "quiet", "unchanged"}


def lesson_problems(rows, name: str) -> list[str]:
    """What is wrong with the lessons the teacher wrote for a tool (scripts/teach.py checks them again when run)."""
    if not isinstance(rows, list):
        return ["the lessons must be a JSON list"]
    out, asks, forms = [], set(), {}
    for i, r in enumerate(rows):
        where = f"lesson {i + 1} ({r.get('id', '?') if isinstance(r, dict) else '?'})"
        if not isinstance(r, dict):
            out.append(f"{where}: not an object")
            continue
        if not (isinstance(r.get("asks"), list) and len(r["asks"]) >= 2 and all(isinstance(a, str) for a in r["asks"])):
            out.append(f"{where}: asks must be at least 2 requests")
        for a in r.get("asks") or []:
            if str(a).lower().strip() in asks:
                out.append(f"{where}: the request {a!r} is used twice")
            asks.add(str(a).lower().strip())
        steps = r.get("steps")
        if not isinstance(steps, list) or not steps or not isinstance(steps[-1], str):
            out.append(f"{where}: steps must end with the reply text")
        goal = r.get("goal")
        if not isinstance(goal, dict) or not goal or set(goal) - LESSON_GOAL_KEYS:
            out.append(f"{where}: goal keys must be from {sorted(LESSON_GOAL_KEYS)}")
        form = r.get("form", "")
        forms[form] = forms.get(form, 0) + 1
        calls = [s.get("call") for s in steps or [] if isinstance(s, dict)]
        if form != "no-tool" and name not in calls:
            out.append(f"{where}: it never calls {name}")
        if calls and calls[0] != "find_tools":
            out.append(f"{where}: the first call must be find_tools (that is how Somni finds the tool)")
        if form == "no-tool" and calls:
            out.append(f"{where}: a no-tool lesson calls nothing")
        reply = steps[-1] if isinstance(steps, list) and steps and isinstance(steps[-1], str) else ""
        want = (goal or {}).get("reply_has_any") if isinstance(goal, dict) else None
        if want and not any(str(w).lower() in reply.lower() for w in want):
            out.append(f"{where}: its own reply has none of reply_has_any")
    if len(rows) < MIN_LESSONS:
        out.append(f"only {len(rows)} lessons; at least {MIN_LESSONS}")
    for form, n in LESSON_FORMS.items():
        if forms.get(form, 0) < n:
            out.append(f"{forms.get(form, 0)} lessons of form {form!r}; at least {n}")
    return out


def json_block(text: str):
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.S)
    try:
        return json.loads(m.group(1) if m else text)
    except (ValueError, TypeError):
        return None


def claude_text(prompt: str) -> str:
    """The teacher: Claude headless, with no tools of its own."""
    r = subprocess.run([str(CLAUDE), "-p", "--output-format", "text", "--disallowedTools", NO_TOOLS], input=prompt,
                       capture_output=True, text=True, encoding="utf-8", timeout=TEACHER_TIMEOUT_S, check=False,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode != 0:
        raise RuntimeError(f"the teacher did not answer (exit {r.returncode}): {(r.stderr or r.stdout)[:300]}")
    return r.stdout


WORK_TOOLS = "Read,Write,Edit,Glob,Grep,WebFetch,WebSearch"
NOT_FOR_WORK = "Bash,NotebookEdit,Agent,Task"


def claude_work(prompt: str, folder: Path) -> str:
    """The teacher with hands, for a piece of work (2026-12-03, the user: long tasks like coding go to the teacher and
    come back as files): Claude headless in Somni's workspace, with file tools and the web, never running programs.
    Edits are allowed in the workspace only (Claude Code keeps edits to its working folder)."""
    folder.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([str(CLAUDE), "-p", "--output-format", "text", "--permission-mode", "acceptEdits",
                        "--allowedTools", WORK_TOOLS, "--disallowedTools", NOT_FOR_WORK], input=prompt,
                       capture_output=True, text=True, encoding="utf-8", timeout=TEACHER_TIMEOUT_S, check=False,
                       cwd=str(folder), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode != 0:
        raise RuntimeError(f"the teacher did not finish (exit {r.returncode}): {(r.stderr or r.stdout)[:300]}")
    return r.stdout


def python_block(text: str) -> str | None:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return m.group(1) if m else None


class Workshop:
    def __init__(self, home: Path, say: Callable[[str], None] = lambda text: None,
                 teacher: Callable[[str], str] = claude_text, clock=time.time, max_per_day: int = MAX_PER_DAY,
                 worker: Callable[[str, Path], str] = claude_work) -> None:
        self.home, self.say, self.teacher, self.clock, self.max_per_day = Path(home), say, teacher, clock, max_per_day
        self.worker = worker
        self.on_problem: Callable[[dict], None] | None = None     # the mind, told of the teacher's reasoning
        self.workspace = self.home / "workspace"
        self.requests_dir = self.home / "teacher" / "requests"
        self.tools_dir = self.home / "tools"
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------ requests
    def _save(self, req: dict) -> None:
        self.requests_dir.mkdir(parents=True, exist_ok=True)
        (self.requests_dir / f"{req['id']}.json").write_text(json.dumps(req, indent=1, ensure_ascii=False),
                                                             encoding="utf-8")

    def requests(self) -> list[dict]:
        out = []
        for f in sorted(self.requests_dir.glob("*.json")) if self.requests_dir.exists() else []:
            try:
                out.append(json.loads(f.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return sorted(out, key=lambda r: r.get("created", 0))

    def ask(self, need: str, kind: str = "tool", context: str = "") -> dict:
        """Somni's request (the ask_teacher tool). Returns what to tell the user."""
        need = " ".join(str(need).split())[:600]
        kind = kind if kind in ("tool", "help", "work", "problem") else "tool"
        if len(need) < 8:
            raise ValueError("say in a sentence what is needed")
        with self._lock:
            reqs = self.requests()
            same = next((r for r in reqs if r["need"].lower() == need.lower()
                         and r["status"] in ("queued", "working", "waiting_ok")), None)
            if same is not None:
                return {"asked": False, "id": same["id"], "status": same["status"],
                        "note": "the teacher is already working on this"}
            today = time.strftime("%Y-%m-%d", time.localtime(self.clock()))
            if sum(1 for r in reqs if r.get("day") == today) >= self.max_per_day:
                return {"asked": False, "note": f"the teacher takes {self.max_per_day} requests a day; ask again "
                                                f"tomorrow"}
            req = {"id": uuid.uuid4().hex[:8], "kind": kind, "need": need, "context": str(context)[:600],
                   "status": "queued", "created": self.clock(), "day": today, "log": []}
            self._save(req)
        self._wake.set()
        what = {"tool": "a new tool for this", "help": "help with this", "work": "this work (files in my workspace)",
                "problem": "how to work this out"}[kind]
        return {"asked": True, "id": req["id"],
                "note": f"the teacher is working on {what} in the background (it can take several minutes); tell "
                        "the user, and that you will say when it is done"}

    # ------------------------------------------------------------ the work
    def work_once(self) -> dict | None:
        req = next((r for r in self.requests() if r["status"] == "queued"), None)
        if req is None:
            return self._lessons_due()
        req["status"] = "working"
        self._save(req)
        try:
            {"tool": self._build, "help": self._help, "work": self._work,
             "problem": self._problem}.get(req["kind"], self._help)(req)
        except Exception as exc:
            log.exception("the teacher's work failed")
            req["status"], req["error"] = "failed", f"{type(exc).__name__}: {exc}"[:400]
            self.say(f"The teacher could not finish \"{req['need'][:120]}\" ({req['error'][:160]}).")
        req["finished"] = self.clock()
        self._save(req)
        return req

    def _help(self, req: dict) -> None:
        text = self.teacher(HELP_PROMPT.format(need=req["need"], context=req["context"] or "(none)")).strip()
        req["status"], req["answer"] = "answered", text
        short = text if len(text) <= 900 else text[:900].rsplit(" ", 1)[0] + " ..."
        self.say(f"The teacher answered \"{req['need'][:120]}\":\n\n{short}")

    def _problem(self, req: dict) -> None:
        """Somni was stuck working something out: the teacher's reasoning goes back to it (its goal is worked on again
        with it, mind/loop.problem_answered) and is kept beside Somni's own attempt as a lesson
        (<home>/teacher/problems/<id>.json): the attempt and how to reason it out, for training."""
        text = self.teacher(PROBLEM_PROMPT.format(need=req["need"], context=req["context"] or "(nothing yet)")).strip()
        req["status"], req["answer"] = "answered", text
        folder = self.home / "teacher" / "problems"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{req['id']}.json").write_text(json.dumps(
            {"id": req["id"], "problem": req["need"], "somni_tried": req["context"], "teacher": text,
             "created": req["created"]}, indent=1, ensure_ascii=False), encoding="utf-8")
        if self.on_problem is not None:
            try:
                self.on_problem(req)
            except Exception:
                log.exception("the mind could not take the teacher's answer")
        short = text if len(text) <= 600 else text[:600].rsplit(" ", 1)[0] + " ..."
        self.say(f"The teacher showed me how to work out \"{req['need'][:120]}\":\n\n{short}")

    def _work(self, req: dict) -> None:
        before = {p for p in self.workspace.rglob("*") if p.is_file()} if self.workspace.exists() else set()
        text = self.worker(WORK_PROMPT.format(need=req["need"], context=req["context"] or "(none)"),
                           self.workspace).strip()
        made = sorted(str(p.relative_to(self.workspace)) for p in self.workspace.rglob("*")
                      if p.is_file() and p not in before)
        req["status"], req["answer"], req["files"] = "done", text, made
        short = text if len(text) <= 900 else text[:900].rsplit(" ", 1)[0] + " ..."
        self.say(f"The teacher finished \"{req['need'][:120]}\"" + (f" ({len(made)} new files in my workspace)"
                                                                       if made else "") + f":\n\n{short}")

    def _taken(self) -> set[str]:
        from ..tools.catalog import BY_NAME
        names = set(BY_NAME)
        for folder in self.tools_dir.glob("*/") if self.tools_dir.exists() else []:
            m = plugins.manifest_of(folder)
            if m and m.get("status") in ("live", "waiting_ok"):
                names.add(m["name"])
        return names

    def _build(self, req: dict) -> None:
        from ..tools.catalog import BY_NAME
        have = ", ".join(sorted(n for n in BY_NAME if not n.startswith("_")))
        text = self.teacher(TOOL_PROMPT.format(need=req["need"], context=req["context"] or "(none)", have=have,
                                               safe=", ".join(sorted(plugins.SAFE_IMPORTS))))
        for attempt in range(1, ATTEMPTS + 1):
            if re.match(r"\s*CANNOT:", text):
                req["status"], req["answer"] = "cannot", text.strip()[:400]
                self.say(f"The teacher says Somni cannot get a tool for \"{req['need'][:120]}\": "
                         f"{text.strip()[7:300].strip()}")
                return
            code = python_block(text)
            if code is None:
                problems = ["the reply had no ```python block"]
                code = text
            else:
                problems = self._check(code, req)
            req["log"].append({"attempt": attempt, "problems": problems})
            self._save(req)
            if not problems:
                return
            if attempt < ATTEMPTS:
                text = self.teacher(FIX_PROMPT.format(problems="\n".join(f"- {p}" for p in problems), code=code))
        req["status"] = "failed"
        req["error"] = "; ".join(req["log"][-1]["problems"])[:400]
        self.say(f"The teacher tried {ATTEMPTS} times but could not make a working tool for \"{req['need'][:120]}\".")

    def _check(self, code: str, req: dict) -> list[str]:
        """[] when the tool was kept (live, or waiting for the user's OK); otherwise what is wrong with it."""
        problems, manifest, found = plugins.keep(code, self.tools_dir, self._taken(),
                                                 {"request": req["id"], "need": req["need"]}, self.clock)
        if problems:
            return problems
        req["tool"] = manifest["name"]
        path = self.tools_dir / manifest["name"] / "tool.py"
        if found.read_only:
            req["status"] = "live"
            self.say(f"I have a new tool from the teacher: {manifest['title']} ({manifest['description']}) "
                     f"It passed its {manifest['tests']['total']} tests and only reads, so I can use it now.")
        else:
            req["status"] = "waiting_ok"
            self.say(f"The teacher wrote me a tool, {manifest['title']}: {manifest['description']} It passed its "
                     f"{manifest['tests']['total']} tests, but {'; '.join(found.acting)}, so it needs your OK before "
                     f"I use it (its code is in {path}).")
        return []

    # ------------------------------------------------------------ lessons for a new tool
    def _lessons_due(self) -> dict | None:
        """A live tool with no lessons yet: the teacher writes them (once per tool; a failure is not retried)."""
        for folder in sorted(self.tools_dir.glob("*/")) if self.tools_dir.exists() else []:
            m = plugins.manifest_of(folder)
            if m and m.get("status") == "live" and "lessons" not in m:
                m["lessons"] = self._write_lessons(m, folder / "tool.py")
                (folder / "manifest.json").write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")
                return {"lessons_for": m["name"], "lessons": m["lessons"]}
        return None

    def _write_lessons(self, m: dict, path: Path) -> dict:
        """The teacher's lessons for a tool, checked, in <home>/teacher/lessons/<name>.json (scripts/teach.py
        --lessons runs them in the practice house; training on them is the next practice run)."""
        examples = []
        try:
            tests = plugins.inspect(path.read_text(encoding="utf-8")).meta.get("TESTS") or []   # plain values
            for case in tests[:3]:
                examples.append({"args": case["args"], "returns": plugins.call(path, case["args"])})
        except Exception:
            log.exception("could not run the tool's examples")
        prompt = LESSONS_PROMPT.format(name=m["name"], description=m["description"],
                                       parameters=json.dumps(m["parameters"]), min_lessons=MIN_LESSONS,
                                       examples=json.dumps(examples, default=str)[:3000])
        try:
            rows = json_block(self.teacher(prompt))
            problems = lesson_problems(rows, m["name"])
            if problems:
                rows = json_block(self.teacher(prompt + "\n\nYour last lessons had these problems; write them all "
                                               "again without them:\n" + "\n".join(f"- {p}" for p in problems[:30])))
                problems = lesson_problems(rows, m["name"])
        except Exception as exc:
            log.warning("the teacher could not write lessons for %s: %s", m["name"], exc)
            return {"count": 0, "problems": [f"{type(exc).__name__}: {exc}"[:300]]}
        if problems:
            return {"count": 0, "problems": problems[:20]}
        out = self.home / "teacher" / "lessons" / f"{m['name']}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
        return {"count": len(rows), "file": str(out)}

    # ------------------------------------------------------------ the user's say
    def approve(self, name: str) -> dict:
        folder = self.tools_dir / name
        m = plugins.manifest_of(folder)
        if m is None or m.get("status") != "waiting_ok":
            raise ValueError(f"no tool called {name} is waiting for an OK")
        m["status"], m["approved"] = "live", self.clock()
        (folder / "manifest.json").write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")
        plugins.register(plugins.as_tool(m, folder / "tool.py"))
        self._set_request(m.get("request"), "live")
        self._wake.set()                              # its lessons are written next
        return m

    def reject(self, name: str) -> dict:
        folder = self.tools_dir / name
        m = plugins.manifest_of(folder)
        if m is None:
            raise ValueError(f"no tool called {name}")
        m["status"], m["rejected"] = "rejected", self.clock()
        (folder / "manifest.json").write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")
        plugins.unregister(name)
        self._set_request(m.get("request"), "rejected")
        return m

    def _set_request(self, req_id: str | None, status: str) -> None:
        for r in self.requests():
            if r["id"] == req_id:
                r["status"] = status
                self._save(r)

    # ------------------------------------------------------------ background
    def start(self) -> None:
        plugins.load_live(self.tools_dir)
        for r in self.requests():                     # work cut off by a restart is picked up again
            if r["status"] == "working":
                r["status"] = "queued"
                self._save(r)
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="somni-teacher", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(60.0)
            self._wake.clear()
            while not self._stop.is_set():
                try:
                    if self.work_once() is None:
                        break
                except Exception:
                    log.exception("the teacher's workshop failed")
                    break
