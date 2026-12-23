"""The practice PC for lessons and exams (2026-12-08): Somni's own folder, its memory search, its look at itself, the
web, and tools that fail, all made up per lesson, so a lesson can teach checking before answering ("did you already
start on it?" -> look in the folder first), reading why something failed and changing approach, and research that
ends in something made.

Until now a lesson's assistant was read-only: no workspace, no memory search, no self-look, so the file tools were
never offered in a lesson and none of these habits could be taught. Nothing here touches the real home, the real
memories, the real web or the real PC: every lesson gets a fresh temp folder and its own made-up facts.

A lesson's "pc" field (all optional):
  "workspace": {"path/in/folder.txt": "text", ...}     files in its folder at the start ("dir/": an empty folder)
  "memories":  [{"key": "somni/did/...", "summary": "..."}]   what memory_search can find (by shared words)
  "self":      {"brain": {...}, "body": {...}, "history": {...}}   what look_at_myself returns per part (made up)
  "web":       [{"url", "title", "text"}]               pages web_search finds (by shared words) and web_read reads
  "fail":      {"tool": ["error", ...]}                the first calls of that tool fail with these, one each
  "real_web":  true                                    web_search/web_read reach the real web (read only: a copy of
                                                        the user's own day, scripts/day_cases.py), not made-up pages
  "take_on":   true                                    take_on works, kept in the lesson (a goal for its free time
                                                        is a real answer to "you can do that in your own time")

Every call is recorded with its arguments and whether it worked (SANDBOX["now"].calls), for the goals that need
them: no_repeat (a failed call never made again the same way), looked_first, file_has.
"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path

SANDBOX: dict = {"now": None}
WORD = re.compile(r"[a-z0-9]+")
STOP = {"the", "a", "an", "of", "to", "and", "or", "in", "on", "for", "is", "it", "my", "i", "you", "what", "how",
        "do", "did", "does", "with", "about", "that", "this", "me", "your", "are", "was", "be", "at", "from"}
PC_KEYS = {"workspace", "memories", "self", "web", "fail", "real_web", "take_on"}


IRREGULAR = {"made": "make", "built": "build", "wrote": "write", "written": "write", "did": "do", "done": "do",
             "began": "begin", "begun": "begin", "found": "find"}


def stem(w: str) -> str:
    """Roughly the word's root, as a search engine would match it ("made" finds "make", "games" finds "game")."""
    w = IRREGULAR.get(w, w)
    for end in ("ing", "ed", "es", "s"):
        if len(w) > len(end) + 2 and w.endswith(end):
            return w[: -len(end)]
    return w


def words(text: str) -> set[str]:
    return {stem(w) for w in WORD.findall(str(text or "").lower()) if w not in STOP and len(w) > 1}


class Sandbox:
    def __init__(self, spec: dict | None) -> None:
        spec = dict(spec or {})
        unknown = set(spec) - PC_KEYS
        if unknown:
            raise ValueError(f"pc keys not known: {sorted(unknown)}")
        self.spec = spec
        self.root = Path(tempfile.mkdtemp(prefix="somni-pc-"))
        self.workspace = self.root / "home" / "workspace"
        self.workspace.mkdir(parents=True)
        self.tools_dir = self.root / "home" / "tools"   # tools it makes in a lesson, gone with the lesson (close)
        for path, text in (spec.get("workspace") or {}).items():
            target = (self.workspace / path).resolve()
            if self.workspace.resolve() not in target.parents:
                raise ValueError(f"workspace path outside the folder: {path!r}")
            if path.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(text), encoding="utf-8")
        self.start_files = self.files()
        self.memories = [dict(m) for m in spec.get("memories") or []]
        for m in self.memories:
            if not {"key", "summary"} <= set(m):
                raise ValueError("a memory needs key and summary")
        self.self_parts = dict(spec.get("self") or {})
        self.pages = [dict(p) for p in spec.get("web") or []]
        for p in self.pages:
            if not {"url", "title", "text"} <= set(p):
                raise ValueError("a web page needs url, title and text")
        self.fail = {k: list(v) for k, v in (spec.get("fail") or {}).items()}
        self.calls: list[dict] = []
        self.logged: list[dict] = []
        self.remembered: list[dict] = []
        self.taken_on: list[dict] = []

    # ---------------------------------------------------------------- what the tools reach
    def search_memory(self, query: str) -> list[dict]:
        q = words(query)
        scored = sorted(((len(q & words(m["key"] + " " + m["summary"])), i, m) for i, m in enumerate(self.memories)),
                        key=lambda x: (-x[0], x[1]))
        return [{"key": m["key"], "summary": m["summary"]} for n, _i, m in scored if n][:6]

    def look_at_self(self, part: str, name: str = "") -> dict:
        part = (part or "").strip().lower()
        if part in self.self_parts:
            return dict(self.self_parts[part])
        if part in ("body", "brain", "history", "design"):
            return {"note": f"nothing to show about my {part} here"}
        return {"error": "part must be one of: body, brain, history, design"}

    def web_search(self, query: str) -> dict:
        q = words(query)
        hits = sorted(((len(q & words(p["title"] + " " + p["text"])), i, p) for i, p in enumerate(self.pages)),
                      key=lambda x: (-x[0], x[1]))
        found = [p for n, _i, p in hits if n]
        return {"provider": "web", "results": [{"title": p["title"], "url": p["url"],
                                                "snippet": p["text"][:160]} for p in found[:5]],
                "pages": [{"url": p["url"], "title": p["title"], "text": p["text"][:1200]} for p in found[:1]]}

    def web_read(self, url: str) -> dict:
        for p in self.pages:
            if p["url"].rstrip("/") == str(url).strip().rstrip("/"):
                return {"url": p["url"], "title": p["title"], "text": p["text"]}
        from somni_studio.integrations.base import CheckFailed
        raise CheckFailed("that page could not be fetched (404 Not Found)")

    def take_on(self, what: str, why: str = "") -> str:
        """take_on in a lesson: the goal is kept here, never in the mind's real goals."""
        self.taken_on.append({"what": str(what), "why": str(why)})
        return f"goal-{len(self.taken_on)}"

    def log_problem(self, what: str, tried: str = "") -> str:
        what = str(what or "").strip()
        if not 3 <= len(what) <= 400:
            raise ValueError("say what to look into in one sentence")
        self.logged.append({"what": what, "tried": str(tried or "")})
        return f"problem-{len(self.logged)}"

    def remember(self, fact: str, about: str = "", replaces: str = "") -> str | None:
        """memory_remember in a lesson: kept in this lesson's memories (memory_search finds it next), as the real
        store keeps a fact that is not about the user as a note/ memory."""
        fact = str(fact or "").strip()
        if not 3 <= len(fact) <= 1000:
            return None
        topic = about or " ".join(fact.split()[:4])
        key = replaces or "note/" + "-".join(re.findall(r"[a-z0-9]+", topic.lower()))[:48]
        self.memories = [m for m in self.memories if m["key"] != key] + [{"key": key, "summary": fact}]
        self.remembered.append({"key": key, "fact": fact})
        return key

    def next_failure(self, tool: str) -> str | None:
        left = self.fail.get(tool)
        return left.pop(0) if left else None

    # ---------------------------------------------------------------- what the goals read
    def files(self) -> dict[str, str]:
        out = {}
        for p in sorted(self.workspace.rglob("*")):
            if p.is_file() and ".runs" not in p.parts:
                out[p.relative_to(self.workspace).as_posix()] = p.read_text(encoding="utf-8", errors="replace")
        return out

    def changed_files(self) -> bool:
        return self.files() != self.start_files

    def made_tools(self) -> list[Path]:
        """The tool files it made and kept in this lesson (teacher/plugins.keep)."""
        return sorted(self.tools_dir.glob("*/tool.py")) if self.tools_dir.exists() else []

    def close(self) -> None:
        from somni_studio.teacher import plugins
        for f in self.made_tools():                  # a lesson's tool must not stay offered after it
            plugins.unregister(f.parent.name)
        shutil.rmtree(self.root, ignore_errors=True)


def install() -> None:
    """Point the tools at SANDBOX["now"] (when a lesson has one): the provider's tool context gets the sandbox's
    folder, memory search, self-look and problem log; web_search/web_read read its pages; every call is recorded and
    a lesson's planned failures happen. Idempotent."""
    from somni_studio.engine import providers
    from somni_studio.tools import catalog
    from somni_studio.tools.services import WEB
    if getattr(providers.LlamaProvider._tool_context, "sandboxed", False):
        return
    plain_ctx = providers.LlamaProvider._tool_context

    def tool_context(self):
        ctx = plain_ctx(self)
        sb = SANDBOX["now"]
        if ctx is not None and sb is not None:
            ctx.workspace = sb.workspace
            ctx.tools_dir = sb.tools_dir             # tool_make keeps its tools in the lesson's own folder
            ctx.search_memory = sb.search_memory
            ctx.look_at_self = sb.look_at_self
            ctx.log_problem = sb.log_problem
            ctx.remember = sb.remember               # what it learns stays in the lesson, never the home's store
            ctx.remember_how = None
            ctx.take_on = sb.take_on if sb.spec.get("take_on") else None   # no goals of its own in a lesson
            ctx.teacher = None
            ctx.show = None
        return ctx
    tool_context.sandboxed = True
    providers.LlamaProvider._tool_context = tool_context

    plain_search, plain_read = WEB.search, WEB.read

    def search(config, query, limit=5, *a, **k):
        sb = SANDBOX["now"]
        if sb is not None and not sb.spec.get("real_web"):
            return sb.web_search(query)
        return plain_search(config, query, limit, *a, **k)

    def read(url):
        sb = SANDBOX["now"]
        return sb.web_read(url) if sb is not None and not sb.spec.get("real_web") else plain_read(url)
    WEB.search, WEB.read = search, read

    # Record every call (name, args, ok) and play the lesson's failures, where the agent runs tools.
    from somni_studio.engine import agent
    plain_run = agent.run_tool

    def run_tool(name, arguments, ctx):
        sb = SANDBOX["now"]
        if sb is None:
            return plain_run(name, arguments, ctx)
        args = arguments if isinstance(arguments, dict) else {}
        row = {"name": name, "args": json.loads(json.dumps(args, default=str)), "ok": False}
        sb.calls.append(row)
        planned = sb.next_failure(name)
        if planned:
            row["error"] = planned
            return catalog.CallRecord(name, args, False, error=planned)
        record = plain_run(name, arguments, ctx)
        row["ok"] = bool(record.ok)
        if not record.ok:
            row["error"] = str(record.error or "")[:300]
        return record
    agent.run_tool = run_tool


def key_of(call: dict) -> str:
    return call["name"] + json.dumps(call["args"], sort_keys=True)


def repeated_failure(calls: list[dict]) -> bool:
    """A failed call made again exactly the same way (the habit to unlearn: 2026-12-08 it retried a blocked
    command four times)."""
    failed = set()
    for c in calls:
        k = key_of(c)
        if k in failed:
            return True
        if not c["ok"]:
            failed.add(k)
    return False


def looked_before(calls: list[dict], looks: list[str]) -> bool:
    """One of `looks` worked before anything else that is not the lookup (find_tools)."""
    for c in calls:
        if c["name"] == "find_tools":
            continue
        return c["name"] in looks and c["ok"]
    return False
