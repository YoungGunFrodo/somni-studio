"""Tools the teacher wrote (the user, 2026-11-30: "it can ask the teacher for help on hard problems that can be done in
the background like coding or making new tools to call ... it could rapidly expand its capabilities").

A tool is one Python file, <home>/tools/<name>/tool.py, with literal values the code below reads without running it:

    NAME = "unit_convert"                # snake_case, not a tool Somni already has
    TITLE = "Convert units"
    DESCRIPTION = "..."                  # what the model reads, as for every tool
    PARAMETERS = {...}                   # JSON schema of the arguments
    ACTS = False                         # True if it changes anything outside itself
    TAGS = ("convert", "units")          # words a request for it would use
    TESTS = [{"args": {...}, "expect": {...}}, ...]   # or "expect_keys": [...], or "expect_error": True
    def run(args: dict) -> dict: ...

It runs in its own process (runner.py, python -I), for its tests and for every call, never inside Studio.
Read-only, and so live as soon as its tests pass (the user's choice, 2026-11-30: "Read-only tools go live alone"),
means: ACTS is False, it imports only SAFE_IMPORTS, opens no file, runs no code from text, and reads the web with GET
only, from the hosts it declares (HOSTS = ("api.example.com",); runner.py refuses any other, so what a tool is given
cannot be sent to an address of its own choosing). Anything else waits for the user's OK. The check is of the code as written (ast), not of what it says it does.
"""
from __future__ import annotations

import ast
import json
import logging
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

RUNNER = Path(__file__).with_name("runner.py")
CALL_TIMEOUT_S = 60
TEST_TIMEOUT_S = 180
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,39}$")
REQUIRED = ("NAME", "TITLE", "DESCRIPTION", "PARAMETERS", "ACTS", "TESTS")
MIN_TESTS = 2
# The form, shown to the model in tool_make and with a file that does not parse or misses a part (2026-12-23: Somni
# wrote "NAME: GameDevHelper" like a form, from a description that named the parts but not their Python shape).
TOOL_FORM = (
    'NAME = "word_count"\n'
    'TITLE = "Count words"\n'
    'DESCRIPTION = "How many words a text has."\n'
    'PARAMETERS = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}\n'
    'ACTS = False\n'
    'TAGS = ("words", "count")\n'
    'TESTS = [{"args": {"text": "a b c"}, "expect": {"words": 3}}, {"args": {"text": ""}, "expect": {"words": 0}}]\n'
    'def run(args):\n'
    '    return {"words": len(args["text"].split())}')
SAFE_IMPORTS = {"math", "cmath", "statistics", "decimal", "fractions", "random", "datetime", "time", "calendar",
                "zoneinfo", "re", "json", "string", "textwrap", "unicodedata", "difflib", "itertools", "functools",
                "collections", "operator", "heapq", "bisect", "typing", "dataclasses", "enum", "hashlib", "base64",
                "html", "urllib", "xml", "csv", "uuid", "colorsys", "ipaddress"}
NOT_READ_ONLY_CALLS = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "setattr",
                       "delattr", "globals", "vars", "memoryview",
                       # 2026-11-30 review: reach anything by a name made at run time; write a file without open();
                       # read any file on the disk (xml.etree's parse takes a path)
                       "getattr", "urlretrieve", "parse", "iterparse",
                       # a name in a string reached, or a string run as code (an annotation evaluated)
                       "attrgetter", "methodcaller", "get_type_hints"}
NEVER = re.compile(r"__(subclasses|globals|builtins|code|closure|mro|bases|loader|spec|import)__")


@dataclass
class Inspection:
    meta: dict = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)     # it cannot be a tool as written
    acting: list[str] = field(default_factory=list)       # why it is not read-only (needs the user's OK)

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def read_only(self) -> bool:
        return self.ok and not self.acting


def inspect(code: str, taken: set[str] = frozenset()) -> Inspection:
    """Read a tool's file without running it: its declared values, what is wrong with it, and whether it acts."""
    out = Inspection()
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        out.problems.append(f"it does not parse: {exc}")
        return out
    if NEVER.search(code):
        out.problems.append("it reaches into Python's internals (__globals__, __subclasses__ ...)")
    run = None
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue                                              # a docstring
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            if isinstance(node, ast.FunctionDef) and node.name == "run":
                run = node
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [t.id for t in targets if isinstance(t, ast.Name)]
            if any(n in REQUIRED + ("TAGS", "HOSTS") for n in names):
                try:
                    out.meta[names[0]] = ast.literal_eval(node.value)
                except ValueError:
                    out.problems.append(f"{names[0]} must be a plain value (no code)")
            continue
        out.problems.append(f"line {node.lineno}: only imports, constants and definitions at the top level")
    for key in REQUIRED:
        if key not in out.meta:
            out.problems.append(f"{key} is missing")
    if run is None or len(run.args.args) != 1:
        out.problems.append("there must be a function run(args) taking one dict")
    name = str(out.meta.get("NAME", ""))
    if name and not NAME_RE.match(name):
        out.problems.append(f"NAME {name!r} must be snake_case, 3-40 characters")
    if name in taken:
        out.problems.append(f"there is already a tool called {name}")
    if "PARAMETERS" in out.meta and not (isinstance(out.meta["PARAMETERS"], dict)
                                         and out.meta["PARAMETERS"].get("type") == "object"):
        out.problems.append("PARAMETERS must be a JSON schema with type object")
    tests = out.meta.get("TESTS")
    if "TESTS" in out.meta and (not isinstance(tests, list) or len(tests) < MIN_TESTS
                                or not all(isinstance(t, dict) and isinstance(t.get("args"), dict) for t in tests)):
        out.problems.append(f"TESTS must be a list of at least {MIN_TESTS} cases, each with args")
    hosts = out.meta.get("HOSTS", ())
    if not (isinstance(hosts, (tuple, list)) and all(isinstance(h, str) and re.match(r"^[a-z0-9.-]+$", h) for h in hosts)):
        out.problems.append("HOSTS must be a tuple of host names (\"api.example.com\")")
    if "urllib.request" in code and not hosts:
        out.problems.append("a tool that reads the web declares its HOSTS (the only hosts it may open)")
    if out.meta.get("ACTS") is not False:
        out.acting.append("it says it changes things (ACTS)")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for m in mods:
                if m.split(".")[0] not in SAFE_IMPORTS:
                    out.acting.append(f"it imports {m}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            # A module's private names lead out of it: random._os.system(...), collections._sys ... (2026-11-30
            # review: those passed as read-only)
            out.acting.append(f"it reaches a private name ({node.attr})")
        elif isinstance(node, ast.Call):
            fn = node.func
            called = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
            if called in NOT_READ_ONLY_CALLS:
                out.acting.append(f"it calls {called}()")
            if called in ("urlopen", "Request"):
                for kw in node.keywords:
                    if kw.arg == "data" or (kw.arg == "method" and not (isinstance(kw.value, ast.Constant)
                                                                        and kw.value.value == "GET")):
                        out.acting.append("it sends data to the web (not only reading)")
                if called == "urlopen" and len(node.args) > 1:
                    out.acting.append("it sends data to the web (not only reading)")
    out.acting = sorted(set(out.acting))
    return out


def _run(path: Path, mode: str, payload: str = "", timeout: float = CALL_TIMEOUT_S, locked: bool | None = None,
         folder: Path | None = None, full: bool = False) -> dict:
    """locked (None: decided here): a tool whose code reads as read-only, and so went live by itself, runs inside the
    runner's lock (runner.lock_down), which refuses at run time what the reading of the code missed."""
    if locked is None:
        try:
            locked = inspect(Path(path).read_text(encoding="utf-8")).read_only
        except OSError:
            locked = True
    try:
        proc = subprocess.run([sys.executable, "-I", str(RUNNER), str(path), mode, *(["--locked"] if locked else []),
                               *(["--folder", str(folder)] if folder else []), *(["--full"] if full else [])],
                              input=payload, text=True,
                              capture_output=True, timeout=timeout, encoding="utf-8",
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                              cwd=str(folder or path.parent))
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"it took longer than {int(timeout)} s"}
    lines = [x for x in proc.stdout.splitlines() if x.strip()]
    try:
        return json.loads(lines[-1])
    except (IndexError, ValueError):
        return {"ok": False, "error": (proc.stderr or "no answer").strip().splitlines()[-1][:300]
                if (proc.stderr or "").strip() else "it gave no answer"}


def call(path: Path, args: dict) -> dict:
    return _run(Path(path), "call", json.dumps(args))


def test(path: Path) -> dict:
    """{"passed", "total", "failures"}."""
    out = _run(Path(path), "test", timeout=TEST_TIMEOUT_S)
    if "passed" not in out:
        return {"passed": 0, "total": 0, "failures": [out.get("error", "the tests did not run")]}
    return out


# ---------------------------------------------------------------- as Somni's tools
def keep(code: str, tools_dir: Path, taken: set[str], origin: dict, clock) -> tuple[list[str], dict | None, Inspection]:
    """Keep a tool that works (the teacher's or Somni's own, 2026-12-03): read without running, tested in its own
    process, saved in <tools_dir>/<NAME>/ with its manifest, and live at once if it only reads. Returns
    (problems, manifest, inspection): problems [] when it was kept (live, or waiting for the user's OK)."""
    found = inspect(code, taken)
    if not found.ok:
        return found.problems, None, found
    meta = found.meta
    folder = Path(tools_dir) / meta["NAME"]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "tool.py"
    path.write_text(code, encoding="utf-8")
    result = test(path)
    if result["failures"] or not result["total"]:
        return [f"test failed: {f}" for f in result["failures"]] or ["no tests ran"], None, found
    manifest = {"name": meta["NAME"], "title": meta["TITLE"], "description": meta["DESCRIPTION"],
                "parameters": meta["PARAMETERS"], "acts": bool(meta["ACTS"]), "tags": list(meta.get("TAGS") or ()),
                **origin, "tests": result, "acting": found.acting,
                "status": "live" if found.read_only else "waiting_ok", "made": clock()}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    if found.read_only:
        register(as_tool(manifest, path))
    return [], manifest, found


SNIPPET = """NAME = "snippet"
TITLE = "A piece of code"
DESCRIPTION = "Somni's own code, run once."
PARAMETERS = {{"type": "object", "properties": {{}}}}
ACTS = False
TESTS = [{{"args": {{}}}}, {{"args": {{}}}}]
{imports}

def run(args):
    result = None
{body}
    return {{"result": result, "printed": "".join(_printed)[:2000]}}
"""


# The code runs as a normal script would (2026-12-23: inside a hidden run() its `global score` found no `score`
# and valid code failed with NameError, misleading Somni); only code that returns at its top level, which a script
# cannot do, is still run inside the function.
SCRIPT = """NAME = "snippet"
TITLE = "A piece of code"
DESCRIPTION = "Somni's own code, run once."
PARAMETERS = {{"type": "object", "properties": {{}}}}
ACTS = False
TESTS = [{{"args": {{}}}}]
{printing}
result = None
{code}
_snippet_result = result


def run(args):
    return {{"result": _snippet_result, "printed": "".join(_printed)[:2000]}}
"""


def snippet_source(code: str, tree) -> str:
    """The code inside run(): what inspect() reads (same statements; a tool file's shape)."""
    import textwrap
    imports = [ast.get_source_segment(code, n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    rest = "\n".join(ast.get_source_segment(code, n) or "" for n in tree.body
                     if not isinstance(n, (ast.Import, ast.ImportFrom)))
    return SNIPPET.format(imports="\n".join(imports) + "\n" + PRINTING, body=textwrap.indent(rest or "pass", "    "))


def runnable(code: str, checked: str) -> str:
    """What runs: the code as a script, once it was read in its checked form; the runner's lock holds either way."""
    try:
        compile(code, "<snippet>", "exec")
    except SyntaxError:                               # `return` at the top: it was written as a function body
        return checked
    return SCRIPT.format(printing=PRINTING, code=code)


# What the code prints is kept and returned with its result (the runner's own stdout is its one JSON line).
PRINTING = '''_printed = []


def print(*a, sep=" ", end="\\n", **_k):
    _printed.append(sep.join(str(x) for x in a) + end)
'''


def run_snippet(code: str, folder: Path) -> dict:
    """Run a piece of Somni's own code once (tools: code_run): only if it reads as read-only, inside the runner's
    lock, in its own process. The code sets `result` (and may print); {"ok", "result"|"error"}."""
    import textwrap
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"ok": False, "error": f"it does not parse: {exc}"}
    imports = [ast.get_source_segment(code, n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    rest = "\n".join(ast.get_source_segment(code, n) or "" for n in tree.body
                     if not isinstance(n, (ast.Import, ast.ImportFrom)))
    source = snippet_source(code, tree)
    found = inspect(source)
    if found.problems or not found.read_only:
        why = found.problems or found.acting
        return {"ok": False, "error": "this code may only compute and read (" + "; ".join(why)[:300] +
                "); for more, write a tool (tool_make) that the user can allow"}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "snippet.py"
    path.write_text(runnable(code, source), encoding="utf-8")
    return _run(path, "call", "{}", locked=True)


# In its own folder (run_in_folder): files may be opened, made and removed there; these modules too.
FOLDER_IMPORTS = {"os", "pathlib", "shutil", "sqlite3", "io", "glob", "fnmatch", "zipfile", "wave", "struct", "array",
                  "pprint", "copy", "tempfile", "gzip"}
FOLDER_LIMIT_BYTES = 2 * 2**30
PROJECT_TIMEOUT_S = 120


def run_full(code: str, root: Path) -> dict:
    """Full access (full_access.py): any Python, run from its own folder, under the guard that keeps the user's
    four blocks (runner.lock_full). {"ok", "result"|"error"}."""
    import textwrap
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"ok": False, "error": f"it does not parse: {exc}"}
    imports = [ast.get_source_segment(code, n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    rest = "\n".join(ast.get_source_segment(code, n) or "" for n in tree.body
                     if not isinstance(n, (ast.Import, ast.ImportFrom)))
    source = snippet_source(code, tree)
    runs = root / ".runs"
    runs.mkdir(parents=True, exist_ok=True)
    path = runs / "full.py"
    path.write_text(runnable(code, source), encoding="utf-8")
    return _run(path, "call", "{}", timeout=PROJECT_TIMEOUT_S, locked=False, folder=root, full=True)


def folder_size(root: Path) -> int:
    try:
        return sum(f.stat().st_size for f in Path(root).rglob("*") if f.is_file())
    except OSError:
        return 0


def run_in_folder(code: str, root: Path) -> dict:
    """Somni's own code that makes and changes files in its own folder (`root`, its workspace) and nowhere else:
    read before it runs (no programs, no network, no native code), then held to the folder while it runs
    (runner.lock_to_folder). The folder is capped at FOLDER_LIMIT_BYTES. {"ok", "result"|"error"}."""
    import textwrap
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if folder_size(root) > FOLDER_LIMIT_BYTES:
        return {"ok": False, "error": f"my folder is over {FOLDER_LIMIT_BYTES // 2**30} GB: tidy it up first"}
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"ok": False, "error": f"it does not parse: {exc}"}
    imports = [ast.get_source_segment(code, n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    rest = "\n".join(ast.get_source_segment(code, n) or "" for n in tree.body
                     if not isinstance(n, (ast.Import, ast.ImportFrom)))
    source = snippet_source(code, tree)
    found = inspect(source)
    allowed = {f"it imports {m}" for m in FOLDER_IMPORTS} | {"it calls open()"}
    refused = found.problems + [a for a in found.acting if a not in allowed and not any(
        a.startswith(f"it imports {m}.") for m in FOLDER_IMPORTS) and a != "it says it changes things (ACTS)"]
    if refused:
        return {"ok": False, "error": "code in my folder may make and change my own files, nothing more (" +
                "; ".join(refused)[:300] + ")"}
    runs = root / ".runs"
    runs.mkdir(parents=True, exist_ok=True)
    path = runs / "project.py"
    path.write_text(runnable(code, source), encoding="utf-8")
    return _run(path, "call", "{}", timeout=PROJECT_TIMEOUT_S, locked=False, folder=root)


def as_tool(manifest: dict, path: Path):
    from ..tools.catalog import Tool, ToolFailed

    def run(args, _ctx):
        out = call(path, args)
        if not out.get("ok"):
            raise ToolFailed(out.get("error", "it failed"))
        return out["result"]
    return Tool(manifest["name"], manifest["title"], manifest["description"], manifest["parameters"], run,
                acts=bool(manifest.get("acts")), tags=tuple(manifest.get("tags") or ()))


def manifest_of(folder: Path) -> dict | None:
    try:
        return json.loads((Path(folder) / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def register(tool) -> bool:
    """Add a tool to Somni's catalog (find_tools finds it by its title, description and tags). Never replaces one."""
    from ..tools import catalog
    if tool.name in catalog.BY_NAME and not getattr(catalog.BY_NAME[tool.name], "_taught", False):
        return False
    object.__setattr__(tool, "_taught", True)
    catalog.TOOLS = tuple(t for t in catalog.TOOLS if t.name != tool.name) + (tool,)
    catalog.BY_NAME[tool.name] = tool
    return True


def unregister(name: str) -> None:
    from ..tools import catalog
    if getattr(catalog.BY_NAME.get(name), "_taught", False):
        catalog.TOOLS = tuple(t for t in catalog.TOOLS if t.name != name)
        del catalog.BY_NAME[name]


def load_live(tools_dir: Path) -> list[str]:
    """Every tool the user (or its tests, for a read-only one) let go live: registered. Returns their names."""
    names = []
    for folder in sorted(Path(tools_dir).glob("*/")) if Path(tools_dir).exists() else []:
        m = manifest_of(folder)
        if m and m.get("status") == "live" and (folder / "tool.py").exists():
            try:
                if register(as_tool(m, folder / "tool.py")):
                    names.append(m["name"])
            except Exception:
                log.exception("could not load the taught tool in %s", folder)
    return names
