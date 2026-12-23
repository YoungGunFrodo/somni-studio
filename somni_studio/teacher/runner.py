"""Runs one tool the teacher wrote, in its own process (python -I runner.py <tool.py> call|test): a crash, a hang or a
stray import stays out of Studio. `call` reads the arguments as JSON on stdin; both print one JSON line."""
import importlib.util
import json
import os
import sys


def only_hosts(hosts):
    """The web, for this tool, is the hosts it declares (HOSTS): anything else is refused before it is opened, so a
    tool cannot send what it is given to an address of its own choosing."""
    import urllib.parse
    import urllib.request
    allowed = {h.lower() for h in hosts}
    opened = urllib.request.OpenerDirector.open

    def open_(self, url, *args, **kwargs):               # urlopen and build_opener() both come here
        full = url.full_url if hasattr(url, "full_url") else str(url)
        host = (urllib.parse.urlsplit(full).hostname or "").lower()
        if host not in allowed:
            raise PermissionError(f"{host or full} is not one of this tool's hosts ({', '.join(sorted(allowed)) or 'none'})")
        return opened(self, url, *args, **kwargs)
    urllib.request.OpenerDirector.open = open_


# What a tool that says it changes nothing (ACTS = False) may not do while it runs. The code was read before it went
# live (plugins.inspect), but a reading of code has holes (2026-11-30 review: random._os.system(...) passed); this is
# the wall behind it: Python's audit hooks (PEP 578) see every one of these, and a hook cannot be taken away.
BLOCKED = ("subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile", "os.remove",
           "os.unlink", "os.rename", "os.replace", "os.rmdir", "os.mkdir", "os.chmod", "os.truncate", "os.link",
           "os.symlink", "os.kill", "os.putenv", "os.unsetenv", "shutil.", "ctypes.", "_winapi.", "msvcrt.",
           "winreg.SetValue", "winreg.CreateKey", "winreg.DeleteKey", "winreg.DeleteValue", "winreg.SaveKey",
           "winreg.LoadKey", "winreg.ConnectRegistry", "socket.bind", "sqlite3.")


def lock_down(tool_path: str, hosts) -> None:
    """For a tool with ACTS = False: no writing, no reading outside Python's own files (and the tool's), no other
    programs, no sending to the web, no host it did not declare. Each refusal is a PermissionError in the tool."""
    import os
    sys.dont_write_bytecode = True
    roots = tuple(os.path.normcase(os.path.abspath(r)) + os.sep for r in {sys.prefix, sys.base_prefix})
    tool = os.path.normcase(os.path.abspath(tool_path))
    allowed = {h.lower() for h in hosts}
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC

    def hook(event, args):
        if event == "open":
            path, mode, flags = (tuple(args) + (None, None, None))[:3]
            if path is None or isinstance(path, int):
                return
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or bool((flags or 0) & write_flags)
            full = os.path.normcase(os.path.abspath(os.fspath(path)))
            if writing or not (full == tool or full.startswith(roots)):
                raise PermissionError(f"a tool that only reads may not {'write' if writing else 'open'} {path}")
        elif event == "urllib.Request":
            _url, data, _headers, method = (tuple(args) + (None,) * 4)[:4]
            if data is not None or (method or "GET").upper() not in ("GET", "HEAD"):
                raise PermissionError("a tool that only reads may not send data to the web")
        elif event == "http.client.connect":
            host = str(args[1]).lower() if len(args) > 1 else ""
            if host not in allowed:
                raise PermissionError(f"{host} is not one of this tool's hosts")
        elif event.startswith(BLOCKED):
            raise PermissionError(f"a tool that only reads may not do this ({event})")
    sys.addaudithook(hook)


# Somni's own code in its own folder (tools: code_run with in_my_folder, 2026-12-04; the user: "if it wants to work on
# a project or make some files to show me later it should be able to. i dont want it ruining my pc"). Files are its
# to make, change and delete inside its workspace only; everything else stays refused as for a read-only tool.
PATH_EVENTS = {"os.remove": (0,), "os.rename": (0, 1), "os.rmdir": (0,), "os.mkdir": (0,), "os.chmod": (0,),
               "os.truncate": (0,), "os.listdir": (0,), "os.scandir": (0,), "os.chdir": (0,), "os.utime": (0,),
               "shutil.copyfile": (0, 1), "shutil.copymode": (0, 1), "shutil.copystat": (0, 1),
               "shutil.copytree": (0, 1), "shutil.rmtree": (0,), "shutil.move": (0, 1),
               "shutil.make_archive": (0, 2), "shutil.unpack_archive": (0, 1), "sqlite3.connect": (0,)}
PROJECT_BLOCKED = ("subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile", "os.kill",
                   "os.putenv", "os.unsetenv", "os.link", "os.symlink", "ctypes.", "_winapi.", "msvcrt.", "winreg.",
                   "socket.", "http.client.", "urllib.Request", "ftplib.", "smtplib.", "imaplib.", "poplib.",
                   "nntplib.", "telnetlib.", "webbrowser.", "sqlite3.enable_load_extension", "sqlite3.load_extension")


def lock_to_folder(root: str) -> None:
    """Files inside `root` only (and Python's own, read); no programs, no network, no native code."""
    import os
    sys.dont_write_bytecode = True
    home = os.path.normcase(os.path.abspath(root))
    roots = tuple(os.path.normcase(os.path.abspath(r)) + os.sep for r in {sys.prefix, sys.base_prefix})

    def inside(p) -> bool:
        if p is None or isinstance(p, int):
            return True                                   # an open file descriptor: opened under these rules
        full = os.path.normcase(os.path.abspath(os.fspath(p)))
        return full == home or full.startswith(home + os.sep)

    def hook(event, args):
        if event == "open":
            path, mode, flags = (tuple(args) + (None, None, None))[:3]
            if path is None or isinstance(path, int) or inside(path):
                return
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or bool(
                (flags or 0) & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC))
            full = os.path.normcase(os.path.abspath(os.fspath(path)))
            if writing or not full.startswith(roots):
                raise PermissionError(f"only my own folder: {path}")
        elif event in PATH_EVENTS:
            for i in PATH_EVENTS[event]:
                if i < len(args) and isinstance(args[i], (str, bytes, os.PathLike)) and not inside(args[i]):
                    if event in ("os.listdir", "os.scandir") and os.path.normcase(
                            os.path.abspath(os.fspath(args[i]))).startswith(roots):
                        continue
                    raise PermissionError(f"only my own folder: {args[i]}")
        elif event.startswith(PROJECT_BLOCKED):
            raise PermissionError(f"code in my folder may not do this ({event})")
    sys.addaudithook(hook)


# Full access (somni_studio/full_access.py, the user's danger switch): any Python, but the user's four blocks hold.
# A guard, not a sandbox: a program it starts runs outside this hook (its command line is checked, not what it does).
SECRETS = ("login data", "logins.json", "key4.db", "cookies", ".ssh", ".git-credentials", ".netrc",
           "microsoft\\protect", "microsoft\\credentials", "microsoft\\vault", ".aws", "wallet", "keychain")
FULL_BLOCKED = ("ctypes.", "smtplib.", "winreg.SetValue", "winreg.DeleteKey", "winreg.DeleteValue",
                "winreg.CreateKey", "os.kill")
WRECKING = {"os.remove": (0,), "os.rename": (0,), "os.replace": (0,), "os.rmdir": (0,), "os.truncate": (0,),
            "shutil.rmtree": (0,), "shutil.move": (0,), "os.chmod": (0,)}


def lock_full(root: str, danger) -> None:
    """Anything, except: deleting, moving or overwriting a file outside `root`; opening saved passwords, keys and
    logins; sending mail; native code; a program whose command line matches `danger` (full_access.DANGER)."""
    import os
    home = os.path.normcase(os.path.abspath(root))

    def inside(p) -> bool:
        full = os.path.normcase(os.path.abspath(os.fspath(p)))
        return full == home or full.startswith(home + os.sep)

    def secret(p) -> bool:
        full = os.path.normcase(os.path.abspath(os.fspath(p)))
        return any(s in full for s in SECRETS)

    def hook(event, args):
        if event == "open":
            path, mode, flags = (tuple(args) + (None, None, None))[:3]
            if path is None or isinstance(path, int):
                return
            if secret(path):
                raise PermissionError(f"passwords, keys and logins stay blocked: {path}")
            writing = (isinstance(mode, str) and any(c in mode for c in "wa+")) or bool(
                (flags or 0) & (os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_TRUNC))
            if writing and not inside(path) and os.path.exists(os.fspath(path)):
                raise PermissionError(f"changing files outside my folder stays blocked: {path}")
        elif event in WRECKING:
            for i in WRECKING[event]:
                if i < len(args) and isinstance(args[i], (str, bytes, os.PathLike)) and not inside(args[i]):
                    raise PermissionError(f"deleting or moving files outside my folder stays blocked: {args[i]}")
        elif event in ("subprocess.Popen", "os.system", "os.startfile", "os.exec", "os.spawn", "os.posix_spawn"):
            line = " ".join(str(a) for a in (args[1] if event == "subprocess.Popen" and len(args) > 1
                                             and isinstance(args[1], (list, tuple)) else args))
            if danger.search(line):
                raise PermissionError(f"that command stays blocked (deleting, credentials, messages, payments): "
                                      f"{line[:120]}")
        elif event.startswith(FULL_BLOCKED):
            raise PermissionError(f"this stays blocked even with full access ({event})")
    sys.addaudithook(hook)


def load(path, locked: bool = False, folder: str | None = None, full: bool = False):
    """locked: the tool went live without the user's OK because its code reads as read-only (plugins.inspect), so it
    runs inside lock_down; one the user approved runs as it is."""
    import ast
    source = open(path, encoding="utf-8").read()
    hosts = ()
    for node in ast.parse(source).body:                 # read before the tool's code runs
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "HOSTS" for t in node.targets):
            hosts = tuple(ast.literal_eval(node.value))
    if full:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        from somni_studio.full_access import DANGER
        lock_full(folder or os.path.dirname(path), DANGER)
    else:
        only_hosts(() if folder else hosts)
    if folder and not full:
        lock_to_folder(folder)
    elif locked and not full:
        lock_down(path, hosts)
    spec = importlib.util.spec_from_file_location("somni_plugin", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def call(module, args):
    try:
        result = module.run(args)
        return {"ok": True, "result": result if isinstance(result, dict) else {"result": result}}
    except Exception as exc:                      # the tool's own error, said plainly
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def check(case, out):
    """One test: {"args", "expect": {key: value}} | {"args", "expect_keys": [...]} | {"args", "expect_error": true}."""
    if case.get("expect_error"):
        return None if not out["ok"] else f"{case['args']}: expected an error, got {out['result']}"
    if not out["ok"]:
        return f"{case['args']}: {out['error']}"
    result = out["result"]
    for key, want in (case.get("expect") or {}).items():
        got = result.get(key)
        if isinstance(want, float) and isinstance(got, (int, float)):
            if abs(got - want) > 1e-6 * max(1.0, abs(want)):
                return f"{case['args']}: {key} = {got!r}, expected {want!r}"
        elif got != want:
            return f"{case['args']}: {key} = {got!r}, expected {want!r}"
    missing = [k for k in case.get("expect_keys") or [] if k not in result]
    return f"{case['args']}: no {', '.join(missing)} in {result}" if missing else None


def main():
    path, mode = sys.argv[1], sys.argv[2]
    extra = sys.argv[3:]
    folder = extra[extra.index("--folder") + 1] if "--folder" in extra else None
    module = load(path, locked="--locked" in extra, folder=folder, full="--full" in extra)
    if mode == "call":
        out = call(module, json.loads(sys.stdin.read() or "{}"))
    else:
        cases = list(getattr(module, "TESTS", []))
        failures = [f for f in (check(c, call(module, dict(c.get("args") or {}))) for c in cases) if f]
        out = {"passed": len(cases) - len(failures), "total": len(cases), "failures": failures}
    sys.stdout.write("\n" + json.dumps(out, default=str) + "\n")


if __name__ == "__main__":
    main()
