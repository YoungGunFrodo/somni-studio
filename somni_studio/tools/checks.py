"""Looking at this computer the way a person troubleshooting would: one read-only command at a time.

2026-12-05: the office lights went "unavailable". Somni read the light states again and again and said "they're not
connected to me". Claude found the cause with a few ordinary commands, none written for it: ping the bulbs (no
answer), ipconfig (the PC had a 192.168.1.x address, the bulbs are on 192.168.2.x), netsh wlan (another Wi-Fi
network), the Wi-Fi event log (it switched at 13:41). The user: "somni should be able to figure it out the same way".
A purpose-built check for each problem (diagnose's network part) only covers the problems someone foresaw; this
gives it the same general means, and the reasoning is its own.

Only commands that look and change nothing run: a short list of programs with their read-only forms, and PowerShell
pipelines made only of Get-/Test-/Resolve- cmdlets and formatting. No files are read here (its file tools do that,
in its own folder), nothing is started, stopped or set. Each command has a time limit and its output is cut.
"""
from __future__ import annotations

import re
import shlex
import subprocess

from .base import ToolContext, ToolFailed

TIMEOUT_S = 25
MAX_OUTPUT = 3500

# program -> a check of its arguments (lower-cased words after the program name): True when read-only
_NUMBER = re.compile(r"^\d+$")


def _ping(a: list[str]) -> bool:
    ok_flags = {"-n", "-w", "-4", "-6"}
    i = 0
    while i < len(a):
        if a[i] in ("-n", "-w"):
            if i + 1 >= len(a) or not _NUMBER.match(a[i + 1]) or (a[i] == "-n" and int(a[i + 1]) > 6):
                return False
            i += 2
            continue
        if a[i].startswith("-") and a[i] not in ok_flags:
            return False
        i += 1
    return True


PROGRAMS = {
    "ping": _ping,
    "ipconfig": lambda a: all(x in ("/all",) for x in a),
    "arp": lambda a: a in ([], ["-a"]) or (len(a) == 2 and a[0] == "-a"),
    "netsh": lambda a: len(a) >= 2 and a[0] in ("wlan", "interface", "lan", "advfirewall") and "show" in a
    and not ({"set", "add", "delete", "connect", "disconnect", "reset", "export", "import", "start", "stop"} & set(a))
    and "key=clear" not in a,                     # never print a saved Wi-Fi password
    "nslookup": lambda a: 1 <= len(a) <= 2 and not any(x.startswith("-") for x in a),
    "tracert": lambda a: all(x in ("-d", "-h", "-w") or _NUMBER.match(x) or not x.startswith("-") for x in a),
    "route": lambda a: a and a[0] == "print",
    "netstat": lambda a: all(x in ("-a", "-n", "-e", "-r", "-s", "-o", "-an", "-ano") for x in a),
    "tasklist": lambda a: all(x.startswith("/") is False or x in ("/v", "/svc", "/fi", "/fo") for x in a),
    "systeminfo": lambda a: a == [],
    "vboxmanage": lambda a: bool(a) and a[0] in ("list", "showvminfo", "guestproperty") and
    (a[0] != "guestproperty" or (len(a) > 1 and a[1] in ("enumerate", "get"))),
    "hostname": lambda a: a == [],
    "whoami": lambda a: a == [],
}
VBOX = r"C:\Program Files\Oracle\VirtualBox\VBoxManage.exe"

# PowerShell: each part of a pipeline is one of these
PS_VERBS = ("get-", "test-", "resolve-")
PS_FORMAT = {"select-object", "where-object", "sort-object", "format-table", "format-list", "measure-object",
             "convertto-json", "out-string", "group-object", "select", "where", "sort", "ft", "fl", "?", "%",
             "foreach-object"}
PS_NEVER = {"get-content", "get-item", "get-itemproperty", "get-childitem", "get-clipboard", "get-credential",
            "get-history", "get-psreadlineoption", "get-secret", "get-acl", "gc", "ls", "dir", "cat", "type"}
PS_BAD = re.compile(r"[;&<>`]|\$\(|@\(|\binvoke-|\bstart-|\bstop-|\bset-|\bnew-|\bremove-|\bclear-|\bout-file\b|"
                    r"\bdisable-|\benable-|\brestart-|\biex\b|\bsaps\b|\[system\.|"
                    r"-encodedcommand|-command\b|\bcmd\b|::", re.I)


def check(command: str) -> tuple[str, list[str]]:
    """('powershell', [script]) or ('program', argv) for a read-only command; ToolFailed otherwise, saying why."""
    command = (command or "").strip()
    if not command or len(command) > 400:
        raise ToolFailed("give one command, at most 400 characters")
    first = command.split(None, 1)[0].lower()
    if "-" in first and first.split("-", 1)[0] + "-" in PS_VERBS + ("select-", "where-"):
        return "powershell", [_ps_ok(command)]
    try:
        argv = shlex.split(command, posix=False)
    except ValueError as exc:
        raise ToolFailed(f"could not read that command: {exc}") from None
    name = argv[0].lower().removesuffix(".exe")
    rule = PROGRAMS.get(name)
    if rule is None:
        raise ToolFailed(f"{argv[0]} is not one of the read-only commands: {', '.join(sorted(PROGRAMS))}, or a "
                         "PowerShell Get-/Test-/Resolve- cmdlet (with Select-Object, Where-Object, Format-Table ...)")
    if any(ch in command for ch in "|;&<>`"):
        raise ToolFailed("one program at a time, no pipes or redirection (PowerShell cmdlets can be piped)")
    if not rule([x.lower() for x in argv[1:]]):
        raise ToolFailed(f"that form of {name} can change something or is not allowed; only its read-only forms run")
    if name == "vboxmanage":
        argv[0] = VBOX
    return "program", argv


SAFE_METHODS = {"tostring", "substring", "trim", "trimstart", "trimend", "split", "contains", "startswith", "endswith",
                "replace", "tolower", "toupper", "indexof", "padleft", "padright", "equals", "getvalue"}
METHOD = re.compile(r"\.(\w+)\s*\(")


def _ps_ok(script: str) -> str:
    for name in METHOD.findall(script):
        if name.lower() not in SAFE_METHODS:
            raise ToolFailed(f".{name}() is not allowed here: only methods that read or format text (ToString, "
                             "Substring, Split ...)")
    if PS_BAD.search(script):
        raise ToolFailed("only Get-, Test- and Resolve- cmdlets and formatting run: nothing that starts, stops, sets "
                         "or writes, and no ; & > or subexpressions")
    for part in _pipeline(script):
        cmd = part.split(None, 1)[0].lower() if part.split() else ""
        if cmd in PS_NEVER:
            raise ToolFailed(f"{cmd} reads files or secrets; use file_read for files in your own folder")
        if not (cmd.startswith(PS_VERBS) or cmd in PS_FORMAT):
            raise ToolFailed(f"{cmd} is not a Get-/Test-/Resolve- cmdlet or formatting")
    return script


def _pipeline(script: str) -> list[str]:
    """The parts of a pipeline, splitting on | outside quotes and braces."""
    parts, cur, depth, quote = [], [], 0, ""
    for ch in script:
        if quote:
            quote = "" if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif ch == "|" and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    parts.append("".join(cur).strip())
    return [p for p in parts if p]


def run_real(kind: str, argv: list[str]) -> str:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if kind == "powershell":
        argv = ["powershell", "-NoProfile", "-NonInteractive", "-Command", argv[0]]
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=TIMEOUT_S, creationflags=flags,
                             errors="replace")
    except subprocess.TimeoutExpired:
        return f"(no result within {TIMEOUT_S} s)"
    except OSError as exc:
        raise ToolFailed(f"could not run it: {exc}") from None
    text = (out.stdout or "") + (("\n" + out.stderr) if out.stderr.strip() else "")
    text = re.sub(r"\n\s*\n+", "\n", text).strip()
    return text[:MAX_OUTPUT] + (" ...(cut)" if len(text) > MAX_OUTPUT else "") or "(no output)"


def _run_check(args: dict, ctx: ToolContext) -> dict:
    command = str(args.get("command") or "")
    if ctx.full_access is not None and ctx.full_access() and getattr(ctx.machine, "real", False):
        from ..full_access import command_refused
        why = command_refused(command)              # the user's danger switch: any command but the four blocks
        if why:
            raise ToolFailed(why)
        return {"output": run_real("powershell", [command]), "full_access": True}
    kind, argv = check(command)
    if ctx.machine is None:
        raise ToolFailed("this computer cannot be looked at from here")
    runner = getattr(ctx.machine, "run_check", None)
    if runner is None:
        raise ToolFailed("this computer cannot be looked at from here")
    return {"output": runner(kind, argv)}
