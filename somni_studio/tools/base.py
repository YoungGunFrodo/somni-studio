"""What a tool is: its schema, how its arguments are checked, and what it gets when it runs (ToolContext)."""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .services import API, HOME, MAX_DEVICE_NAMES, _device_names, _distinct_words, _has_direct_speakers

log = logging.getLogger(__name__)


MAX_RESULT_CHARS = 3000          # what the model gets back from one call, at most


class ToolFailed(RuntimeError):
    """A tool could not do what was asked; the message goes back to the model and the user."""


@dataclass
class ToolContext:
    """What tools may touch. Built per question by the provider."""
    integration_config: Callable[[str], dict]          # integration id -> stored config (with secrets)
    integration_ready: Callable[[str], bool]
    allowed_domains: frozenset[str]
    remember: Callable[..., str | None] | None = None   # (fact, about=, replaces=key): save it as a memory now
    remember_how: Callable[[], str | None] | None = None  # save how the last thing that worked was done
    request_sleep: Callable[[], None] | None = None     # sleep once this answer is done
    question: str = ""                                   # what the user said
    integration_details: Callable[[str], dict] = lambda _id: {}   # what the last connection check found
    search_memory: Callable[[str], list[dict]] | None = None       # the memory store, by words
    learn_place: Callable[[str], None] | None = None      # keep where the computer is, as a memory
    system_info: Callable[[], dict] | None = None         # Somni's own systems (model, memories, voice, ...)

    def notes(self) -> list[str]:
        """Extra things the model should know about what is connected (never secrets)."""
        if not self.integration_ready(API.id):
            return []
        return [API.note(self.integration_config(API.id))]
    devices: Any = None                                  # devices.hub.DeviceHub: devices Somni controls directly
    say_on: Callable[[Any, str], None] | None = None     # (device, message): speak it on that speaker
    jobs: Any = None                                     # jobs.JobBook: things to do later or regularly
    news_taste: Any = None                               # news_taste.NewsTaste: what news the user cares about
    relocate: Callable[[str], str] | None = None         # integration id -> its new address, if it moved
    tool_index: Any = None                               # tools/lookup.ToolIndex: finds tools, learns from use
    look: Callable[[], tuple[bool, str]] | None = None   # the camera now: who is in view, things in view
    show: Callable[[Any], None] | None = None            # (path) -> opened on the user's screen (show_user)
    view_picture: Callable[[bytes, str], str] | None = None   # (png, question) -> words (look_at_my_page)
    teacher: Callable[..., dict] | None = None           # (need, kind, context) -> dict: teacher/workshop.Workshop.ask
    workspace: Any = None                                # Path: Somni's own files (tools/workspace.py); None: none
    tools_dir: Any = None                                # Path: where the tools it writes are kept
    recent: list = field(default_factory=list)           # the conversation before this request (user/assistant)
    tried: list = field(default_factory=list)            # this request's calls so far (CallRecords, run_tool adds)
    full_access: Callable[[], bool] | None = None        # the user's danger switch is on (full_access.py)
    programs: Any = None                                 # tools/programs.Programs: its programs started (Studio only)
    look_at_self: Callable[[str, str], dict] | None = None   # (part, name) -> its body/brain/history/design
    take_on: Callable[[str, str], str] | None = None     # (what, why) -> a goal for its own time (the mind's agenda)
    log_problem: Callable[[str, str], str] | None = None  # (what, tried) -> logged to look into later
    machine: Any = None                                  # the PC (tools/diagnose.RealMachine, Studio only) or a
                                                         # SimMachine in lessons; None: not Somni's to look at here

    def device_names(self) -> list[str]:
        """'Kitchen light (light.kitchen)' for every smart-home device, so the model knows what
        exists. Names only: states are read with a tool, never guessed from a stale list."""
        names = _device_names(self.integration_config(HOME.id)) if self.integration_ready(HOME.id) else []
        if self.devices is not None:
            try:
                names = self.devices.names() + names
            except Exception as exc:              # no device list is better than no answer
                log.warning("could not list devices: %s", exc)
        return names[:MAX_DEVICE_NAMES]

    def mentioned_devices(self, question: str) -> list[dict]:
        """Devices the user named, with their state read now: the model answers "what volume is the
        kitchen display at?" from this instead of guessing (measured: a 4B model said 50%; it was 40)."""
        if self.devices is None or not self.devices.links:
            return []
        words = set(re.findall(r"[a-z0-9]+", question.lower()))
        try:
            devices = self.devices.devices(max_age=3.0)
        except Exception as exc:
            log.warning("could not read devices: %s", exc)
            return []
        return [d.row() for d in devices if words & _distinct_words(d.name)]

    def home_ready(self) -> bool:
        """A smart home to look at: connected, or set up but not answering (the tools then say so)."""
        return (self.integration_ready(HOME.id) or bool(self.integration_config(HOME.id).get("url"))
                or bool(self.devices is not None and self.devices.links))


@dataclass(frozen=True)
class Tool:
    name: str
    title: str
    description: str                                     # what the model reads
    parameters: dict                                      # JSON schema of the arguments
    run: Callable[[dict, ToolContext], dict]
    needs: str | None = None                             # integration id that must be connected
    acts: bool = False                                   # changes something in the world
    capability: str | None = None                        # ... and a service it must have (from its check)
    tags: tuple = ()                                      # words a request about it would use (tools/lookup.py)
    # Done only when the user asked for it (lasting, or noticed beyond the chat: sleeping, speaking out loud,
    # connecting, routines, renaming, news taste). True, or a test of the arguments (a routine's "list" is just
    # looking). The agent asks the model whether the user asked, before the tool runs (agent.ToolAgent._asked).
    only_if_asked: bool | Callable[[dict], bool] = False
    # Offered from the start of every request, beside find_tools: what Somni is, not something to look up.
    # Remembering (2026-11-27 practice: "my sister is called Priya" and "no, my favourite colour is green" were
    # answered "I've remembered" with no tool, the remember tool being one lookup away and never looked up).
    always: bool = False

    def needs_asking(self, args: dict) -> bool:
        return bool(self.only_if_asked(args) if callable(self.only_if_asked) else self.only_if_asked)

    def schema(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}

    def available(self, ctx: ToolContext) -> bool:
        if self.needs and not ctx.integration_ready(self.needs):
            return False
        if self.capability and self.capability not in (ctx.integration_details(self.needs).get("services") or []):
            return False
        if self.name == "memory_remember" and ctx.remember is None:
            return False
        if self.name == "memory_remember_how" and ctx.remember_how is None:
            return False
        if self.name == "investigate_later" and ctx.log_problem is None:
            return False                         # no mind here (lessons, exams, read-only)
        if self.name == "take_on" and ctx.take_on is None:
            return False                         # no mind here to give it free time (lessons, exams, read-only)
        if self.name == "memory_search" and ctx.search_memory is None:
            return False
        if self.name in ("home_states", "home_control") and not ctx.home_ready():
            return False
        if self.name in ("file_read", "file_write", "file_list", "code_run", "practice_later") and ctx.workspace is None:
            return False                         # a read-only home (another Somni's) has no workspace of this one's
        if self.name == "tool_make" and ctx.tools_dir is None:
            return False
        if self.name in ("devices_find", "device_connect") and ctx.devices is None:
            return False
        if self.name == "show_user" and (ctx.show is None or ctx.workspace is None):
            return False
        if self.name in ("look_at_my_page", "play_my_page") and (ctx.view_picture is None or ctx.workspace is None):
            return False
        if self.name in ("run_my_program", "stop_my_program") and (ctx.programs is None or ctx.workspace is None):
            return False
        if self.name == "look_at_screen" and (ctx.view_picture is None or ctx.programs is None):
            return False
        if self.name == "camera_look" and ctx.look is None:
            return False
        if self.name == "ask_teacher" and ctx.teacher is None:
            return False
        if self.name == "speaker_say" and (ctx.say_on is None or ctx.devices is None or not any(
                link["driver"] == "cast" for link in ctx.devices.links)):
            return False
        if self.name == "play_music" and not (_has_direct_speakers(ctx) or ctx.integration_ready(HOME.id)):
            return False
        if self.name in ("schedule", "reminder", "schedule_list", "schedule_cancel"):
            from ..jobs import running_job
            return ctx.jobs is not None and running_job() is None
        return not (self.name == "sleep_start" and ctx.request_sleep is None)


def _schema(properties: dict, required: tuple[str, ...] = ()) -> dict:
    return {"type": "object", "properties": properties, "required": list(required)}


TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict,
         "null": type(None)}
NAMES = {"string": "text", "integer": "a whole number", "number": "a number", "boolean": "true or false",
         "array": "a list", "object": "an object ({...})", "null": "null"}


def check_value(value: Any, spec: dict, where: str) -> Any:
    """`value` against its JSON Schema `spec` (the keywords tools use: type, enum, items, properties, required,
    minItems/maxItems, minimum/maximum; others are ignored, as JSON Schema says), all the way down; the value, with
    2.0 read as 2 where a whole number is wanted. Fails with where it went wrong: steps[0].click must be a list.
    (2026-12-23: the old check knew no lists, so play_my_page refused every well-formed list of steps.)"""
    if not isinstance(spec, dict):
        return value
    kinds = spec.get("type")
    kinds = [kinds] if isinstance(kinds, str) else list(kinds or [])
    if kinds:
        if "integer" in kinds and isinstance(value, float) and value.is_integer():
            value = int(value)
        ok = any(isinstance(value, TYPES.get(k, object)) and not (isinstance(value, bool) and k != "boolean")
                 for k in kinds)
        if not ok:
            raise ToolFailed(f"{where} must be {' or '.join(NAMES.get(k, k) for k in kinds)}, not {json.dumps(value)[:60]}")
    if "enum" in spec and value not in spec["enum"]:
        raise ToolFailed(f"{where} must be one of {', '.join(map(str, spec['enum']))}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in spec and value < spec["minimum"]:
            raise ToolFailed(f"{where} must be at least {spec['minimum']}")
        if "maximum" in spec and value > spec["maximum"]:
            raise ToolFailed(f"{where} must be at most {spec['maximum']}")
    if isinstance(value, list):
        if len(value) < spec.get("minItems", 0) or len(value) > spec.get("maxItems", len(value)):
            lo, hi = spec.get("minItems"), spec.get("maxItems")
            size = f"{lo}" if lo == hi else f"{lo or 0} to {hi if hi is not None else 'any'}"
            raise ToolFailed(f"{where} must have {size} items, it has {len(value)}")
        items = spec.get("items")
        if isinstance(items, dict):
            value = [check_value(v, items, f"{where}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, dict) and "properties" in spec:
        props = spec.get("properties") or {}
        for key in spec.get("required", []):
            if value.get(key) in (None, ""):
                raise ToolFailed(f"{where} is missing {key}")
        value = {k: check_value(v, props[k], f"{where}.{k}") if k in props else v for k, v in value.items()}
    return value


def validate(tool: Tool, args: Any) -> dict:
    if not isinstance(args, dict):
        raise ToolFailed("arguments must be an object")
    props = tool.parameters.get("properties", {})
    unknown = set(args) - set(props)
    if unknown:
        # A small model adds settings a tool does not have (measured: home_control with "domain":
        # "light"). Failing the whole call for that loses the request; the extra is just ignored.
        # A near miss ("colour") is the setting it meant.
        import difflib
        fixed = {}
        for key, value in args.items():
            if key in props:
                fixed[key] = value
                continue
            near = difflib.get_close_matches(key, list(props), n=1, cutoff=0.8)
            if near and near[0] not in args:
                fixed[near[0]] = value
            else:
                log.info("%s: ignoring the unknown argument %s", tool.name, key)
        args = fixed
    for key in tool.parameters.get("required", []):
        if args.get(key) in (None, ""):
            raise ToolFailed(f"missing argument {key}")
    return {key: check_value(value, {"type": "string", **props[key]} if "type" not in props[key] else props[key], key)
            for key, value in args.items()}
