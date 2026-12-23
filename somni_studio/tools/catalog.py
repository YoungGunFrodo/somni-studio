"""The tools, what they need, and how they run: every tool in one list (TOOLS, BY_NAME), finding tools, the runner
(run_tool, CallRecord) and which tools are offered. The tools themselves live by domain (services, base, core, home,
schedule, info, accounts); their names stay importable from here."""
from __future__ import annotations

import logging
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..integrations.base import State
from ..integrations.google_home import SDK_DOMAIN
from ..teacher.plugins import TOOL_FORM
from .services import API, EMAIL, HOME, WEB
from .base import MAX_RESULT_CHARS, Tool, ToolContext, ToolFailed, _schema, validate
from .core import _memory_search, _now, _remember, _remember_how, _sleep
from .home import (
    _device_connect, _devices_find, _google, _home_assist, _home_control, _home_discovered, _home_organize,
    _home_routine, _home_states, _play_music, _speaker_say,
)
from .checks import _run_check
from .diagnose import _diagnose, _fix_part, _look_at_myself
from .info import _camera_look, _computer_info, _weather, _web_read, _web_search
from .schedule import _briefing, _news, _reminder, _schedule, _schedule_cancel, _schedule_list
from .workspace import (_code_run, _file_list, _file_read, _file_write, _look_at_my_page, _practice_later,
                        _show_user, _tool_make)
from .accounts import _api_call, _email_search, _email_unread
from .services import (  # noqa: F401
    DEVICE_LIST_TTL_S, GENERIC_NAME_WORDS, HERE, MAX_DEVICE_NAMES, _device_cache, _device_names, _distinct_words,
    _has_direct_speakers,
)
from .base import TYPES  # noqa: F401  (importable from catalog as before)
from .core import (  # noqa: F401
    ASKED_TO_CONNECT, KIND_DOMAINS, LATER, RISKY, _AMOUNT, risky_request,
)
from .home import (  # noqa: F401
    ASKED_TO_ORGANIZE, HA_DOWN, PLURAL, _control_direct, _direct_device, _ha_color, _ha_down, _home_reachable,
    _music_speaker, _one_speaker, _plural, _same_room, _scene_named,
)
from .schedule import NOT_A_TOPIC, _taste_words  # noqa: F401  (importable from catalog as before)

log = logging.getLogger(__name__)


def _find_tools(args: dict, ctx: ToolContext) -> dict:
    """More tools for what the model needs to do (tools/lookup.py); they become usable in this answer."""
    from .lookup import ToolIndex
    need = str(args.get("need", "")).strip()
    if not need:
        raise ToolFailed("say in a few words what you need to do")
    index = ctx.tool_index or ToolIndex()
    have = [t for t in available_tools(ctx) if t.name != "find_tools"]
    from .lookup import lookup_mode
    mode = lookup_mode()
    if mode == "words":
        found = index.rank(have, need, FIND_TOOLS_K)
    else:
        index.meaning = True
        # tools the model named itself come first (it saw every name in the tool map), then by meaning
        named = [t for t in have if re.search(rf"\b{re.escape(t.name)}\b", need)]
        rest = [t for t in index.rank(have, need, FIND_TOOLS_K) if t not in named]
        found = (named + rest)[:max(FIND_TOOLS_K, len(named) + 3)]
    if not found:
        if ctx.teacher is not None:                  # the teacher can make one (teacher/workshop.py)
            return {"tools": [{"name": "ask_teacher"}],
                    "note": "no tool does that yet; ask_teacher can have one made, or say plainly it cannot be done"}
        return {"tools": [], "note": "no tool for that; say plainly that it cannot be done"}
    return {"tools": [{"name": t.name} for t in found], "note": "these tools can be used now"}


FIND_TOOLS_K = 5


def _system_status(_args: dict, ctx: ToolContext) -> dict:
    info = dict(ctx.system_info()) if ctx.system_info else {}
    info["abilities"] = abilities(ctx)
    return info


TOOLS: tuple[Tool, ...] = (
    Tool("clock_now", "Date and time",
         "Get the current date, time and time zone. Check it before anything that depends on the time "
         "(\"at 1\", \"tonight\", \"in an hour\") instead of guessing.", _schema({}), _now),
    Tool("memory_remember", "Remember something",
         "Save a fact to memory: when the user asks you to remember something, tells you about themselves, "
         "or corrects something you said or remembered; and, after you looked something up or worked something out "
         "that you will need again, the one thing you learned (a note; memory_search finds it later). When it "
         "corrects a memory, give that memory's key in replaces.",
         _schema({"fact": {"type": "string", "description": (
             "the fact as one sentence in the third person, saying who it is about, e.g. "
             "'The user's sister is called Ana.' or 'The assistant's name is Somni.'")},
                  "about": {"type": "string", "description": (
                      "one to three words naming the one thing the fact sets (e.g. preferred name, favourite "
                      "colour, sister's name), so that a later fact about it replaces this one")},
                  "replaces": {"type": "string", "description": (
                      "the key of the memory this corrects (e.g. user/favourite-colour), from the memories you were "
                      "given or memory_search; empty for a new fact")}}, ("fact",)), _remember, acts=True,
         always=True),
    Tool("memory_remember_how", "Remember how",
         "Save how you just did something that worked (the exact steps and devices), when the user asks you to "
         "remember how you did it or to do it that way again.",
         _schema({}), _remember_how, acts=True, tags=("remember how steps procedure method way again same did",)),
    Tool("memory_search", "Search memory",
         "Search your memory for something the user told you before, when it is not in the memories above. "
         "Try other words than the question (for 'what's my name?' search 'name call user').",
         _schema({"query": {"type": "string", "description": "words to look for"}}, ("query",)), _memory_search),
    Tool("sleep_start", "Go to sleep",
         "Go to sleep now to learn from today's conversations. Only when the user asks you to sleep.",
         _schema({}), _sleep, acts=True, only_if_asked=True),
    Tool("home_states", "See devices", "List smart-home devices and their states (lights, switches, speakers, "
         "displays, TVs, sensors, climate). Use search for a room or device name.",
         _schema({"search": {"type": "string", "description": "words in the device name, e.g. 'kitchen'"},
                  "domain": {"type": "string", "description": "device type, e.g. light, switch, climate, sensor"}}),
         _home_states),
    Tool("home_control", "Control a device",
         "Control ONE device (for a whole room or several devices use home_assist, or call this once per "
         "device): turn it on or off, set brightness, color, scene, temperature or volume; play, pause or stop "
         "a speaker, display or TV; launch an app on a TV.",
         _schema({"entity_id": {"type": "string", "description": "the device's id from the list, or its name"},
                  "action": {"type": "string", "enum": ["turn_on", "turn_off", "toggle", "set", "play", "pause",
                                                        "stop", "volume_up", "volume_down", "launch"]},
                  "brightness_pct": {"type": "integer", "description": "0-100, lights only"},
                  "color": {"type": "string", "description": "lights only: a color name (red, teal, purple), "
                                                             "a white (warm white, cool white, daylight, "
                                                             "2700K) or a hex code"},
                  "scene": {"type": "string", "description": "lights only: one of the light's own scenes, "
                                                             "e.g. Cozy, Fireplace, Ocean, Relax"},
                  "temperature": {"type": "number", "description": "target temperature, climate only"},
                  "volume_pct": {"type": "integer", "description": "0-100, with action set, speakers only"},
                  "app": {"type": "string", "description": "app to open with action launch, e.g. Netflix"}},
                 ("entity_id", "action")), _home_control, acts=True),
    Tool("devices_find", "Find devices",
         "Look for smart devices on the home network (lights, plugs, speakers, displays, TVs) when the user "
         "wants to connect or add one, or asks what devices there are.", _schema({}), _devices_find),
    Tool("device_connect", "Connect a device",
         "Connect a device that devices_find found, by its name, or 'all' for everything found.",
         _schema({"name": {"type": "string", "description": "the device's name, or all"}}, ("name",)),
         _device_connect, acts=True, only_if_asked=True),
    Tool("play_music", "Play music",
         "Play music on a speaker or display: internet radio for a genre, mood or station name (jazz, "
         "classical, 80s, BBC Radio 2). To pause or stop it afterwards use home_control.",
         _schema({"device": {"type": "string", "description": "the speaker's name (empty if there is only one)"},
                  "what": {"type": "string", "description": "a genre, mood or station; empty for popular hits"}}),
         _play_music, acts=True),
    Tool("speaker_say", "Say it on a speaker",
         "Say a message out loud on a speaker or display in the house, e.g. 'dinner is ready' on the kitchen "
         "display.",
         _schema({"device": {"type": "string", "description": "the speaker's name"},
                  "message": {"type": "string", "description": "what to say"}}, ("device", "message")),
         _speaker_say, acts=True, only_if_asked=True),
    Tool("google_command", "Tell Google Assistant",
         "Send a command to Google Assistant, for devices set up in the Google Home app "
         "(use home_control first for devices listed above).",
         _schema({"command": {"type": "string", "description": "what to tell Google, e.g. 'turn on the bedroom fan'"}},
                 ("command",)), _google, needs=HOME.id, acts=True, capability=SDK_DOMAIN),
    Tool("home_assist", "Ask Home Assistant",
         "Give Home Assistant's own assistant a smart-home request in plain words. Best for several devices or a "
         "whole room at once ('turn off all the lights', 'turn on the kitchen lights'), timers, scenes, and "
         "anything home_control can't do. It answers what it did.",
         _schema({"request": {"type": "string", "description": "the request in plain English"}}, ("request",)),
         _home_assist, needs=HOME.id, acts=True),
    Tool("home_routine", "Routines",
         "Create, list or delete a routine (a Home Assistant automation) that runs by itself: at a time, at "
         "sunrise or sunset, or when a device changes. What it does is a request in plain words.",
         _schema({"action": {"type": "string", "enum": ["create", "list", "delete"]},
                  "name": {"type": "string", "description": "a short name; for delete, the routine's name"},
                  "do": {"type": "string", "description": "what to do, e.g. 'turn off all the lights'"},
                  "at": {"type": "string", "description": "a time like 22:00 or 7am, or sunrise / sunset"},
                  "days": {"type": "string", "description": "e.g. 'weekdays', 'sat sun'; empty for every day"},
                  "offset_minutes": {"type": "integer",
                                     "description": "minutes after sunrise/sunset (negative: before)"},
                  "device": {"type": "string", "description": "instead of a time: a device's entity_id"},
                  "becomes": {"type": "string", "description": "with device: the state, e.g. on, off, home"}},
                 ("action",)), _home_routine, needs=HOME.id, acts=True,
         only_if_asked=lambda a: a.get("action") in ("create", "delete")),
    Tool("home_discovered", "New devices",
         "Devices Home Assistant found on the network by itself and is waiting to add: list them, or add one "
         "by name (or 'all') when the user wants them added.",
         _schema({"action": {"type": "string", "enum": ["list", "add"]},
                  "name": {"type": "string", "description": "for add: the device's name, or all"}}),
         _home_discovered, needs=HOME.id, acts=True, only_if_asked=lambda a: a.get("action") == "add"),
    Tool("home_organize", "Name and room",
         "Give a Home Assistant device a name and/or put it in a room (made if new), e.g. when the user says "
         "'the new bulb is the office light'. A new WiZ bulb not in Home Assistant yet is added first, "
         "automatically (device: 'the new bulb' or its name from devices_find). Then 'turn off the office' works.",
         _schema({"device": {"type": "string", "description": "the device's entity_id or current name"},
                  "name": {"type": "string", "description": "what to call it, e.g. 'Office light'"},
                  "room": {"type": "string", "description": "the room, e.g. 'Office'"}}, ("device",)),
         _home_organize, needs=HOME.id, acts=True, only_if_asked=True),
    Tool("reminder", "Remind the user",
         "Remind the user of something later: at a time, after a while, or regularly ('remind me in 20 "
         "minutes to check the oven', 'every Monday remind me to take out the trash'). Somni tells them then. "
         "To carry out a request later (devices, music, a briefing), use schedule instead.",
         _schema({"what": {"type": "string", "description": "what to tell the user, e.g. 'check the oven'"},
                  "when": {"type": "string", "description": "e.g. 6pm, 07:30, 'in 20 minutes', 'tomorrow at "
                                                            "9am', tonight"},
                  "days": {"type": "string", "description": "only if the user said it repeats: 'every day', "
                                                            "'weekdays', 'sat sun'. Leave it out for once"},
                  "every_minutes": {"type": "integer", "description": "instead: repeat every N minutes"},
                  "on": {"type": "string", "description": "a speaker to say it on, if the user named one"}},
                 ("what", "when")), _reminder, acts=True),
    Tool("schedule_list", "What is scheduled",
         "List everything scheduled for later or regularly (requests, daily tasks and routines, reminders), "
         "with their ids: to see what will happen, or to check whether a job is still there or was cancelled.",
         _schema({}), _schedule_list),
    Tool("schedule_cancel", "Cancel something scheduled",
         "Cancel something scheduled (a request for later, a daily routine, or a reminder) so it no longer "
         "happens: by its id (schedule_list shows them), words in it ('office lights'), or 'all' for everything.",
         _schema({"which": {"type": "string", "description": "the job's id, words in it, or 'all'"}},
                 ("which",)), _schedule_cancel, acts=True),
    Tool("schedule", "Do it later",
         "Carry out a request later or regularly, when the user asks ('turn the office lights on at 6pm', "
         "'every weekday at 7 give me a briefing'). Only the later part goes here: for 'turn them off, then "
         "back on in ten minutes', turn them off now with the device tool and schedule the turning on. For "
         "'remind me', use reminder; to see or cancel what is scheduled, schedule_list and schedule_cancel.",
         _schema({"do": {"type": "string", "description": "a request to carry out at that time (devices, "
                                                          "music, a briefing), without the time, e.g. 'turn on "
                                                          "the office lights'"},
                  "when": {"type": "string", "description": "e.g. 6pm, 07:30, 'in 20 minutes', 'tomorrow at "
                                                            "9am', tonight"},
                  "days": {"type": "string", "description": "only if the user said it repeats: 'every day', "
                                                            "'weekdays', 'sat sun'. Leave it out for once"},
                  "every_minutes": {"type": "integer", "description": "instead: repeat every N minutes"},
                  "on": {"type": "string", "description": "a speaker to say it on, if the user named one"},
                  "name": {"type": "string", "description": "a short name"}},
                 ("do",)), _schedule, acts=True),
    Tool("news", "News",
         "Headlines: the top stories, or stories about a topic. When the user says they want more or less of a "
         "topic in their news, call it with that topic and preference.",
         _schema({"topic": {"type": "string", "description": "e.g. 'AMD graphics cards'; empty for top stories"},
                  "preference": {"type": "string", "enum": ["", "more", "less"],
                                 "description": "only when the user says they want more or less of the topic"}}),
         _news, only_if_asked=lambda a: a.get("preference") in ("more", "less")),
    Tool("briefing", "Briefing",
         "Everything for a briefing at once: the time, the weather, top stories and stories about the user's "
         "interests. Use it for 'give me a briefing', 'what's new', a morning update.",
         _schema({"place": {"type": "string", "description": "the town the user lives in (from memory)"},
                  "topics": {"type": "string", "description": "the user's interests from memory, comma "
                                                              "separated, e.g. 'AMD, Home Assistant, electric cars'"}}),
         _briefing),
    Tool("web_search", "Search the web",
         "Search the web for facts, news, prices, sports, opening hours or anything you are not sure about "
         "(not the weather: use weather). "
         "Returns results and the relevant text of the top pages.",
         _schema({"query": {"type": "string", "description": "what to search for"}}, ("query",)), _web_search,
         needs=WEB.id),
    Tool("weather", "Weather",
         "Current weather and the forecast for the next seven days in a town. Answer in one or two sentences "
         "with just what was asked.",
         _schema({"place": {"type": "string", "description": "a town or city, e.g. 'Chicago' or 'Paris, France'"}}),
         _weather,
         needs=WEB.id),
    Tool("system_status", "Check my systems",
         "Check Somni's own systems: which model it runs, how many memories and learned experts it has, what is "
         "connected, voice and listening, sleep, and the graphics card. For the computer itself (its disk, memory (RAM), operating system, processor), your model and your history, look_at_myself.",
         _schema({}), _system_status),
    Tool("look_at_myself", "Look at myself",
         "Look at yourself: your body (the computer you run on: its processor, graphics card, memory and disk), your "
         "brain (the model you run on, what your sleeps trained into it, the brains you had before), your history "
         "(your runs, the ones that ended suddenly, your sleeps, your first conversation), or your own design notes "
         "(how your mind, memory and sleep were built; give a name to read one).",
         _schema({"part": {"type": "string", "enum": ["body", "brain", "history", "design"],
                           "description": "what to look at"},
                  "name": {"type": "string", "description": "design: which note to read (leave out for the list)"}},
                 ("part",)), _look_at_myself,
         tags=("myself who what am i my body brain model computer hardware history design how was i made built "
               "sleep memories mind self",)),
    Tool("diagnose", "Look into a problem",
         "Find out why something of yours does not work: what Windows sees (cameras, microphones and whether they "
         "are plugged in), whether Home Assistant's machine runs and answers, and your own recent errors. Use it when "
         "a tool fails or the user asks you to troubleshoot, then tell the user what you found and what would fix it.",
         _schema({"part": {"type": "string", "enum": ["camera", "microphone", "home_assistant", "recent_errors",
                                                       "all"], "description": "what to look into"}}), _diagnose,
         tags=("troubleshoot fix why broken not working problem wrong diagnose check unplugged down offline error "
               "camera microphone home assistant lights connected unavailable",)),
    Tool("run_check", "Run a check on this computer",
         "Run one read-only command on this PC to look into something yourself, as a person troubleshooting would: "
         "ping, ipconfig, arp -a, netsh wlan show ..., nslookup, tracert, netstat, tasklist, route print, "
         "VBoxManage list/showvminfo, or a PowerShell Get-/Test-/Resolve- cmdlet with Select-Object, Where-Object, "
         "Format-Table and the like (Get-NetIPAddress, Get-WinEvent, Get-PnpDevice, Test-Connection ...). Nothing "
         "that changes anything runs. Read what it prints, decide what to check next, and say what you found.",
         _schema({"command": {"type": "string", "description": "one read-only command"}}, ("command",)), _run_check,
         tags=("check command ping ipconfig network wifi why not working troubleshoot investigate look into "
               "address connected reachable offline unavailable powershell windows event log process",)),
    Tool("fix_part", "Restart Home Assistant",
         "Restart Home Assistant's virtual machine when diagnose shows it runs but does not answer. Only when the "
         "user asks you to fix or restart it.",
         _schema({"part": {"type": "string", "enum": ["home_assistant"]}}, ("part",)), _fix_part, acts=True,
         only_if_asked=True, tags=("restart reboot fix repair home assistant lights not answering",)),
    Tool("camera_look", "Look through the camera",
         "Look through your camera right now: who is in view (faces you recognise, by name) and what things are in "
         "view. Use it when the user asks what you see, who is there or whether you can see them.",
         _schema({}), _camera_look),
    Tool("computer_info", "This computer",
         "What this computer knows: where it is (town, from its location service), its time zone, the date and "
         "time. Use it when you need something like where the user is and your memories do not say.",
         _schema({}), _computer_info),
    Tool("web_read", "Read a web page", "Read the text of a web page (for example a search result) to answer from it.",
         _schema({"url": {"type": "string", "description": "the page address, starting with https://"}}, ("url",)),
         _web_read, needs=WEB.id),
    Tool("api_call", "Use your API",
         "Call the API the user connected (see what it is for above). Somni adds the key; never ask for it.",
         _schema({"method": {"type": "string", "enum": ["GET", "POST"]},
                  "path": {"type": "string", "description": "the path after the API address, with any ?query"},
                  "body": {"type": "string", "description": "for POST: the JSON body as text"}}, ("method",)),
         _api_call, needs=API.id, acts=True),
    Tool("email_unread", "Unread email", "List the newest unread emails (sender, subject, date).",
         _schema({"limit": {"type": "integer", "description": "how many, default 5"}}), _email_unread,
         needs=EMAIL.id),
    Tool("email_search", "Search email", "Find emails by sender or subject.",
         _schema({"query": {"type": "string"}, "limit": {"type": "integer"}}, ("query",)), _email_search,
         needs=EMAIL.id),
    Tool("find_tools", "Find a tool", "Find your tools for anything you need to check, look up or do. Say in a "
         "few words what you need; the tools found can be used right away.",
         _schema({"need": {"type": "string", "description": "what you need to do, e.g. 'check the weather'"}},
                 ("need",)), _find_tools),
    Tool("file_read", "Read a file", "Read a file in your workspace: the notes, lists, diaries, plans and documents "
         "kept there (the ones you saved for the user and your own), and code.", _schema({"path": {"type": "string", "description": "the file, e.g. notes/shopping.md"}},
                                              ("path",)), _file_read, tags=("file", "read", "open", "note", "document")),
    Tool("file_write", "Write a file", "Write a file in your workspace (a note, a list, a document, code): when the "
         "user asks you to write, save, note down or make something, or you need to keep something for later. "
         "append adds to the end instead of replacing.",
         _schema({"path": {"type": "string", "description": "the file, e.g. notes/shopping.md"},
                  "text": {"type": "string", "description": "everything the file should hold"},
                  "append": {"type": "boolean"}}, ("path", "text")), _file_write,
         tags=("file", "write", "save", "note", "list", "document", "make", "create")),
    Tool("practice_later", "Practise something tonight", "Something you want to try or get better at in the house "
         "(as you would ask for it, e.g. 'make the office lights fade to blue'): tonight, before you sleep, you try it "
         "several times in a copy of the house, never the real one, and what works is learnt in the sleep. You hear "
         "how it went.",
         _schema({"request": {"type": "string", "description": "what to try, as a request"},
                  "why": {"type": "string", "description": "why you want to try it"}}, ("request",)), _practice_later,
         tags=("practice", "try", "learn", "experiment", "sandbox", "rehearse")),
    Tool("take_on", "Take something on for your own time", "A project or something to learn that you will work on in "
         "your own time, step by step, over days (e.g. 'make a small game', 'learn to draw with SVG'): it becomes one "
         "of your goals, and your free time works on it. Use it when you agree to do something later, so it is not "
         "only words.",
         _schema({"what": {"type": "string", "description": "the project or goal, stated so it can be finished"},
                  "why": {"type": "string", "description": "who asked for it or why you want it"}}, ("what",)),
         lambda args, ctx: _take_on(args, ctx),
         tags=("project", "goal", "later", "free time", "work on", "learn", "build", "make", "plan")),
    Tool("show_user", "Show the user a file", "Open one of your own files (a page you made, a picture, a document) "
         "on the user's screen, in their browser or viewer, to show it to them.",
         _schema({"path": {"type": "string", "description": "the file in your workspace, e.g. cozy_animation.html"}},
                 ("path",)), lambda args, ctx: _show_user(args, ctx),
         tags=("open", "show", "display", "browser", "view", "page", "webpage")),
    Tool("look_at_my_page", "Look at your page", "See how one of your own pages (.html, .svg) or pictures looks: a "
         "browser draws it with no window and your eyes describe it. Use it to check something you made before "
         "showing it, or to find what to fix. Nothing appears on the user's screen.",
         _schema({"path": {"type": "string", "description": "the file in your workspace"},
                  "question": {"type": "string", "description": "what to look for (optional)"}}, ("path",)),
         lambda args, ctx: _look_at_my_page(args, ctx),
         tags=("look", "see", "check", "preview", "page", "render", "screenshot", "how it looks")),
    Tool("play_my_page", "Play your page", "Play one of your own pages (.html: a game, an app) in a browser with no "
         "window: click at x,y, press keys, type, wait, and look; your eyes describe each look (at most 3). Use it "
         "to test that a game or app you made really works before showing it. The page is 1024x768.",
         _schema({"path": {"type": "string", "description": "the page in your workspace, e.g. dot_game.html"},
                  "steps": {"type": "array", "description": 'in order, e.g. [{"click": [500, 300]}, {"key": '
                            '"ArrowLeft"}, {"wait": 500}, {"look": true}]', "items": {
                      "type": "object", "properties": {
                          "click": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
                                    "description": "[x, y] on the 1024x768 page"},
                          "key": {"type": "string", "description": "a key: ArrowLeft, Enter, Space, a, ..."},
                          "type": {"type": "string", "description": "text to type"},
                          "wait": {"type": "number", "description": "milliseconds, at most 5000"},
                          "look": {"type": "boolean", "description": "take a picture now"}}}},
                  "question": {"type": "string", "description": "what to look for (optional)"}}, ("path",)),
         lambda args, ctx: _programs()._play_my_page(args, ctx),
         tags=("play", "test", "try", "game", "click", "press", "page", "app", "works")),
    Tool("run_my_program", "Run your program", "Start one of your own Python programs (.py, e.g. a game with a "
         "window) on the user's screen. Its first run, and each changed version, waits for the user's OK unless "
         "they turned on full access. Then look_at_screen with what=window to see it.",
         _schema({"path": {"type": "string", "description": "the program in your workspace, e.g. snake.py"}},
                 ("path",)), lambda args, ctx: _programs()._run_my_program(args, ctx), acts=True,
         tags=("run", "start", "launch", "open", "program", "app", "game", "window", "python")),
    Tool("stop_my_program", "Stop your program", "Close a program of yours that you started (or all of them).",
         _schema({"path": {"type": "string", "description": "the program; empty: all of them"}}),
         lambda args, ctx: _programs()._stop_my_program(args, ctx),
         tags=("stop", "close", "quit", "end", "program", "window")),
    Tool("look_at_screen", "Look at the screen", "See the user's screen with your eyes: what=screen for the whole "
         "screen, what=window for only the window of the program you started last. Use it to check something "
         "you started, or when the user asks you to look at their screen.",
         _schema({"what": {"type": "string", "enum": ["screen", "window"]},
                  "question": {"type": "string", "description": "what to look for (optional)"}}),
         lambda args, ctx: _programs()._look_at_screen(args, ctx),
         tags=("look", "see", "screen", "window", "screenshot", "display", "monitor", "what's on")),
    Tool("file_list", "List your files", "List the files in your workspace (or one folder of it): the notes, lists and documents kept there.",
         _schema({"folder": {"type": "string", "description": "a folder, or empty for all"}}), _file_list,
         tags=("file", "files", "folder", "list", "documents")),
    Tool("code_run", "Run code", "Run a piece of Python to work something out exactly (sums, dates, conversions, "
         "sorting, text): set result to the answer. It may compute and read, nothing else; to keep it as a tool, "
         "use tool_make. With in_my_folder, it runs in your own folder and may make, change and delete files there "
         "(a project, notes, something to show the user), and nowhere else.",
         _schema({"code": {"type": "string", "description": "Python code that sets result"},
                  "in_my_folder": {"type": "boolean", "description": "run in your own folder, able to make files there"}},
                 ("code",)), _code_run,
         tags=("calculate", "compute", "code", "python", "math", "project make file write build create")),
    Tool("tool_make", "Make a tool", "Write a new tool for something you will need again. The code is one Python "
         "file: Python assignments, then a run function that returns a dict, for example\n"
         + TOOL_FORM + "\nIt is tested and kept: usable at once if it only reads, else after the user's OK. For "
         "hard ones, ask_teacher.",
         _schema({"code": {"type": "string", "description": "the whole tool file"},
                  "need": {"type": "string", "description": "what it is for"}}, ("code",)), _tool_make,
         tags=("tool", "make", "build", "new", "learn", "code")),
    Tool("investigate_later", "Look into it later",
         "Something you could not work out now (why a device is unavailable, why something failed, how to do "
         "something): log it to look into in your own free time, with what you checked so far and what that showed. "
         "If you still cannot work it out then, the teacher is asked how to reason it out.",
         _schema({"what": {"type": "string", "description": "what is wrong or unknown, in one sentence"},
                  "tried": {"type": "string", "description": "what you checked and what it showed"}}, ("what",)),
         lambda args, ctx: _investigate_later(args, ctx),
         tags=("later", "investigate", "look into", "figure out", "work out", "why", "not sure", "stuck", "unknown",
               "troubleshoot", "problem")),
    Tool("ask_teacher", "Ask the teacher for help", "When nothing you have can do what is needed (find_tools found no "
         "tool for it), or it needs code written or something worked out that you cannot do well: ask the teacher. It "
         "works in the background for several minutes, then a new tool is ready or its answer is said in the chat. "
         "kind 'tool' for a new ability to call (convert, calculate, look something up a new way); 'help' for an "
         "explanation or a plan; 'work' for a bigger job that ends in files (a program, a document, a project), "
         "done in your workspace; 'problem' when you are stuck working out why something is wrong (say what you "
         "checked and what it showed): the teacher shows how to reason it out, and you carry out the checks.",
         _schema({"need": {"type": "string", "description": "what is needed, in one or two sentences"},
                  "kind": {"type": "string", "enum": ["tool", "help", "work", "problem"]}}, ("need",)),
         lambda args, ctx: _ask_teacher(args, ctx),
         tags=("teacher", "help", "cannot", "new", "tool", "code", "program", "script", "learn", "build")),
)
BY_NAME = {t.name: t for t in TOOLS}


def _take_on(args: dict, ctx: ToolContext) -> dict:
    what = str(args.get("what", "")).strip()
    if ctx.take_on is None:
        raise ToolFailed("there is no free time here to work on things")
    if not 3 <= len(what) <= 300:
        raise ToolFailed("say what to take on in one short sentence")
    goal = ctx.take_on(what, str(args.get("why", "")).strip())
    return {"goal": goal, "when": "in your own time, step by step; you can see it in your goals"}


def _investigate_later(args: dict, ctx: ToolContext) -> dict:
    """A problem for its own free time (mind/loop.Mind.log_problem)."""
    try:
        return {"logged": ctx.log_problem(str(args.get("what") or ""), str(args.get("tried") or ""))}
    except ValueError as exc:
        raise ToolFailed(str(exc)) from None


def _programs():
    from . import programs
    return programs


def teacher_context(ctx: ToolContext, limit: int = 3000) -> str:
    """What the teacher is sent with a request: the user's words and this request's failed attempts, what was
    sent and the error (2026-12-23: asked blind, the teacher could only guess why tool_make kept failing)."""
    parts = [f"The user said: {ctx.question}"]
    failed = [r for r in ctx.tried if not r.ok and r.name != "ask_teacher"][-4:]
    for r in failed:
        sent = json.dumps(r.arguments, ensure_ascii=False, default=str)
        parts.append(f"Tried {r.name} with {sent[:900]}\nError: {r.error[:400]}")
    return "\n\n".join(parts)[:limit]


def _ask_teacher(args: dict, ctx: ToolContext) -> dict:
    """Somni's request to the teacher (teacher/workshop.py); the work happens in the background."""
    try:
        return ctx.teacher(args.get("need", ""), args.get("kind") or "tool", teacher_context(ctx))
    except ValueError as exc:
        raise ToolFailed(str(exc)) from None


@dataclass
class CallRecord:
    name: str
    arguments: dict
    ok: bool
    result: dict = field(default_factory=dict)
    error: str = ""

    def for_model(self) -> str:
        body = {"result": self.result} if self.ok else {"error": self.error}
        text = json.dumps(body, ensure_ascii=False, default=str)
        return text if len(text) <= MAX_RESULT_CHARS else text[:MAX_RESULT_CHARS] + "…(truncated)"

    def summary(self) -> str:
        """A one-line label for the UI and logs. Cosmetic: it can never fail the answer (2026-12-23: system_status
        has a "devices" list without "count", and the KeyError replaced Somni's whole reply)."""
        try:
            return self._summary()
        except Exception:                       # noqa: BLE001 - a label, never worth an answer
            log.exception("could not summarise %s", self.name)
            return f"{self.name} done"

    def _summary(self) -> str:
        if not self.ok:
            return self.error
        r = self.result
        if "done" in r and r.get("all"):
            return "; ".join(f"{s.get('name', '')} is {s.get('state', 'done')}" for s in r["all"])[:160]
        if "done" in r:
            now = r.get("now") or {}
            return f"{now.get('name', '')} is {now.get('state', 'done')}".strip()
        if "devices" in r:
            return f"{r.get('count', len(r['devices']))} devices"
        if "playing" in r:
            return f"playing {r['playing']} on {r['on']}"
        if "said" in r:
            return f"said on {r['on']}"
        if "found" in r and "count" in r:
            return f"{r['count']} things on the network"
        if "connected" in r or "waiting" in r or "already" in r or "unsupported" in r:
            parts = [f"{k}: {', '.join(v)}" for k, v in r.items() if v]
            return "; ".join(parts)[:160]
        if "first" in r and "scheduled" in r:
            return f"scheduled: {r['scheduled']}"[:160]
        if "cancelled" in r:
            return f"cancelled {len(r['cancelled'])}"
        if "scheduled" in r:
            return f"{r.get('count', len(r['scheduled']))} scheduled"
        if "headlines" in r:
            return f"{len(r['headlines'])} headlines ({r['topic']})"
        if "top_stories" in r:
            return "briefing gathered"
        if "home_assistant_said" in r:
            return f"Home Assistant: {r['home_assistant_said'] or r['result']}"[:160]
        if "created" in r:
            return f"routine '{r['created']}' made"
        if "deleted" in r:
            return f"routine '{r['deleted']}' removed"
        if "routines" in r:
            return f"{r.get('count', len(r['routines']))} routines"
        if "organized" in r:
            return " in ".join(filter(None, [r.get("name") or r["organized"], r.get("room")]))
        if "discovered" in r:
            return f"{r.get('count', len(r['discovered']))} new devices waiting"
        if "added" in r:
            return f"added {', '.join(r['added']) or 'nothing'}"
        if "sent" in r:
            return f"told Google: {r['sent']}"
        if "data" in r or ("text" in r and "url" not in r):
            return "the API answered"
        if "abilities" in r:
            return "checked my systems"
        if "time_zone" in r:
            return f"{r['location']}, {r['time']}"
        if "forecast" in r:
            return f"{r['place']}: {r['now']['temperature']}, {r['now']['sky']}"
        if "results" in r:
            return f"{len(r['results'])} results ({r.get('provider', 'web')})"
        if "text" in r and "url" in r:
            return f"read {r.get('title') or r['url']}"
        if "memories" in r:
            return f"{r['found']} memories found"
        if "messages" in r:
            n = r.get("unread", r.get("found", len(r["messages"])))
            return f"{n} emails"
        if "time" in r:
            return f"{r['date']}, {r['time']}"
        if r.get("saved"):
            return "saved to memory"
        if r.get("sleeping"):
            return "falling asleep after this answer"
        return "done"


def run_tool(name: str, arguments: Any, ctx: ToolContext) -> CallRecord:
    record = _run_tool(name, arguments, ctx)
    ctx.tried.append(record)                    # what this request tried (ask_teacher sends the failures)
    return record


def _run_tool(name: str, arguments: Any, ctx: ToolContext) -> CallRecord:
    tool = BY_NAME.get(name)
    if tool is None or not tool.available(ctx):
        return CallRecord(name, arguments if isinstance(arguments, dict) else {}, False,
                          error=f"there is no tool called {name}")
    for attempt in range(2):
        try:
            args = validate(tool, arguments)
            return CallRecord(name, args, True, tool.run(args, ctx))
        except ToolFailed as exc:
            error = str(exc)
        except Exception as exc:                 # a network error must become an answer, not a crash
            log.exception("tool %s failed", name)
            error = f"{type(exc).__name__}: {exc}"
        if attempt == 0 and _moved(tool, error, ctx):
            continue                             # found it at another address: try once more there
        return CallRecord(name, arguments if isinstance(arguments, dict) else {}, False, error=error)
    raise AssertionError("unreachable")


UNREACHABLE = re.compile(r"cannot reach|timed out|URLError|refused|unreachable|No route|getaddrinfo", re.I)


def _moved(tool: Tool, error: str, ctx: ToolContext) -> bool:
    """The hub a tool needs did not answer: has it moved to another address?"""
    if ctx.relocate is None or not UNREACHABLE.search(error):
        return False
    if tool.needs != HOME.id and "home assistant" not in error.lower():     # home_states spans HA and direct
        return False
    try:
        return bool(ctx.relocate(HOME.id))
    except Exception as exc:                     # looking for it must never break an answer
        log.warning("could not look for Home Assistant: %s", exc)
        return False


def available_tools(ctx: ToolContext) -> list[Tool]:
    return [t for t in TOOLS if t.available(ctx)]


# Every request starts from find_tools: the model decides whether it needs a tool and says what for, and the
# matching tools become usable in that answer (agent._grow_tools). It works the same however many tools there are,
# and the search learns from every call that did the job (tools/lookup.ToolIndex). Measured 2026-11-26 on the chat
# replay (20 cases from real conversations): find_tools only 14/20 and 14/20 in 76-84 s; every tool offered 14/20
# and 13/20 in 115-119 s; the same plus a list of what Somni can do 13/20 and 14/20. Before that it was offered 3
# tools a request picked by words, and it had no schedule tool for "off now, back on in half an hour".
# Training the habit of calling it, on the 29 turns of the week before (scripts/tool_habit_sim.py), gave 11/20: a
# week of mostly lights taught too little and unsettled what came after the first call. Not adopted.
def tool_map(ctx: ToolContext) -> str:
    """Every tool Somni has right now, by name, grouped by the first word of the name (lookup_mode "map"): the model
    sees what exists and picks the tool itself; find_tools gives the ones it names. About 150 tokens for 47 tools."""
    groups: dict[str, list[str]] = {}
    for t in available_tools(ctx):
        if t.name != "find_tools":
            groups.setdefault(t.name.split("_")[0], []).append(t.name)
    parts = [", ".join(sorted(v)) for _k, v in sorted(groups.items())]
    return ("Your tools (find_tools gives you any of them: name the ones you need): " + "; ".join(parts) + ".")


def offered_tools(tools: list[Tool], question: str = "", history: list[dict] = (), index=None) -> list[Tool]:
    """What a request starts with: find_tools and the tools Somni always has (Tool.always); every tool, if there is
    no find_tools to look them up with."""
    finder = [t for t in tools if t.name == "find_tools"]
    return finder + [t for t in tools if t.always and t.name != "find_tools"] if finder else list(tools)


def abilities(ctx: ToolContext) -> str:
    """What Somni can do right now, made from the tools themselves: each available tool's title, and the tools
    whose connection is missing. A new tool or connection changes it with nothing written for it (it was a
    hand-written line per tool until 2026-11-26, and a tool nobody wrote a line for did not exist to Somni). Titles
    only (about 80 tokens, in every request's context): the details are what find_tools is for."""
    have = [t for t in available_tools(ctx) if t.name != "find_tools"]
    can = [t.title.lower() for t in have]
    names = {t.name for t in have}
    missing = []
    for t in TOOLS:
        if t.name not in names and t.needs and not ctx.integration_ready(t.needs) and t.title not in missing:
            missing.append(t.title.lower())
    text = "Right now Somni can: " + "; ".join(can) + "."
    return text + (f" Not connected: {', '.join(missing)}." if missing else "")


def ready_checker(connections) -> Callable[[str], bool]:
    """integration id -> is it connected right now (from the last connection check)."""
    def ready(integration_id: str) -> bool:
        for integ in connections.integrations():
            if integ.id == integration_id:
                return connections.status_of(integ).state is State.CONNECTED
        return False
    return ready
