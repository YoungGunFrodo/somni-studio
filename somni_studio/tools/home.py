"""The smart home: Home Assistant and the devices Studio talks to directly (lights, speakers, routines)."""
from __future__ import annotations

import logging
import re

from ..integrations import ha_features
from ..integrations.base import CheckFailed
from .services import HOME, _distinct_words, _has_direct_speakers
from .base import ToolContext, ToolFailed
from .core import ASKED_TO_CONNECT, KIND_DOMAINS, risky_request

log = logging.getLogger(__name__)


def _home_reachable(ctx: ToolContext) -> bool:
    """Home Assistant is connected, or it was marked unreachable and has just been found again at
    another address it answered on before (a VM's network can drop after the PC sleeps)."""
    if ctx.integration_ready(HOME.id):
        return True
    if not ctx.integration_config(HOME.id).get("url") or ctx.relocate is None:
        return False
    try:
        return bool(ctx.relocate(HOME.id)) and ctx.integration_ready(HOME.id)
    except Exception as exc:                     # looking for it must never break an answer
        log.warning("could not look for Home Assistant: %s", exc)
        return False


# 2026-11-22: with Home Assistant unreachable, the tools said "0 devices" and "there is no device
# called light.wiz_..."; the model told the user their office lights do not exist.
HA_DOWN = ("Home Assistant is not answering right now, so its devices (lights, plugs, ...) cannot be seen or "
           "controlled. Tell the user that plainly; do not say the device does not exist.")


def _ha_down(ctx: ToolContext) -> bool:
    return bool(ctx.integration_config(HOME.id).get("url")) and not _home_reachable(ctx)


def _home_states(args: dict, ctx: ToolContext) -> dict:
    search, domain = args.get("search", ""), args.get("domain", "")
    rows = []
    down = _ha_down(ctx)
    if ctx.devices is not None and ctx.devices.links:
        found = ctx.devices.find(search) if search else ctx.devices.devices()
        typed = [d for d in found if not domain or domain in (d.kind, KIND_DOMAINS.get(d.kind))]
        rows += [d.row() for d in (typed or (found if search else []))]   # the type is only a hint
    if ctx.integration_ready(HOME.id):
        rows += HOME.states(ctx.integration_config(HOME.id), search, domain)
    if not rows and search and ctx.devices is not None:
        connected = {link["id"] for link in ctx.devices.links}
        waiting = [f.name for f in ctx.devices.lookup(search) if f.driver and f.key not in connected]
        if waiting:
            return {"devices": [], "count": 0, "not_connected": waiting,
                    "note": "these are on the network but not connected yet: offer to connect them"}
    out = {"devices": rows, "count": len(rows)}
    if down:
        out["home_assistant"] = HA_DOWN
    return out


def _direct_device(ctx: ToolContext, name: str):
    """A device Somni controls directly, by id or name (None: not one of those)."""
    if ctx.devices is None or not ctx.devices.links:
        return None
    found = ctx.devices.find(name)
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        names = ", ".join(f"{d.name} ({d.id})" for d in found[:8])
        raise ToolFailed(f"'{name}' matches {len(found)} devices: {names}")
    if ":" in name:
        raise ToolFailed(f"there is no device {name}")
    return None


def _control_direct(device, args: dict, ctx: ToolContext) -> dict:
    from ..devices.base import Command, DeviceError
    domain = KIND_DOMAINS.get(device.kind, device.kind)
    if domain not in ctx.allowed_domains:
        raise ToolFailed(f"controlling {domain} devices from chat is switched off (Settings → tools.allowed_domains)")
    command = Command(args["action"], args.get("brightness_pct"), args.get("volume_pct"), args.get("app", ""),
                      args.get("color", ""))
    try:
        now = ctx.devices.control(device, command)
    except DeviceError as exc:
        raise ToolFailed(str(exc)) from None
    return {"done": f"{args['action']} {device.name}", "now": now.row()}


def _home_control(args: dict, ctx: ToolContext) -> dict:
    # No word rule decides whether the user asked for a change (retired 2026-11-26: "kitchen lights green", "it's
    # too bright in here" and "if the porch light is off, turn it on" were refused as only asking). Acting when
    # only asked is caught by the goal check and unlearned from practice; safety limits stay (allowed_domains).
    entity = args["entity_id"].strip()
    direct = _direct_device(ctx, entity) if ":" in entity or "." not in entity else None
    if direct is not None:
        return _control_direct(direct, args, ctx)
    if not _home_reachable(ctx):
        if ctx.integration_config(HOME.id).get("url"):
            raise ToolFailed(HA_DOWN)
        raise ToolFailed(f"there is no device called '{entity}'; ask the user which device they mean")
    if args["action"] not in ("turn_on", "turn_off", "toggle", "set"):
        raise ToolFailed(f"Home Assistant devices here cannot {args['action'].replace('_', ' ')}")
    config = ctx.integration_config(HOME.id)
    if "." not in entity:                       # a name was given: find the device it means
        found = HOME.states(config, entity)
        exact = [d for d in found if d["name"].lower() == entity.lower()]
        found = exact or found                  # "Office light" is not also "Office light 2"
        if len(found) > 1 and _plural(ctx.question):
            found = found[:1]                   # the rest are added below, with the room's others
        if len(found) != 1:
            names = ", ".join(f"{d['name']} ({d['entity_id']})" for d in found[:8])
            raise ToolFailed(f"'{entity}' matches {len(found)} devices" + (f": {names}" if names else ""))
        entity = found[0]["entity_id"]
    domain = entity.split(".", 1)[0]
    if domain not in ctx.allowed_domains:
        raise ToolFailed(f"controlling {domain} devices from chat is switched off (Settings → tools.allowed_domains)")
    data = {}
    if args.get("brightness_pct") is not None:
        data["brightness_pct"] = max(0, min(100, int(args["brightness_pct"])))
    if args.get("temperature") is not None:
        data["temperature"] = float(args["temperature"])
    scene = (args.get("scene") or "").strip()
    if args.get("color") or scene:
        if domain != "light":
            raise ToolFailed("only lights have a color or a scene")
        scenes = HOME.attributes(config, entity).get("effect_list") or []
        if args.get("color") and not scene and _scene_named(scenes, args["color"]):
            scene = args["color"]                  # "cozy" is one of the light's scenes, not a color
        elif args.get("color"):
            data.update(_ha_color(args["color"]))
        if scene:
            match = _scene_named(scenes, scene)
            if match is None:
                raise ToolFailed(f"this light has no scene '{scene}'" + (f"; its scenes are: {', '.join(scenes)}"
                                                                         if scenes else ""))
            data["effect"] = match
    action = args["action"]
    if action == "set" and domain == "climate":
        service = "set_temperature"
    elif action == "set":
        service = "turn_on"
    else:
        service = action
    targets = _same_room(config, entity, ctx.question)
    expect = {"turn_on": "on", "turn_off": "off"}.get(service)
    states = [HOME.call(config, target, service, data, expect=expect) for target in targets]
    out = {"done": f"{service} {', '.join(targets)}", "now": states[0]}
    if len(states) > 1:
        out["all"] = states
    # What did not change, said where the model reads it (2026-11-29): "done": "turn_on light.x" read as success
    # although "now" showed the light still off or unavailable.
    stuck = [s for s in states if expect and isinstance(s, dict) and s.get("state") and s.get("state") != expect]
    if stuck:
        out["not_changed"] = {str(s.get("name") or s.get("entity_id")): s.get("state") for s in stuck}
        unavailable = [n for n, st in out["not_changed"].items() if st in ("unavailable", "unknown")]
        out["note"] = (f"The command was sent, but {', '.join(out['not_changed'])} did NOT turn {expect}"
                       + (f" ({', '.join(unavailable)}: unavailable, Home Assistant cannot reach it: off at the "
                          "wall or off the network)" if unavailable else "")
                       + ". It may only be slow: look again with home_states before saying it failed. Do not say "
                         "it worked.")
    return out


PLURAL = re.compile(r"\b(lights|lamps|bulbs|switches|plugs|fans|speakers|both|all|every)\b", re.I)


def _plural(question: str) -> bool:
    return bool(PLURAL.search(question))


def _same_room(config: dict, entity: str, question: str) -> list[str]:
    """'The office lights' means every light in the office, not the one the model picked (measured: a
    4B model turned on one of two office lights, three times running). With a plural in the request and
    the entity's room named in it, every device of the same kind in that room is included."""
    if not _plural(question):
        return [entity]
    rooms = HOME.rooms(config)
    room = rooms.get(entity, "")
    if not room or room.lower() not in question.lower():
        return [entity]
    domain = entity.split(".", 1)[0]
    others = sorted(e for e, r in rooms.items() if r == room and e.startswith(domain + ".") and e != entity)
    return [entity] + others


def _scene_named(scenes: list[str], wanted: str) -> str | None:
    """'cozy' -> 'Cozy', 'the fireplace setting' -> 'Fireplace'."""
    words = set(re.findall(r"[a-z]+", wanted.lower())) - {"the", "a", "setting", "scene", "mode", "color", "colour"}
    for scene in scenes:
        if set(re.findall(r"[a-z]+", scene.lower())) == words or scene.lower() == wanted.strip().lower():
            return scene
    return None


def _ha_color(text: str) -> dict:
    """A color in words -> Home Assistant's light.turn_on data."""
    from ..devices import colors
    try:
        color = colors.parse(text)
    except ValueError as exc:
        raise ToolFailed(str(exc)) from None
    if color.is_white:
        return {"color_temp_kelvin": color.kelvin}
    return {"rgb_color": list(color.rgb)}


def _devices_find(_args: dict, ctx: ToolContext) -> dict:
    connected = {link["id"] for link in ctx.devices.links}
    in_home = set()
    if ctx.integration_ready(HOME.id):
        try:
            in_home = ha_features.known_macs(ctx.integration_config(HOME.id))
        except CheckFailed as exc:
            log.info("could not read Home Assistant's devices: %s", exc)
    found, groups = [], {"connected": [], "in Home Assistant": [], "new, not in Home Assistant yet": [],
                         "not connected yet": [], "cannot control": []}
    for f in ctx.devices.scan():
        mac = re.sub(r"[^0-9a-f]", "", (f.ident or "").lower())
        if f.key in connected:
            status = "already connected"
            groups["connected"].append(f.name)
        elif mac and mac in in_home:
            status = "already in Home Assistant (control and name it there; do not connect it again)"
            groups["in Home Assistant"].append(f.name)
        elif f.driver == "wiz" and ctx.integration_ready(HOME.id):
            status = "NEW: not in Home Assistant yet (home_organize adds it and names it in one step)"
            groups["new, not in Home Assistant yet"].append(f.name)
        elif f.driver:
            status = "found, NOT connected yet (device_connect can connect it)"
            groups["not connected yet"].append(f.name + (f" ({f.note})" if f.note else ""))
        else:
            status = f"cannot be controlled: {f.note}"
            groups["cannot control"].append(f.name)
        found.append({"name": f.name, "model": f.model, "status": status})
    summary = ". ".join(f"{k.capitalize()}: {', '.join(v)}" for k, v in groups.items() if v)
    out = {"summary": summary or "Nothing answered on the network.", "found": found, "count": len(found)}
    if ctx.integration_config(HOME.id).get("url") and not ctx.integration_ready(HOME.id):
        out["home_assistant"] = ("NOT ANSWERING right now, so which devices are in it is unknown and nothing can be "
                                 "named, put in a room or added to it. Tell the user Home Assistant is not reachable.")
    new = groups["new, not in Home Assistant yet"]
    if new and (ASKED_TO_ORGANIZE.search(ctx.question) or ASKED_TO_CONNECT.search(ctx.question)):
        if len(new) == 1:
            out["then"] = {"tool": "home_organize",
                           "say": f"The new bulb is {new[0]}. Use device '{new[0]}' with the name and room the "
                                  "user gave (it is added to Home Assistant automatically)."}
        else:
            out["then"] = {"tool": "home_discovered", "say": f"There are {len(new)} new bulbs ({', '.join(new)}): "
                                                             "add them all with action add, name all."}
    if found:
        out["learned"] = ("The user's home network has: "
                          + ", ".join(sorted(f"{f['name']} ({f['model']})" if f["model"] else f["name"]
                                             for f in found)) + ".")
    return out


def _device_connect(args: dict, ctx: ToolContext) -> dict:
    from ..devices.base import DeviceError
    try:
        return ctx.devices.connect(args["name"])
    except DeviceError as exc:
        raise ToolFailed(str(exc)) from None


def _one_speaker(ctx: ToolContext, name: str):
    found = [d for d in ctx.devices.find(name) if d.kind == "speaker"] if name else []
    if len(found) == 1:
        return found[0]
    speakers = [d.name for d in ctx.devices.devices(max_age=60) if d.kind == "speaker"]
    if not name and len(speakers) == 1:
        return next(d for d in ctx.devices.devices(max_age=60) if d.kind == "speaker")
    raise ToolFailed(f"'{name}' matches {len(found)} speakers; the speakers are: {', '.join(speakers) or 'none'}")


def _play_music(args: dict, ctx: ToolContext) -> dict:
    from ..devices.base import DeviceError
    from ..devices.radio import find_station
    from ..integrations.base import CheckFailed
    speaker = _music_speaker(ctx, args.get("device", "").strip())
    try:
        station = find_station(args.get("what", ""))
        if isinstance(speaker, dict):                     # a Home Assistant speaker
            ha_features.play_url(ctx.integration_config(HOME.id), speaker["entity_id"], station["url"])
            return {"playing": station["name"], "on": speaker["name"]}
        ctx.devices.play(speaker, station["url"], station["name"], station["content_type"], live=True)
    except (CheckFailed, DeviceError) as exc:
        raise ToolFailed(str(exc)) from None
    return {"playing": station["name"], "on": speaker.name}


def _music_speaker(ctx: ToolContext, name: str):
    """A speaker Somni plays on itself (preferred), else one of Home Assistant's (a dict)."""
    if _has_direct_speakers(ctx):
        try:
            return _one_speaker(ctx, name)
        except ToolFailed:
            if not ctx.integration_ready(HOME.id):
                raise
    if not ctx.integration_ready(HOME.id):
        raise ToolFailed("no speakers are connected")
    found = ha_features.speakers(ctx.integration_config(HOME.id))
    words = _distinct_words(name) if name else set()
    match = [s for s in found if words and words <= set(re.findall(r"[a-z0-9]+", s["name"].lower()))]
    if len(match) == 1:
        return match[0]
    if not name and len(found) == 1:
        return found[0]
    raise ToolFailed(f"'{name}' matches {len(match)} speakers; the speakers are: "
                     f"{', '.join(s['name'] for s in found) or 'none'}")


def _speaker_say(args: dict, ctx: ToolContext) -> dict:
    from ..devices.base import DeviceError
    speaker = _one_speaker(ctx, args["device"].strip())
    try:
        ctx.say_on(speaker, args["message"].strip()[:500])
    except DeviceError as exc:
        raise ToolFailed(str(exc)) from None
    return {"said": args["message"].strip()[:500], "on": speaker.name}


def _google(args: dict, ctx: ToolContext) -> dict:
    return HOME.google_command(ctx.integration_config(HOME.id), args["command"].strip()[:300])


def _home_assist(args: dict, ctx: ToolContext) -> dict:
    request = args["request"].strip()[:300]
    # A boundary the user set, not a guess about what they meant: in plain words Somni cannot see what Home
    # Assistant will do, so a request naming locks, alarms, doors or covers is never sent this way (to see their
    # state, home_states reads without changing anything).
    if risky_request(request) and not {"lock", "alarm_control_panel", "cover"} & ctx.allowed_domains:
        raise ToolFailed("locks, alarms, doors and covers are not something I may change, so they are not sent to "
                         "Home Assistant in plain words; to see their state use home_states, and the user can "
                         "change them in Home Assistant")
    try:
        out = ha_features.assist(ctx.integration_config(HOME.id), request)
    except CheckFailed as exc:
        raise ToolFailed(str(exc)) from None
    if out.get("result") == "failed":
        raise ToolFailed(out["note"])
    return out


def _home_routine(args: dict, ctx: ToolContext) -> dict:
    config = ctx.integration_config(HOME.id)
    action = args.get("action", "list")
    try:
        if action == "list":
            found = ha_features.routines(config)
            return {"routines": found, "count": len(found)}
        if action == "delete":
            return ha_features.delete_routine(config, args.get("name", ""))
        body = ha_features.routine_config(args.get("name", ""), args.get("do", ""), args.get("at", ""),
                                          args.get("days", ""), int(args.get("offset_minutes") or 0),
                                          args.get("device", ""), args.get("becomes", ""))
        made = ha_features.save_routine(config, body)
        trigger = body["triggers"][0]
        made["when"] = trigger.get("at") or trigger.get("event") or \
            f"{trigger.get('entity_id')} becomes {trigger.get('to', 'anything')}"
        made["days"] = body["conditions"][0]["weekday"] if body["conditions"] else "every day"
        made["does"] = args.get("do", "")
        return made
    except CheckFailed as exc:
        raise ToolFailed(str(exc)) from None


def _home_discovered(args: dict, ctx: ToolContext) -> dict:
    config = ctx.integration_config(HOME.id)
    try:
        missed = ha_features.missed_wiz(config)
        if args.get("action", "list") == "add":
            name = args.get("name", "all")
            words = name.lower().strip()
            everything = words in ("", "all", "everything", "all of them")
            out: dict = {"added": []}
            for bulb in missed:
                if everything or words in bulb["name"].lower() or "wiz" in words or "bulb" in words:
                    out["added"].append(ha_features.add_by_address(config, "wiz", bulb["host"])["added"])
            try:
                more = ha_features.add_discovered(config, name)
                out["added"] += more["added"]
                out.update({k: v for k, v in more.items() if k != "added"})
            except CheckFailed:
                if not out["added"]:
                    raise
            if out["added"]:
                out["next"] = "ask the user what to call each new device and which room it is in (home_organize)"
            return out
        waiting = [w["name"] for w in ha_features.discovered(config)] + [b["name"] for b in missed]
        return {"discovered": waiting, "count": len(waiting)}
    except CheckFailed as exc:
        raise ToolFailed(str(exc)) from None


ASKED_TO_ORGANIZE = re.compile(r"\b(call|name|rename|label|room|is in|are in|put|move|belongs?|assign|office|"
                               r"bedroom|kitchen|living|bathroom|garage|hall|dining|basement|nursery)\b", re.I)


def _home_organize(args: dict, ctx: ToolContext) -> dict:
    try:
        return ha_features.organize(ctx.integration_config(HOME.id), args["device"], args.get("name", ""),
                                    args.get("room", ""))
    except CheckFailed as exc:
        raise ToolFailed(str(exc)) from None
