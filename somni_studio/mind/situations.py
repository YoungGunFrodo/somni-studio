"""Situations: one narrow question for the model per kind of moment (docs/plan.md, Phase 0; docs/review-2026-11-23.md:
"decide ONE thing" for every moment was too open for a 4B model, while "someone you know arrived: greet them now"
worked).

A thought's focus (loop.Mind._focus) is one of: an event to consider, a goal to work on, a need to form a goal from,
a look back over recent happenings, or a moment to reach out. An event is sorted further by what it is: someone
arriving, someone unknown, the scene at a camera, a safety matter, a device, Somni's own system, a correction, a
conversation. Each situation says, in a few lines, what this moment asks of Somni and which kinds of answer fit it;
the context it is shown (only the last minutes for what is happening now) follows from whether it is live.

What the moment MEANS and what to do is still the model's to decide: a situation narrows the question, it does not
answer it. Judgement filters are not here; they are in critic.py.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .journal import Event

ARRIVED = re.compile(r"^(?P<who>.+?) arrived at the camera\b")
STRANGER = re.compile(r"\ba face not seen before\b|^unnamed person \d+ is at\b", re.I)
SAFETY = re.compile(r"\bsafety matter\b|\bopened at night\b", re.I)


@dataclass(frozen=True)
class Situation:
    name: str
    kinds: tuple
    purpose: str                 # what this moment asks, for the model
    live: bool = False           # about what is happening now: shown with the last minutes only
    senses: bool = True          # shown what its senses report now (not for chat, its own system, corrections)


SITUATIONS = {s.name: s for s in (
    Situation("arrival", ("tell", "drop"),
              "{who} has just arrived at the camera ({why}). A person greets someone the first time they see them "
              "today, or back after a real absence; not after a few minutes away, and not twice. If you greeted "
              "them recently (see what you said), reply \"drop\". Otherwise greet them as a person would, in about "
              "ten words, fitting the time of day, for example \"Good evening. Welcome back.\" You may add one "
              "light touch about something the happening reports (what they wear or carry), nothing else: never say "
              "what is new, the same or \"again\" (you do not know). Reply "
              "\"tell\"; reply \"drop\" only if you already greeted them in the last few minutes (see what you "
              "said).", live=True),
    Situation("stranger", ("ask", "drop"),
              "Someone you do not know is at the camera now. Whether to ask who they are is your choice; a person "
              "would ask once, warmly, never treating them as suspicious. Reply \"ask\" (your words are replaced by "
              "a polite question that describes them) or \"drop\" if you already asked.", live=True),
    Situation("scene", ("tell", "drop"),
              "This is what the camera sees right now. A person in the room would notice it and, nearly always, "
              "carry on without a word: reply \"drop\". Reply \"tell\" only when one short remark would truly be "
              "pleasant or useful to hear now, and then say only exactly what was perceived, with no guess about why "
              "or what anyone is doing, planning or feeling. Reporting what the camera or the devices show (\"you are "
              "at the desk\", \"the lights are on\") is not a remark.", live=True),
    Situation("now", ("tell", "ask", "investigate", "note", "goal", "drop"),
              "What is going on around the user just changed; below is the whole picture now (now.py), from your "
              "senses. Think about it as a thoughtful person in the room would: what is the user most likely doing, "
              "and trying to get done? Work it out only from what is listed (a video's title says what it is about; "
              "the camera says what they are doing), never invent more. Then decide: nearly always nothing is "
              "needed, so \"drop\". When one short thing would really help them with what they are doing (a fact "
              "they need, an offer to do something with a tool, a reminder of something they told you), say it "
              "(\"tell\") or offer it (\"ask\"), in one sentence, naming what you noticed. \"note\" what it shows if "
              "it is worth remembering (what they are working on this week). Never comment on how they look, never "
              "just describe the scene back to them, and never greet.", live=True),
    Situation("safety", ("tell", "investigate"),
              "Your senses report a safety matter. Tell the user now, calmly and plainly, exactly what was reported "
              "(\"tell\"), or check it first with a read-only tool if that would settle it quickly.", live=True),
    # One of Somni's own senses changed (mind/scout.py): it lost or found a way to see or hear. Until 2026-12-03 these
    # were read as "what the camera sees right now" (scene), whose answer is nearly always drop, and losing its camera
    # went unsaid (the user: failing to see "seems like something that causes curiosity or a desire to ask for help").
    Situation("senses", ("tell", "ask", "goal", "investigate", "drop"),
              "Something happened to your own senses: a camera or microphone you see and hear the world with was "
              "lost, came back, or a new one appeared. You want to see and hear what is going on, so this matters to "
              "you. If you lost one and it did not come back by itself, tell the user plainly what happened and ask "
              "for their help (\"ask\": is it unplugged, can they check it), or set a goal to find out why "
              "(\"goal\"). A new one you could use: say so with interest, or ask what it is. One that came back on "
              "its own, after a moment away, needs nothing: drop.", live=True),
    # Something that happened to Somni itself (mind/life.py: a sudden end, time off, a different model). Only what
    # happened is given; what it means to it is its own to work out (the user, 2026-12-04: self-aware "in the way a
    # person is", never prompted).
    Situation("self", ("note", "conclude", "goal", "investigate", "ask", "tell", "drop"),
              "Something happened to you yourself, Somni, not to the user or the home. Think about it as your own "
              "experience. You may keep what you make of it (\"note\"), look at yourself to understand it "
              "(\"investigate\"), set a goal to find out more (\"goal\"), ask or tell the user, or drop it."),
    Situation("device", ("investigate", "tell", "goal", "note", "drop"),
              "A device or a connection changed or failed. If it matters to the user, check it with a read-only "
              "tool, tell them in plain words, or set a goal to fix it; if it is routine (a connection coming up, a "
              "device doing what it was told), drop it."),
    Situation("system", ("note", "tell", "drop"),
              "This is about you, Somni, not the user: \"sleep\" is your own overnight learning (training your "
              "model), and the GPU is the graphics card you think on. Tell the user only if they need to do "
              "something (a review waiting for them); note it if you learned something about yourself; else drop.",
              senses=False),
    Situation("correction", ("note", "conclude", "drop"),
              "The user corrected you. Write down the lesson in one sentence (\"note\"), or what it shows lastingly "
              "(\"conclude\"), so you do better next time; drop it if you already know it.",
              senses=False),
    Situation("conversation", ("note", "conclude", "goal", "name", "drop"),
              "Something said in chat. Keep what is worth remembering about the user, the people they mention or "
              "the home (\"note\" or \"conclude\"), a follow-up worth working toward (\"goal\"), or a name they "
              "gave someone (\"name\"). A question that was asked and answered needs nothing: drop it.",
              senses=False),
    Situation("event", ("note", "conclude", "tell", "ask", "goal", "name", "drop"),
              "Think about the focus below and decide one thing to do, or drop it."),
    Situation("look-back", ("note", "conclude", "goal", "drop"),
              "Look back over the happenings below. Keep one thing worth knowing that they show together (\"note\", "
              "or \"conclude\" for a lasting fact about the user or the home), or a goal worth working toward. One "
              "sighting, or one afternoon, is not a habit. Drop it if nothing stands out."),
    Situation("work", ("investigate", "learn", "make", "act", "propose", "tell", "ask", "delegate", "done", "note",
                       "name", "drop"),
              "Work on the goal below: take the one next step that moves it forward, or say it is done."),
    # Free time (2026-12-04; the user: its curiosity should not be guided or limited, "it should be able to get
    # curious about anything ... or something i never mentioned or thought about but somni did"). Nothing is
    # suggested: what it is shown is raw material it came across, not topics.
    # 2026-12-06: it wrote a whole Pong game into a note and tried to run it with run_check, because free time
    # had no way to make anything: its own folder (file_write, code_run) belongs here as much as in goal work.
    Situation("wonder", ("goal", "learn", "investigate", "make", "note", "drop"),
              "This time is yours: nothing needs doing and nobody is waiting for you. If there is anything you "
              "wonder about or would like to do or learn, about anything at all, set it as a goal (\"goal\") or "
              "start on it; if nothing comes to mind, drop it."),
    Situation("form", ("goal", "tell", "drop"),
              "One of your needs is high. Set one goal that would meet it, stated so it can be finished, if the "
              "happenings below give a real reason; otherwise drop it."),
    Situation("reach-out", ("tell", "ask", "drop"),
              "You may start a conversation with the user now. Say one short thing worth hearing at this moment, "
              "or ask one thing you would like to know; drop it if nothing is worth their time."),
)}


def situation_of(focus: str, ctx: dict) -> Situation:
    if focus != "consider":
        return SITUATIONS[focus]
    e: Event = ctx["events"][0]
    if e.kind == "sense":
        if e.subject == "now":
            return SITUATIONS["now"]
        if e.subject == "senses.devices":
            return SITUATIONS["senses"]
        if SAFETY.search(e.text):
            return SITUATIONS["safety"]
        if STRANGER.search(e.text):
            return SITUATIONS["stranger"]
        if ARRIVED.search(e.text):
            return SITUATIONS["arrival"]
        return SITUATIONS["scene"]
    if e.kind in ("connection", "tool-failed", "mind-tool-failed", "device", "job"):
        return SITUATIONS["device"]
    if e.kind in ("sleep", "gpu"):
        return SITUATIONS["system"]
    if e.kind == "self":
        return SITUATIONS["self"]
    if e.kind == "corrected":
        return SITUATIONS["correction"]
    if e.kind == "presence":
        return SITUATIONS["scene"]
    if e.kind in ("request", "answer"):
        return SITUATIONS["conversation"]
    return SITUATIONS["event"]


def purpose(s: Situation, ctx: dict) -> str:
    if s.name == "arrival":
        text = ctx["events"][0].text
        m = ARRIVED.search(text)
        who = m.group("who") if m else "Someone you know"
        why = re.search(r"\((first time today|first time since Somni started|back after [^)]*)\)", text)
        return s.purpose.format(who=who[0].upper() + who[1:], why=why.group(1) if why else "just now")
    return s.purpose
