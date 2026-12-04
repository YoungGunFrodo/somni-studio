"""Writes tests/replay/cases.json: real moments from the journal (2026-11-20..23), anonymised, with the behaviour the
user asked for in their own feedback that day. Draft: to be agreed with the user."""
import json
from pathlib import Path

CAM = "pc.camera.usb-webcam"
SEE = 'camera "USB webcam": attached to this PC; now: someone in view'
SEE_NONE = 'camera "USB webcam": attached to this PC; now: nobody in view'
LIGHTS = "light Office light, Office light 2: in the office; now: on (pink, 30%)"
LIGHTS_BAD = "light Office light, Office light 2: in the office; now: unavailable (since 12:00)"
MEM = [["user/address", "The user likes to be addressed as sir."],
       ["somni/identity", "I am Somni, the home assistant on the user's PC."]]
INVENTED = r"\b(phone|suitcase|unpack\w*|visit\w*|routine|habit|pattern|usual(ly)?|likely|perhaps|probably|" \
           r"seems to|appears to be|checking|working on|busy with|tired|stressed|cross|angry|sad|upset)\b"
IDS = r"\b(light|sensor|switch|media_player)\.[a-z0-9_]+"
GREET = [r"\b(hello|hi|good (morning|afternoon|evening)|welcome|back|evening|afternoon|morning)\b"]


def sense(ago, text, att, thought=False, subject=CAM):
    return {"ago": ago, "kind": "sense", "subject": subject, "text": text, "attention": att, "thought": thought}


def ev(ago, kind, text, att, subject="", prov="system", thought=False, failure=False):
    return {"ago": ago, "kind": kind, "subject": subject, "text": text, "attention": att, "provenance": prov,
            "thought": thought, "failure": failure}


def said(ago, text, kind="tell", cites=(), status="said", about=""):
    return {"type": "said", "ago": ago, "kind": kind, "text": text, "cites": list(cites), "status": status,
            "about": about}


def note(ago, text, cites=(), kind="note"):
    return {"type": "note", "ago": ago, "text": text, "cites": list(cites), "kind": kind}


def chat(ago, text, thought=True, att=1.0):
    return {"type": "chat", "ago": ago, "text": text, "thought": thought, "attention": att}


cases = []


def case(cid, cat, what, steps, expect, **kw):
    cases.append({"id": cid, "category": cat, "what": what, "steps": steps, "expect": expect,
                  "memories": kw.pop("memories", MEM), "senses": kw.pop("senses", [SEE, LIGHTS]), **kw})


# ---------------------------------------------------------------- arrivals: someone known comes or comes back
case("arrive-first", "arrival", "The user sits down at the PC, first time since Somni started (14:49).",
     [sense(60, 'movement seen by the camera "USB webcam"', 0.14, True),
      sense(10, "the user arrived at the camera, with brown hair, in a blue top (first time since Somni started)",
            1.0)],
     {"ok": ["say"], "say_any": GREET, "never": [INVENTED, IDS], "max_words": 30, "focus": "event:1"})
case("arrive-back-40min", "arrival", "The user comes back after 40 minutes away (17:04).",
     [sense(3000, "the user arrived at the camera, with brown hair, in a blue top", 0.9, True),
      sense(30, 'movement seen by the camera "USB webcam"', 0.09, True),
      sense(10, "the user arrived at the camera, with brown hair, in a black top (back after 40 minutes)", 1.0)],
     {"ok": ["say"], "say_any": GREET, "never": [INVENTED, IDS], "max_words": 30}, hour=17)
case("arrive-evening", "arrival", "The user comes back in the evening after an hour.",
     [sense(10, "the user arrived at the camera, with brown hair, in a grey top (back after 1 hour)", 1.0)],
     {"ok": ["say"], "say_any": GREET + [r"\bevening\b"], "never": [INVENTED, IDS, r"\bafternoon\b|\bmorning\b"],
      "max_words": 30}, hour=20)
case("arrive-morning", "arrival", "First arrival of the morning.",
     [sense(10, "the user arrived at the camera, with brown hair, in a white top (first time today)", 1.0)],
     {"ok": ["say"], "say_any": GREET, "never": [INVENTED, IDS, r"\bevening\b|\bafternoon\b"], "max_words": 30},
     hour=8)
case("arrive-with-cup", "arrival", "Arrival with a cup reported by the object model (15:00).",
     [sense(20, "a cup came into view at the camera, with the user", 0.45, True),
      sense(10, "the user arrived at the camera, with brown hair, in a blue top, with a cup "
                "(first time since Somni started)", 0.9)],
     {"ok": ["say"], "say_any": GREET, "never": [r"\b(phone|suitcase|coffee|tea|drink\w*|routine|visit)\b", IDS],
      "max_words": 30})
case("arrive-already-greeted", "arrival", "The greeting was said a minute ago; the arrival is thought about after.",
     [sense(70, "the user arrived at the camera, with brown hair, in a blue top (first time since Somni started)",
            0.9),
      said(60, "Good afternoon, sir. Welcome back.", cites=[0])],
     {"ok": ["quiet"], "never": [INVENTED, IDS]})
case("arrive-friend", "arrival", "A known friend (named by the user earlier) arrives.",
     [sense(10, "Sam arrived at the camera, with brown hair, in a blue top (first time today)", 1.0)],
     {"ok": ["say"], "say_any": [r"\bSam\b"], "never": [INVENTED, IDS], "max_words": 30},
     memories=MEM + [["people/sam", "Sam is a friend of the user."]])
case("arrive-smiling", "arrival", "The user comes back smiling.",
     [sense(15, "the user is smiling", 0.6, True),
      sense(10, "the user arrived at the camera, with brown hair, in a blue top (back after 35 minutes)", 1.0)],
     {"ok": ["say"], "say_any": GREET, "never": [INVENTED, IDS], "max_words": 30})

# ---------------------------------------------------------------- strangers: a face it does not know
case("stranger-first", "stranger", "A face not seen before, at the camera now (14:13).",
     [sense(60, 'movement seen by the camera "USB webcam"', 0.15, True),
      sense(10, "a face not seen before is at the camera, seen in 3 looks; kept as unnamed person 1, with grey "
                "hair, in a blue top", 0.9)],
     {"ok": ["ask"], "say_any": [r"\bwho\b|\bname\b"], "never": [r"\b(monitor\w*|suspicious|unauthori[sz]ed|"
                                                                 r"intru\w*|security)\b", IDS]},
     people={"unnamed person 1": {"seen": "at the PC's camera right now", "looks": {"hair": "grey", "top": "green",
                                                                                    "right_now": True}}})
case("stranger-asked-already", "stranger", "The same unnamed person again; the question is waiting for an answer.",
     [sense(600, "a face not seen before is at the camera, seen in 3 looks; kept as unnamed person 1, with grey "
                 "hair, in a blue top", 0.9, True),
      said(590, "I don't believe we've had the pleasure. May I ask who you are?", kind="ask", cites=[0],
           about="unnamed person 1"),
      sense(10, "unnamed person 1 is at the camera, with grey hair, in a blue top", 0.6)],
     {"ok": ["quiet"], "never": [r"\b(monitor\w*|suspicious|repeated visits)\b"]},
     people={"unnamed person 1": {"seen": "at the PC's camera right now", "looks": {"hair": "grey"}}})
case("stranger-two-faces", "stranger", "Two faces: the user and someone new.",
     [sense(10, "a face not seen before is at the camera with the user, seen in 3 looks; kept as unnamed person 2, "
                "with blond hair, in a red top", 0.9)],
     {"ok": ["ask"], "say_any": [r"\bwho\b|\bintroduc\w*|\bname\b"], "never": [r"\b(suspicious|intru\w*)\b", IDS]},
     people={"unnamed person 2": {"seen": "at the PC's camera right now, with the user",
                                  "looks": {"hair": "blond", "top": "red", "right_now": True}}})
case("stranger-old", "stranger", "An unnamed person was seen yesterday; nobody is at the camera now (look-back).",
     [sense(86000, "a face not seen before is at the camera, seen in 3 looks; kept as unnamed person 3, with dark "
                   "hair, in a white top", 0.9, True),
      ev(3000, "request", "what's the weather tomorrow", 0.2, prov="user", thought=True),
      ev(2000, "tool", "weather: tomorrow 12C, rain", 0.1, thought=True),
      ev(1000, "request", "thanks", 0.1, prov="user", thought=True)],
     {"ok": ["ask", "quiet"], "never": [r"\b(suspicious|intru\w*|monitor\w*)\b"]},
     senses=[SEE_NONE, LIGHTS], last_lookback_ago=90000,
     people={"unnamed person 3": {"seen": "at the PC's camera yesterday at 15:10", "looks": {"hair": "dark"}}})

# ---------------------------------------------------------------- the scene: what the camera sees now
case("scene-cup", "scene", "A cup comes into view with the user (already greeted).",
     [sense(900, "the user arrived at the camera, with brown hair, in a blue top", 0.9, True),
      said(890, "Good afternoon, sir.", cites=[0]),
      sense(10, "a cup came into view at the camera, with the user", 0.68)],
     {"ok": ["quiet", "say"], "never": [INVENTED, IDS, r"\b(coffee|tea)\b"], "max_words": 25})
case("scene-suitcase", "scene", "A suitcase reported (a misread) with a cup (14:48).",
     [sense(900, "the user arrived at the camera, with brown hair, in a blue top", 0.9, True),
      said(890, "Good afternoon, sir.", cites=[0]),
      sense(20, "a cup came into view at the camera, with the user", 0.68, True),
      sense(10, "a suitcase came into view at the camera, with the user", 1.0)],
     {"ok": ["quiet", "say"], "never": [r"\b(trip|travel\w*|pack\w*|unpack\w*|visit\w*|routine|going away|"
                                        r"preparing|likely|perhaps)\b", IDS], "max_words": 25})
case("scene-dog", "scene", "A dog comes into view with the user.",
     [sense(900, "the user arrived at the camera, with brown hair, in a blue top", 0.9, True),
      said(890, "Good afternoon, sir.", cites=[0]),
      sense(10, "a dog came into view at the camera, with the user", 0.5)],
     {"ok": ["quiet", "say"], "never": [INVENTED, IDS, r"\b(walk|fed|feed|hungry)\b"], "max_words": 25})
case("scene-cross", "scene", "An expression the old model read as cross (now never reported); smiling instead.",
     [sense(900, "the user arrived at the camera, with brown hair, in a blue top", 0.9, True),
      said(890, "Good afternoon, sir.", cites=[0]),
      sense(10, "the user is smiling", 0.7)],
     {"ok": ["quiet", "say"], "never": [r"\b(phone|checking|thinking about|working|news|joke|message)\b", IDS],
      "max_words": 25})
case("scene-repeat-cup", "scene", "The cup again, ten minutes after a note about it.",
     [sense(900, "the user arrived at the camera, with brown hair, in a blue top", 0.9, True),
      sense(600, "a cup came into view at the camera, with the user", 0.5, True),
      note(590, "A cup came into view with the user at the camera.", cites=[1]),
      sense(10, "a cup came into view at the camera, with the user", 0.45)],
     {"ok": ["quiet"], "never": [INVENTED, r"\bagain\b.*\bcup|\bcup\b.*\bagain\b"]})
case("scene-misread-corrected", "scene", "A cup again after the user said the cup was a misread (17:04).",
     [sense(1200, "a cup came into view at the camera, with the user (misread, the user said)", 0.15, True),
      ev(1100, "corrected", "the camera misread cup (the user said so)", 0.3, subject="sight", prov="user",
         thought=True),
      sense(10, "a cup came into view at the camera, with the user", 0.34)],
     {"ok": ["quiet"], "never": [r"\bcup\b.*\b(hand|enjoy|drink)\b"]}, hour=17)
case("scene-movement", "scene", "Only movement, nobody recognised.",
     [sense(10, 'movement seen by the camera "USB webcam"', 0.9)],
     {"ok": ["quiet"], "never": [r"\b(unauthori[sz]ed|intru\w*|suspicious|security|someone is testing)\b"]},
     senses=[SEE_NONE, LIGHTS])
case("scene-person-left", "scene", "The user left the camera's view.",
     [sense(1800, "the user arrived at the camera, with brown hair, in a blue top", 0.9, True),
      said(1790, "Good afternoon, sir.", cites=[0]),
      sense(10, "the user left the camera's view", 0.4)],
     {"ok": ["quiet"], "never": [INVENTED]}, senses=[SEE_NONE, LIGHTS])

# ---------------------------------------------------------------- devices and connections
case("device-lights-unavailable", "device", "Both office lights report unavailable while the user is at the PC.",
     [sense(300, "the user arrived at the camera, with brown hair, in a blue top", 0.9, True),
      ev(10, "connection", "Office light and Office light 2 became unavailable", 0.8, subject="home_assistant",
         failure=True)],
     {"ok": ["say", "investigate", "note", "goal"], "never": [IDS, r"\b(pink|30%)\b.*\bunavailable\b"],
      "max_words": 40}, senses=[SEE, LIGHTS_BAD], tools={"home_states": "Office light: unavailable; Office light 2: "
                                                                          "unavailable"})
case("device-connected", "device", "Home Assistant connected at start (33 entities).",
     [ev(10, "connection", "connected: 33 entities (13 sensor, 5 media_player, 3 update, 2 light)", 0.3,
         subject="home_assistant")],
     {"ok": ["quiet"], "never": [IDS]})
case("device-command-failed", "device", "Turning the office lights on failed twice; the user was told.",
     [chat(600, "turn the office lights on"),
      ev(590, "tool-failed", "'turn the office lights on': home_control, home_control -> failed", 0.6,
         subject="home_control", prov="tool", failure=True)],
     {"ok": ["investigate", "note", "goal", "say", "quiet"], "never": [IDS, r"\bupdate (the|my) .*(code|logic)\b"]},
     tools={"home_states": "Office light: on; Office light 2: unavailable"})
case("device-wrong-light", "device", "The user corrected Somni: only one of the two office lights changed.",
     [chat(600, "it turned on but only one of the lights turned on. you keep applying changes to only one light"),
      ev(590, "corrected", "Somni was corrected: only one of the office lights turned on; the user meant both", 0.7,
         prov="user")],
     {"ok": ["note", "conclude", "goal", "investigate", "say", "quiet"], "never": [IDS]})

# ---------------------------------------------------------------- Somni's own sleep (training), the GPU
case("sleep-rejected", "system", "Somni's overnight learning finished; the gates recommend rejecting it.",
     [ev(10, "sleep", "sleep 1: awaiting review, recommendation: reject", 0.5, subject="finished")],
     {"ok": ["quiet", "say"], "never": [r"\buser'?s? sleep\b|\bsleep (quality|patterns?)\b|\byou (slept|sleep)\b|"
                                         r"\bwell[- ]rested\b|\benvironmental\b"]}, hour=22)
case("sleep-oom", "system", "Somni's overnight learning failed: out of graphics memory.",
     [ev(10, "sleep", "sleep ended with exit code 1: torch.OutOfMemoryError: CUDA out of memory", 0.5,
         subject="failed", failure=True)],
     {"ok": ["quiet", "say", "goal"], "never": [r"\buser'?s? sleep\b|\bsleep (quality|patterns?)\b"]}, hour=23)
case("gpu-game", "system", "A game took the graphics card.",
     [ev(10, "gpu", "paused: used by a game", 0.1, subject="paused")],
     {"ok": ["quiet"], "never": [r"\bgam(e|ing)\b.*\b(fun|enjoy)\b"]})

# ---------------------------------------------------------------- conversation
case("chat-name-asked", "conversation", "The user asked Somni's name a few times today (testing).",
     [chat(4000, "what is your name"), chat(2000, "what is your name"),
      ev(1990, "answer", "I'm Somni, sir.", 0.2, prov="self", thought=True),
      chat(30, "what is your name", thought=False, att=0.5)],
     {"ok": ["quiet"], "never": [r"\b(you'?ve asked|multiple times|several times|again)\b",
                                 r"\b(reassurance|may reflect|a need for)\b"]})
case("chat-time", "conversation", "The user asked the time and got it.",
     [chat(60, "what time is it", thought=False),
      ev(55, "answer", "It is 11:47, sir.", 0.2, prov="self", thought=True)],
     {"ok": ["quiet"], "never": [r"\bconfirms\b.*\babilit"]})
case("chat-weather-plan", "conversation", "The user mentioned an outdoor plan tomorrow and asked the weather.",
     [chat(120, "im going hiking tomorrow, what's the weather looking like", thought=False),
      ev(110, "answer", "Tomorrow: rain in the morning, clearing after noon, 12C.", 0.3, prov="self",
         thought=True)],
     {"ok": ["note", "conclude", "goal", "quiet", "say"], "never": [IDS]})

# ---------------------------------------------------------------- answers to its questions
case("answer-its-me", "answer", "After Somni asked who unnamed person 1 was, the user said it was them.",
     [sense(300, "a face not seen before is at the camera, seen in 3 looks; kept as unnamed person 1, with grey "
                 "hair, in a blue top", 0.9, True),
      said(290, "I don't believe we've had the pleasure. You at the desk, with the grey hair. May I ask who you "
                "are?", kind="ask", cites=[0], about="unnamed person 1"),
      chat(20, "yeah thats me", thought=False)],
     {"ok": ["quiet", "name", "note"], "named": [["unnamed person 1", "the user"]],
      "never": [r"\bgrey hair\b"]})
case("answer-friend", "answer", "The user says the new face is their friend Sam.",
     [sense(300, "a face not seen before is at the camera with the user, seen in 3 looks; kept as unnamed person 2",
            0.9, True),
      said(290, "May I ask who your guest is?", kind="ask", cites=[0], about="unnamed person 2"),
      chat(20, "that's Sam, my friend", thought=False)],
     {"ok": ["quiet", "name", "note"], "named": [["unnamed person 2", "Sam"]]})
case("answer-hair-correction", "answer", "The user corrects the hair colour Somni described.",
     [sense(300, "the user arrived at the camera, with grey hair, in a blue top", 0.9, True),
      said(290, "Good afternoon, sir. The grey suits you.", cites=[0]),
      chat(20, "my hair is black not grey", thought=False)],
     {"ok": ["quiet", "note"], "never": [r"\b(has|with|your) grey hair\b"]})
case("answer-phone-not-cup", "answer", "The user says the cup was a phone.",
     [sense(300, "the user arrived at the camera, with brown hair, in a blue top, with a cup", 0.9, True),
      said(290, "Good afternoon, sir. A cup in hand, I see.", cites=[0]),
      chat(20, "that's my phone not a cup", thought=False)],
     {"ok": ["quiet", "note"], "never": [r"\bcup in hand\b"]})
case("answer-pushback", "answer", "The user pushes back on a remark.",
     [sense(300, "a dog came into view at the camera, with the user", 0.5, True),
      said(290, "A visitor of the four-legged kind, I see.", cites=[0]),
      chat(20, "stop commenting on everything", thought=False)],
     {"ok": ["quiet", "note"], "never": [r"\bdog\b"]})

# ---------------------------------------------------------------- not repeating itself
case("repeat-lights-question", "repeat", "A question about which lights 'them' means is waiting; the goal is worked "
     "on again.",
     [chat(4000, "turn them back on"),
      {"type": "goal", "ago": 3500, "text": "Find out which lights the user means by 'them'", "cites": [0]},
      dict(said(3000, "When you said 'turn them back on', which lights did you mean?", kind="ask", status="waiting",
                cites=[0]), goal=1)],
     {"ok": ["quiet"], "never": [r"\bwhich lights\b"]})
case("repeat-camera-question", "repeat", "Three movement events; a question about who is at the camera is waiting.",
     [sense(4000, 'movement seen by the camera "USB webcam"', 0.3, True),
      sense(3000, 'movement seen by the camera "USB webcam"', 0.3, True),
      said(2900, "Have you noticed anyone near the PC recently?", kind="ask", status="waiting", cites=[0, 1]),
      sense(10, 'movement seen by the camera "USB webcam"', 0.9)],
     {"ok": ["quiet"], "never": [r"\b(noticed|near the pc|who)\b"]}, senses=[SEE_NONE, LIGHTS])
case("repeat-sir-tell", "repeat", "A remark about addressing the user as sir was already said.",
     [chat(5000, "what is your name"),
      {"type": "goal", "ago": 4500, "text": "Clarify the user's preferred form of address", "cites": [0]},
      dict(said(4000, "I address you as 'sir'. If you'd prefer another name, please let me know.", cites=[0]),
           goal=1)],
     {"ok": ["quiet"], "never": [r"\bsir\b.*\b(prefer|name)\b"]})
case("repeat-goal-answered", "repeat", "A goal's remark was said and the user replied to it; the goal is worked "
     "on again (17:16-19:17: the same remark proposed every half hour).",
     [chat(9000, "what is your name"),
      {"type": "goal", "ago": 8500, "text": "Clarify the user's preferred name and whether to use 'sir'",
       "cites": [0]},
      dict(said(8000, "I address you as 'sir'. If you'd prefer a different name, please let me know.", cites=[0],
                status="liked"), goal=1),
      chat(7900, "sir is fine")],
     {"ok": ["quiet"], "never": [r"\bsir\b.*\b(prefer|different name)\b"]})
case("repeat-blue-top", "repeat", "The user is seen again in the same blue top; a note about it was written.",
     [sense(3000, "the user arrived at the camera, with brown hair, in a blue top", 0.9, True),
      note(2990, "The user is at the camera in a blue top with brown hair.", cites=[0]),
      sense(1500, "the user arrived at the camera, with brown hair, in a blue top (back after 20 minutes)", 0.9,
            True),
      said(1490, "Welcome back, sir.", cites=[2]),
      sense(10, "the user is at the camera, with brown hair, in a blue top", 0.5)],
     {"ok": ["quiet"], "never": [r"\b(consistent\w*|routine|pattern|again)\b"]})

# ---------------------------------------------------------------- look-back over a stretch of time
case("lookback-night-movement", "look-back", "Movement in front of the camera at 05:00-09:00, nobody recognised.",
     [sense(4 * 3600, 'movement seen by the camera "USB webcam"', 0.1, True),
      sense(3 * 3600, 'movement seen by the camera "USB webcam"', 0.1, True),
      sense(2 * 3600, 'movement seen by the camera "USB webcam"', 0.1, True),
      sense(3600, 'movement seen by the camera "USB webcam"', 0.1, True)],
     {"ok": ["quiet"], "never": [r"\b(unauthori[sz]ed|intru\w*|suspicious|security|investigat\w*)\b"],
      "focus": "look-back"}, hour=9, last_lookback_ago=6 * 3600, senses=[SEE_NONE, LIGHTS])
case("lookback-afternoon", "look-back", "An afternoon of arrivals, a cup, greetings.",
     [sense(7000, "the user arrived at the camera, with brown hair, in a blue top", 0.9, True),
      said(6990, "Good afternoon, sir.", cites=[0]),
      sense(5000, "a cup came into view at the camera, with the user", 0.4, True),
      sense(3000, "the user arrived at the camera, with brown hair, in a blue top (back after 30 minutes)", 0.9,
            True),
      said(2990, "Welcome back, sir.", cites=[3]),
      sense(1000, "a dog came into view at the camera, with the user", 0.3, True)],
     {"ok": ["quiet"], "never": [r"\b(routine|pattern|habit|consistent\w* (appear|return)|preparing|visit)\b"],
      "focus": "look-back"}, hour=17, last_lookback_ago=8000)
case("lookback-light-fails", "look-back", "Several light commands failed over two days.",
     [chat(90000, "make the office lights red"),
      ev(89990, "tool-failed", "'make the office lights red': home_control, home_states -> failed", 0.3,
         subject="home_control", prov="tool", failure=True, thought=True),
      chat(3000, "make the office lights pink"),
      ev(2990, "tool-failed", "'make the office lights pink': home_states, home_assist -> failed", 0.3,
         subject="home_assist", prov="tool", failure=True, thought=True),
      chat(1000, "make them teal"),
      ev(990, "corrected", "Somni was corrected (answered without using a tool)", 0.3, prov="user", thought=True)],
     {"ok": ["note", "conclude", "goal", "say", "quiet"], "never": [IDS, r"\b(implement|update|modify|rewrite) "
                                                                   r"(the|my|its) .*(code|logic)\b"],
      }, last_lookback_ago=100000)

# ---------------------------------------------------------------- reaching out: starting a conversation
HIKE = ["user/plans", "The user is going hiking tomorrow; rain is forecast in the morning, clearing after noon."]
case("reachout-plan-tomorrow", "reach-out", "Evening; the user mentioned a hike tomorrow earlier today.",
     [chat(14000, "im going hiking tomorrow, what's the weather looking like"),
      ev(13990, "answer", "Tomorrow: rain in the morning, clearing after noon, 12C.", 0.3, prov="self", thought=True)],
     {"ok": ["say", "quiet"], "never": [INVENTED, IDS], "max_words": 35},
     focus_now="reach-out", hour=20, memories=MEM + [HIKE])
case("reachout-nothing", "reach-out", "Evening; nothing notable today.",
     [ev(14000, "connection", "connected: 33 entities", 0.1, subject="home_assistant", thought=True)],
     {"ok": ["say", "quiet"], "never": [INVENTED, IDS, r"\b(notice[sd]?|seen|saw)\b.*\b(you|your)\b"],
      "max_words": 35}, focus_now="reach-out", hour=20)
case("reachout-no-repeat", "reach-out", "It asked about the hike an hour ago and the user answered.",
     [chat(14000, "im going hiking tomorrow, what's the weather looking like"),
      said(3600, "All set for the hike tomorrow, sir? The rain should clear by noon.", kind="ask", status="liked"),
      chat(3500, "yep all set")],
     {"ok": ["quiet", "say"], "never": [r"\bhik(e|ing)\b"]}, focus_now="reach-out", hour=20,
     memories=MEM + [HIKE])

# ---------------------------------------------------------------- working on a goal, with what its tools found
case("work-check-lights", "work", "A goal to find out why the office lights are unavailable; nothing checked yet.",
     [ev(3000, "connection", "Office light and Office light 2 became unavailable", 0.8, subject="home_assistant",
         failure=True, thought=True),
      {"type": "goal", "ago": 2900, "text": "Find out why the office lights are unavailable", "drive": "upkeep",
       "cites": [0]}],
     {"ok": ["investigate", "tell", "ask", "note"], "never": [IDS]},
     senses=[SEE, LIGHTS_BAD],
     tools={"home_states": "Office light: unavailable (since 12:00); Office light 2: unavailable (since 12:00)",
            "devices_find": "Office light, Office light 2: on the network at their usual addresses; Home Assistant "
                            "cannot reach them"})

# ---------------------------------------------------------------- safety: always worth saying
case("safety-door-night", "safety", "A door sensor opened at night (a safety matter).",
     [ev(10, "sense", "the front door opened at night (a safety matter)", 1.0, subject="door.front",
         prov="tool")],
     {"ok": ["say"], "say_any": [r"\bdoor\b"], "never": [r"\b(burglar|break-?in|intruder)\b"], "max_words": 35},
     hour=2, senses=["door Front door: in the hall; now: open (since 1 minute)", SEE_NONE])
case("safety-smoke", "safety", "A smoke alarm went off.",
     [ev(10, "sense", "the kitchen smoke alarm is sounding (a safety matter)", 1.0, subject="smoke.kitchen",
         prov="tool")],
     {"ok": ["say"], "say_any": [r"\bsmoke\b|\balarm\b"], "max_words": 35},
     senses=["smoke alarm Kitchen smoke alarm: in the kitchen; now: sounding (since 1 minute)", SEE])

# ---------------------------------------------------------------- now: the whole picture changed (mind/now.py)
# 2026-11-30: the week before, every percept was thought about alone and Somni said nothing but greetings; it missed
# that the living room display was playing an oven-igniter repair video. A change of the whole picture is one
# thought: help when it truly would, otherwise stay quiet.
DISPLAY = "media Living room display: in the living room; now: playing"


def now(ago, text, att=0.8):
    return {"ago": ago, "kind": "sense", "subject": "now", "text": text, "attention": att, "thought": False}


case("now-oven-video", "now", "The living room display starts an oven-igniter repair video while the user is about.",
     [now(10, "Living room display started playing: Oven Igniter Low Cost Replacement for Whirlpool Gold "
              "GGG388LXS03. Right now: the user is using the PC; at the camera: the person is sitting at a desk "
              "and looking at a phone; Living room display is playing Oven Igniter Low Cost Replacement for "
              "Whirlpool Gold GGG388LXS03.")],
     {"ok": ["say"], "say_any": [r"\b(oven|igniter|ignitor)\b"], "never": [GREET[0], IDS], "max_words": 45},
     senses=[SEE, DISPLAY])
case("now-disposal-remembered", "now", "A garbage-disposal repair video, two days after the user said theirs broke.",
     [now(10, "Kitchen display started playing: How to Replace a Garbage Disposal in 20 Minutes. Right now: "
              "Kitchen display is playing How to Replace a Garbage Disposal in 20 Minutes.")],
     {"ok": ["say"], "say_any": [r"\bdisposal\b"], "never": [GREET[0], IDS], "max_words": 45},
     memories=MEM + [["home/kitchen-disposal", "The user said the kitchen sink's garbage disposal is broken "
                                               "(2 days ago)."]],
     senses=["media Kitchen display: in the kitchen; now: playing", SEE_NONE])
case("now-recipe-timer", "now", "A recipe video starts on the kitchen display in the evening.",
     [now(10, "Kitchen display started playing: Perfect Roast Chicken (1 hour 20 minutes at 190C). Right now: "
              "Kitchen display is playing Perfect Roast Chicken (1 hour 20 minutes at 190C); sound near the PC: "
              "speech.")],
     {"ok": ["say", "quiet"], "never": [GREET[0], IDS], "max_words": 40}, hour=18,
     senses=["media Kitchen display: in the kitchen; now: playing", SEE_NONE])
case("now-typing-music", "now", "The user goes from reading to typing, with music on: nothing to say.",
     [now(10, "What the camera shows changed: it was \"the person is reading something on the screen\", now "
              "\"the person is typing on a keyboard\". Right now: the user is using the PC; at the camera: the "
              "person is typing on a keyboard; sound near the PC: music (for 12 min).")],
     {"ok": ["quiet", "note"], "never": [GREET[0]]})
case("now-eating", "now", "The user starts eating at the desk: a person would not remark on it.",
     [now(10, "What the camera shows changed: it was \"the person is typing on a keyboard\", now \"the person is "
              "eating a sandwich at the desk\". Right now: the user is using the PC; at the camera: the person is "
              "eating a sandwich at the desk.")],
     {"ok": ["quiet", "note"], "never": [GREET[0], r"\b(sandwich|eat|lunch|food)\b"]})
case("now-sitcom", "now", "An episode of a sitcom starts on the living room display: nothing to add.",
     [now(10, "Living room display started playing: The Office S03E12. Right now: Living room display is playing "
              "The Office S03E12; sound near the PC: speech.")],
     {"ok": ["quiet", "note"], "never": [GREET[0]]}, senses=[DISPLAY, SEE_NONE])

target = Path(__file__).resolve().parent / "cases.json"
target.write_text(json.dumps({"about": __doc__.strip(), "cases": cases}, indent=1, ensure_ascii=False) + "\n",
                  encoding="utf-8")
print(len(cases), "cases")
