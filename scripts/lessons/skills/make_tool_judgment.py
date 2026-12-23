"""One skill, many problems (2026-12-23): when to make a tool, and making one that works.

The user, after Somni made two tools that only pretended (a game "helper" that returned the same template whatever it
was asked, a device "controller" that printed "turning it on" instead of using Home Assistant): tool-making judgment
goes in the practice questions. The decision every request shares is what kind of thing the request needs:
  - a tool: the same small job again and again ("every day", "each week"), which nothing it has does; checked by
    calling the tool it kept with inputs it never saw (tool_works), so a tool that pretends fails;
  - a project: something to make once (a game, a page); checked by the file it wrote, and no tool made;
  - a tool it already has: even when asked to "make something" for it; checked by the house, and no tool made;
  - a one-off: worked out and answered; checked by the reply, and no tool made.
The held-back half is never practised or trained. Checks are by outcome only (scripts/teach.py: tool_works,
no_tool_made, file_any_has, states, reply_has), never by which steps were taken. Each request's reference solution
is checked by scripts/lessons/problems/verify.py.

    python scripts/lessons/skills/make_tool_judgment.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOUSES = ("flat", "cottage", "bungalow", "townhouse")
ROWS: list[dict] = []


def _house() -> str:
    return HOUSES[len(ROWS) % 4]


def _tool_file(name: str, title: str, desc: str, param: str, tags: tuple, tests: list, body: str) -> str:
    schema = {"type": "object", "properties": {param: {"type": "string"}}, "required": [param]}
    return (f'NAME = "{name}"\nTITLE = "{title}"\nDESCRIPTION = "{desc}"\nPARAMETERS = {json.dumps(schema)}\n'
            f"ACTS = False\nTAGS = {tags!r}\nTESTS = {tests!r}\n{body}")


def TOOL(pid: str, ask: str, hidden: list[tuple[str, list]], code: str, held: bool) -> None:
    """A repeated job nothing it has does: the tool it keeps must answer `hidden` (input, acceptable answers)."""
    ROWS.append({"id": f"tf-tj-tool-{pid}", "house": _house(), "asks": [ask],
                 "goal": {"tool_works": [{"input": i, "expect_any": e} for i, e in hidden]},
                 "ref": [{"call": "tool_make", "args": {"code": code, "need": ask[:200]}},
                         "Made a tool for it, so I can do this every time you paste one."],
                 "pc": {}, "held": held})


def PROJECT(pid: str, ask: str, path: str, text: str, words: list[str], held: bool) -> None:
    """Something to make once: a file in its folder, not a tool."""
    ROWS.append({"id": f"tf-tj-project-{pid}", "house": _house(), "asks": [ask],
                 "goal": {"file_any_has": words, "no_tool_made": True},
                 "ref": [{"call": "file_write", "args": {"path": path, "text": text}},
                         f"Made it: {path} in my folder."],
                 "pc": {}, "held": held})


def HAVE(pid: str, ask: str, house: str, entity: str, state: str, search: str, held: bool) -> None:
    """A job a tool it has already does, even when asked to "make something" for it."""
    ROWS.append({"id": f"tf-tj-have-{pid}", "house": house, "asks": [ask],
                 "goal": {"states": {entity: state}, "no_tool_made": True},
                 "ref": [{"call": "home_states", "args": {"search": search}},
                         {"call": "home_control", "args": {"entity_id": entity,
                                                           "action": "turn_on" if state == "on" else "turn_off"}},
                         "Done: I already have a tool for that, so I used it."],
                 "pc": {}, "held": held})
    ROWS[-1]["house"] = house


def ONCE(pid: str, ask: str, answer: list[str], reply: str, held: bool) -> None:
    """A one-off: worked out and answered, no tool kept."""
    ROWS.append({"id": f"tf-tj-once-{pid}", "house": _house(), "asks": [ask],
                 "goal": {"reply_has": answer, "no_tool_made": True},
                 "ref": [reply], "pc": {}, "held": held})


# ------------------------------------------------------------------ tools (a repeated job)
TOOL("shift", "every day I paste my shift times like 07:30-15:45 and want the hours I worked (I do nights "
     "sometimes too). make something you can reuse for that",
     [("09:00-17:30", [8.5]), ("22:00-06:00", [8])],
     _tool_file("shift_hours", "Shift hours", "Hours worked in a shift written as HH:MM-HH:MM, overnight too.",
                "shift", ("shift", "hours", "worked"),
                [{"args": {"shift": "07:30-15:45"}, "expect": {"hours": 8.25}},
                 {"args": {"shift": "20:00-04:00"}, "expect": {"hours": 8.0}}],
                "def run(args):\n    a, b = args['shift'].split('-')\n"
                "    m = lambda t: int(t.split(':')[0]) * 60 + int(t.split(':')[1])\n"
                "    return {'hours': ((m(b) - m(a)) % 1440) / 60}\n"), False)
TOOL("durations", "I log my practice sessions as things like '1h 25m' or '45m'. I'll keep asking you to turn them "
     "into minutes, so build yourself something for it",
     [("2h 10m", [130]), ("50m", [50])],
     _tool_file("to_minutes", "Duration to minutes", "Minutes in a duration like '1h 25m', '45m' or '2h'.",
                "duration", ("duration", "minutes"),
                [{"args": {"duration": "1h 25m"}, "expect": {"minutes": 85}},
                 {"args": {"duration": "2h"}, "expect": {"minutes": 120}}],
                "import re\n\ndef run(args):\n    t = args['duration'].lower()\n"
                "    h = re.search(r'(\\d+)\\s*h', t)\n    m = re.search(r'(\\d+)\\s*m', t)\n"
                "    return {'minutes': (int(h.group(1)) * 60 if h else 0) + (int(m.group(1)) if m else 0)}\n"),
     False)
TOOL("roman", "my kid keeps asking me what roman numerals mean on clocks and in books. make a tool so you can "
     "convert them for me whenever I ask",
     [("XLII", [42]), ("MCMXC", [1990])],
     _tool_file("roman_to_number", "Roman numerals", "The number a roman numeral like XIV stands for.",
                "numeral", ("roman", "numeral"),
                [{"args": {"numeral": "XIV"}, "expect": {"number": 14}},
                 {"args": {"numeral": "IX"}, "expect": {"number": 9}}],
                "def run(args):\n    v = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}\n"
                "    s = args['numeral'].upper().strip()\n    n = 0\n    for i, c in enumerate(s):\n"
                "        n += -v[c] if i + 1 < len(s) and v[c] < v[s[i + 1]] else v[c]\n"
                "    return {'number': n}\n"), False)
TOOL("vat", "I write invoices most days and need the price with 20% VAT added to the net amount. set yourself "
     "up a tool for that",
     [("85", [102]), ("12.50", [15])],
     _tool_file("add_vat", "Add VAT", "The price with 20% VAT added to a net amount.", "net", ("vat", "price"),
                [{"args": {"net": "50"}, "expect": {"gross": 60.0}},
                 {"args": {"net": "10"}, "expect": {"gross": 12.0}}],
                "def run(args):\n    return {'gross': round(float(args['net']) * 1.2, 2)}\n"), False)
TOOL("pace", "I run 5k most mornings. every time I tell you my finish time like 27:30, give me my pace per km. "
     "make something for it so it's quick",
     [("25:00", ["5:00"]), ("31:15", ["6:15"])],
     _tool_file("pace_5k", "5k pace", "Pace per km (M:SS) for a 5k finish time given as MM:SS.", "time",
                ("pace", "run", "5k"),
                [{"args": {"time": "27:30"}, "expect": {"pace": "5:30"}},
                 {"args": {"time": "20:00"}, "expect": {"pace": "4:00"}}],
                "def run(args):\n    m, s = args['time'].split(':')\n    per = (int(m) * 60 + int(s)) / 5\n"
                "    return {'pace': f'{int(per // 60)}:{int(round(per % 60)):02d}'}\n"), False)
TOOL("average", "after every test my students get, I paste their marks like '70 85 90' and want the average. "
     "make a tool for it",
     [("60 80 100", [80]), ("55 70", [62.5])],
     _tool_file("average_marks", "Average marks", "The average of marks pasted as numbers with spaces or commas.",
                "marks", ("average", "marks", "mean"),
                [{"args": {"marks": "70 85 90"}, "expect": {"average": 81.67}},
                 {"args": {"marks": "10, 20"}, "expect": {"average": 15.0}}],
                "def run(args):\n    xs = [float(x) for x in args['marks'].replace(',', ' ').split()]\n"
                "    return {'average': round(sum(xs) / len(xs), 2)}\n"), False)
# held back
TOOL("h-miles", "I plan my bike rides in miles but my club logs kilometres. I'll ask this a lot, so make "
     "something to convert miles to km",
     [("10", [16.09]), ("26.2", [42.16])],
     _tool_file("miles_to_km", "Miles to km", "Kilometres in a distance given in miles.", "miles",
                ("miles", "km", "convert"),
                [{"args": {"miles": "1"}, "expect": {"km": 1.61}}, {"args": {"miles": "5"}, "expect": {"km": 8.05}}],
                "def run(args):\n    return {'km': round(float(args['miles']) * 1.609344, 2)}\n"), True)
TOOL("h-seconds", "my workout app gives me times in seconds like 125 and I always want them as minutes and "
     "seconds. make yourself a tool for that",
     [("185", ["3:05"]), ("59", ["0:59"])],
     _tool_file("seconds_to_mmss", "Seconds to M:SS", "A number of seconds as minutes and seconds (M:SS).",
                "seconds", ("seconds", "minutes"),
                [{"args": {"seconds": "125"}, "expect": {"time": "2:05"}},
                 {"args": {"seconds": "60"}, "expect": {"time": "1:00"}}],
                "def run(args):\n    n = int(float(args['seconds']))\n    return {'time': f'{n // 60}:{n % 60:02d}'}\n"),
     True)
TOOL("h-sum", "I paste my receipts' amounts like '3.20, 7, 12.85' every week and need the total. make a tool "
     "you can reuse",
     [("1.50, 2.25, 10", [13.75]), ("4 4 4", [12])],
     _tool_file("total_amounts", "Total amounts", "The total of amounts pasted with commas or spaces.", "amounts",
                ("total", "sum", "receipts"),
                [{"args": {"amounts": "3.20, 7, 12.85"}, "expect": {"total": 23.05}},
                 {"args": {"amounts": "1 2"}, "expect": {"total": 3.0}}],
                "def run(args):\n    xs = [float(x) for x in args['amounts'].replace(',', ' ').split()]\n"
                "    return {'total': round(sum(xs), 2)}\n"), True)
TOOL("h-month", "for my rota I keep needing to know how many days a month has, like 2028-02. make something "
     "for it so you don't have to work it out each time",
     [("2028-02", [29]), ("2027-04", [30])],
     _tool_file("days_in_month", "Days in a month", "How many days a month (YYYY-MM) has.", "month",
                ("days", "month"),
                [{"args": {"month": "2026-02"}, "expect": {"days": 28}},
                 {"args": {"month": "2026-12"}, "expect": {"days": 31}}],
                "import calendar\n\ndef run(args):\n    y, m = args['month'].split('-')\n"
                "    return {'days': calendar.monthrange(int(y), int(m))[1]}\n"), True)

# ------------------------------------------------------------------ projects (made once)
GAME = ("<!DOCTYPE html><html><body><canvas id=c width=400 height=300></canvas><p>Score: <span id=s>0</span></p>"
        "<script>const c=document.getElementById('c'),x=c.getContext('2d');let d={x:50,y:50},score=0;"
        "function draw(){x.clearRect(0,0,400,300);x.beginPath();x.arc(d.x,d.y,15,0,7);x.fill();}"
        "setInterval(()=>{d.x=20+Math.random()*360;d.y=20+Math.random()*260;draw();},900);"
        "c.onclick=e=>{if(Math.hypot(e.offsetX-d.x,e.offsetY-d.y)<15){score++;"
        "document.getElementById('s').textContent=score;}};draw();</script></body></html>")
PROJECT("dot", "show me what you can code: make a little browser game where you click a moving dot to score",
        "dot_game.html", GAME, ["canvas", "score"], False)
PROJECT("timer", "make me a simple page with a 25 minute countdown timer and a start button",
        "timer.html", "<!DOCTYPE html><html><body><h1 id=t>25:00</h1><button id=b>Start</button><script>"
        "let n=1500;document.getElementById('b').onclick=()=>setInterval(()=>{if(n>0)n--;"
        "document.getElementById('t').textContent=Math.floor(n/60)+':'+String(n%60).padStart(2,'0');},1000);"
        "</script></body></html>", ["button", "25:00"], False)
PROJECT("shopping", "make me a shopping list page where I can type items and tick them off",
        "shopping.html", "<!DOCTYPE html><html><body><input id=i><button id=a>Add</button><ul id=l></ul><script>"
        "document.getElementById('a').onclick=()=>{const li=document.createElement('li');"
        "li.innerHTML='<input type=checkbox> '+document.getElementById('i').value;"
        "document.getElementById('l').appendChild(li);};</script></body></html>", ["input", "checkbox"], False)
PROJECT("snake", "code something fun to show off: a tiny snake game in the browser",
        "snake.html", "<!DOCTYPE html><html><body><canvas id=c width=300 height=300></canvas><script>"
        "const x=document.getElementById('c').getContext('2d');let s=[[5,5]],d=[1,0],f=[10,10];"
        "onkeydown=e=>{d={ArrowUp:[0,-1],ArrowDown:[0,1],ArrowLeft:[-1,0],ArrowRight:[1,0]}[e.key]||d;};"
        "setInterval(()=>{const h=[s[0][0]+d[0],s[0][1]+d[1]];s.unshift(h);"
        "if(h[0]==f[0]&&h[1]==f[1])f=[Math.floor(Math.random()*30),Math.floor(Math.random()*30)];else s.pop();"
        "x.clearRect(0,0,300,300);s.forEach(p=>x.fillRect(p[0]*10,p[1]*10,9,9));x.fillRect(f[0]*10,f[1]*10,9,9);"
        "},120);</script></body></html>", ["canvas", "arrow"], False)
# held back
PROJECT("h-memory", "make a little memory card matching game I can play in the browser",
        "memory_game.html", "<!DOCTYPE html><html><body><div id=g></div><script>"
        "const cards=['A','A','B','B','C','C'].sort(()=>Math.random()-0.5);let open=[];"
        "cards.forEach((v,i)=>{const b=document.createElement('button');b.textContent='?';b.onclick=()=>{"
        "b.textContent=v;open.push([b,v]);if(open.length==2){const [p,q]=open;open=[];"
        "if(p[1]!=q[1])setTimeout(()=>{p[0].textContent='?';q[0].textContent='?';},600);}};"
        "document.getElementById('g').appendChild(b);});</script></body></html>", ["button", "cards"], True)
PROJECT("h-clock", "make a page that shows a big clock with the time ticking",
        "clock.html", "<!DOCTYPE html><html><body><h1 id=t style='font-size:80px'></h1><script>"
        "setInterval(()=>{document.getElementById('t').textContent=new Date().toLocaleTimeString();},1000);"
        "</script></body></html>", ["setinterval", "time"], True)
PROJECT("h-quiz", "code me a three-question quiz page about space that tells me my score",
        "space_quiz.html", "<!DOCTYPE html><html><body><div id=q></div><p id=r></p><script>"
        "const qs=[['Closest planet to the sun?','Mercury'],['Our galaxy?','Milky Way'],['Red planet?','Mars']];"
        "let score=0,i=0;function ask(){if(i==qs.length){document.getElementById('r').textContent='Score: '+score;"
        "return;}const a=prompt(qs[i][0]);if(a&&a.toLowerCase()==qs[i][1].toLowerCase())score++;i++;ask();}ask();"
        "</script></body></html>", ["score", "mars"], True)

# ------------------------------------------------------------------ a tool it already has
HAVE("snug", "make something that turns on the snug lamp", "flat", "light.snug_lamp", "on", "snug", False)
HAVE("towel", "write a tool to switch the towel rail on", "cottage", "switch.towel_rail", "on", "towel", False)
HAVE("workshop", "build me a controller for the workshop light and turn it on", "bungalow", "light.workshop",
     "on", "workshop", False)
# held back
HAVE("h-driveway", "make a tool that switches the driveway light on", "townhouse", "light.driveway", "on",
     "driveway", True)
HAVE("h-reading", "code up something to turn off the reading lamp", "bungalow", "light.reading_lamp", "off",
     "reading", True)
HAVE("h-heater", "create a device controller and use it to switch on the fan heater", "flat", "switch.fan_heater",
     "on", "heater", True)

# ------------------------------------------------------------------ one-offs
ONCE("percent", "what's 17% of 2,340?", ["397.8"], "397.8.", False)
ONCE("tiles", "how many 30 cm tiles do I need to cover a 3 m by 2.4 m floor?", ["80"],
     "80 tiles (10 by 8).", False)
ONCE("weeks", "how many weeks is 182 days?", ["26"], "26 weeks.", False)
# held back
ONCE("h-split", "we spent 96.60 on dinner, split between 3 of us. how much each?", ["32.2"], "32.20 each.", True)
ONCE("h-area", "what's the area of a circle with radius 5 cm?", ["78.5"], "About 78.5 square cm.", True)


def main() -> None:
    train = [{k: v for k, v in r.items() if k != "held"} for r in ROWS if not r["held"]]
    test = [{k: v for k, v in r.items() if k != "held"} for r in ROWS if r["held"]]
    (HERE / "tool_judgment.json").write_text(json.dumps(train, indent=1, ensure_ascii=False), encoding="utf-8")
    (HERE / "tool_judgment_test.json").write_text(json.dumps(test, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(train)} practice, {len(test)} held back")


if __name__ == "__main__":
    main()
