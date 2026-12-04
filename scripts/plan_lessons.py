"""The lessons in plan form: training data for the planner (engine/planner.py), checked in the practice house.

The planner tied the tool loop on the multi-step exam and lost elsewhere (2026-12-03, docs/experiments.md): k7 and
the lessons taught the loop's form (call, read, call again), and the planner's prompt was never taught. Here every
lesson is played through the real PlanAgent in teach.py's practice house, with a scripted backend instead of a model:
the plan prompt the agent builds (after its own look at the tools, the house and the schedule) is answered with the
lesson's steps as one plan (the look calls left out: the agent makes them itself; cancel_each resolved from the
schedule the agent read; a lesson that ends asking keeps its question in "ask"), and the reply prompt with the
lesson's reply. A pair is kept only when the lesson's goal holds in the house afterwards, so every plan taught is one
that was seen to work. No model and no GPU.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/plan_lessons.py [--out data/sim/practice/plans.json]

Out: [{"id", "ask", "prompt", "plan", "reply"}]; the training step (practice.py) is the next piece.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import tempfile
import time
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

import chat_replay  # noqa: E402
import teach  # noqa: E402

LOOKS = {"find_tools", "home_states", "schedule_list"}
FORMS = {"do", "change", "followup", "check", "verify", "find", "ask", "no-tool"}   # "fails" needs the replan turn
SKILLS = STUDIO / "scripts" / "lessons" / "skills"
WHY: list | None = None     # --why: what each left-out play did


class Scripted:
    """The model's place in the planner: the plan prompt gets the lesson's plan, anything else its reply."""

    def __init__(self, plan_of, reply: str) -> None:
        self.plan_of, self.reply = plan_of, reply
        self.prompts: list[str] = []
        self.plans: list[dict] = []

    def complete(self, messages, max_new, should_stop=None):
        from somni_studio.engine.planner import PLAN_PROMPT
        text = str(messages[0].get("content", "")) if messages else ""
        if text.startswith(PLAN_PROMPT[:40]):
            plan = self.plan_of(text)
            self.prompts.append(text)
            self.plans.append(plan)
            return json.dumps(plan)
        return self.reply

    def step(self, messages, tools, first):    # the reply turn: the lesson's own words
        from somni_studio.engine.agent import Step
        return Step(text=self.reply)


def plan_for(raw: dict, schedule: list[dict]) -> tuple[dict, str]:
    """The lesson's steps as one plan, and its reply. `schedule`: what schedule_list showed the agent."""
    steps, reply = [], ""
    for s in raw["steps"]:
        for one in (s if isinstance(s, list) else [s]):
            if isinstance(one, str):
                reply = one
            elif isinstance(one, dict) and "cancel_each" in one:
                word = str(one["cancel_each"]).lower()
                steps += [{"tool": "schedule_cancel", "args": {"which": j["id"]}} for j in schedule
                          if word in str(j.get("job", "")).lower()]
            elif isinstance(one, dict) and "reply" in one:
                reply = ""                    # a reply made from results (the clock, the camera): the agent's own
            elif isinstance(one, dict) and one.get("call") not in LOOKS:
                steps.append({"tool": one["call"], "args": dict(one.get("args") or {})})
    ask = reply if raw.get("form") == "ask" else ""
    cannot = str(raw.get("cannot") or "")
    return {"steps": steps, "ask": ask, "cannot": cannot}, reply


def play(raw: dict, ask: str, tmp: Path) -> dict | None:
    """One lesson ask through the planner in the practice house; the pair, or None when the goal did not hold."""
    from somni_studio.engine import providers
    from somni_studio.engine.conversation import Conversation
    from somni_studio.engine.planner import PlanAgent
    from somni_studio.integrations import ha_features, home_assistant
    from somni_studio.jobs import JobBook
    from somni_studio.tools.catalog import ToolContext, available_tools
    from somni_studio.tools.lookup import ToolIndex

    case = {"house": raw.get("house", "teach"), "faults": raw.get("faults")}
    if raw.get("on"):                                 # as teach.py: only a lesson's own "on" replaces the house's
        case["on"] = tuple(raw["on"])
    house = teach.make_house(case)
    home_assistant._request = lambda url, token, path, body=None: house.handle(
        "POST" if body is not None else "GET", path, body)
    ha_features._call = lambda config, method, path, body=None, raw=False: house.handle(method, path, body)
    ha_features._areas_cache.clear()
    book = JobBook(tmp / f"{raw['id']}-{abs(hash(ask))}.json")
    for j in raw.get("jobs", []):
        book.add(**(teach.JOB_PRESETS[j] if isinstance(j, str) else dict(j)))
    conns = chat_replay.Connections()
    ctx = ToolContext(integration_config=conns.config, integration_ready=providers.ready_checker(conns),
                      integration_details=conns.details,
                      allowed_domains=frozenset({"light", "switch", "fan", "media_player", "scene", "climate",
                                                 "input_boolean"}),
                      jobs=book, tool_index=ToolIndex(None), question=ask)
    history = [chat_replay.said(h["role"], h["content"], h.get("did")) for h in raw.get("history", [])]
    ctx.recent = [m for m in history if m.get("role") in ("user", "assistant")]
    shown = [{"id": j.id, "job": j.describe()} for j in book.jobs()]
    plan, reply = plan_for(raw, shown)
    backend = Scripted(lambda _prompt: plan, reply or "Done, sir.")
    agent = PlanAgent(backend, ctx, lambda *a, **k: None)
    result = agent.run(ask, [], available_tools(ctx), history)
    if result is None or not backend.prompts:
        return None
    text = getattr(result, "text", "") or reply
    calls = [c.name for c in result.calls]
    ok, _ = teach.goal_of(raw["goal"])(house, book.jobs(), text, calls, dt.datetime.now().astimezone())
    if not ok:
        if WHY is not None:
            WHY.append({"id": raw["id"], "ask": ask, "plan": plan, "calls": calls, "house": house.calls[-4:],
                        "jobs": [j.describe() for j in book.jobs()], "goal": raw["goal"], "text": text[:120]})
        return None
    return {"id": raw["id"], "ask": ask, "prompt": backend.prompts[0], "plan": backend.plans[0], "reply": reply}


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(STUDIO / "data" / "sim" / "practice" / "plans.json"))
    p.add_argument("--lessons", nargs="*", default=None, help="lesson files (default: scripts/lessons/skills/*)")
    p.add_argument("--why", action="store_true", help="print what each play whose goal was not met did")
    args = p.parse_args(argv)
    global WHY
    WHY = [] if args.why else None
    files = [Path(f) for f in args.lessons] if args.lessons else sorted(SKILLS.glob("*.json"))
    tmp = Path(tempfile.mkdtemp(prefix="plan-lessons-"))
    made, left = [], {}
    started = time.time()
    for f in files:
        for raw in json.loads(f.read_text(encoding="utf-8")):
            if not isinstance(raw, dict) or raw.get("form") not in FORMS:
                left[raw.get("form", "?") if isinstance(raw, dict) else "?"] = left.get(raw.get("form", "?"), 0) + 1
                continue
            for ask in raw["asks"]:
                try:
                    pair = play(raw, str(ask), tmp)
                except Exception as exc:              # one lesson that does not play is reported, never half-kept
                    print(f"[plans] {raw['id']}: {type(exc).__name__}: {exc}", flush=True)
                    pair = None
                if pair is None:
                    left["goal not met"] = left.get("goal not met", 0) + 1
                else:
                    made.append(pair)
    Path(args.out).write_text(json.dumps(made, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[plans] {len(made)} plans kept from {len(files)} lesson files in {time.time() - started:.0f} s; "
          f"left out: {left} -> {args.out}", flush=True)
    for w in WHY or []:
        print("[why]", json.dumps(w, ensure_ascii=False)[:600], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
