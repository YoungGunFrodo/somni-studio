"""The nightly skills step on real days (somni.skills_from_practice): after the facts sleep, a skills adapter from
everything Somni has practised so far, gated, and adopted as the standing (always-on) adapter only if it is not worse.

1. The tries: every night's practice of the day's real requests (<home>/practice/turns-*.json and skills-turns-*.json
   from scripts/nightly_practice.py), newest first, merged into the skill replay store (<home>/skills/replay.jsonl):
   every skill ever shown keeps its newest wins (coverage first, then a budget), so no old skill drops out.
2. The adapter: scripts/skills_train.py. Stage 1, wins (published settings, from the original model, the data gate,
   the probe gate); stage 2, failures (DPO on failure/success pairs from the newest practice, ETO; kept only if it
   took, did not lower the wins, and passes the probe). The same code the simulated rounds run.
3. Gate 4, regression: the held-back focus set (scripts/lessons/focus/tools_first_test.json, never trained), with the
   new adapter, the standing one and none (the floor). Adopted only if it solves more over all sets; a set may dip
   only within chance (one-sided 95% two-proportion test), not the same set two adopted nights running, and never
   really below the floor (the no-skills score, raised by an adopted adapter's confirmed gain: raise_floor); and "no tool needed" / "nothing can do it" may not drop by more than one try (it must
   not learn to look things up blindly). night_verdict, from the user's rule of 2026-12-23.
   Gate 5, retention: every skill in the replay store (scripts/skill_replay.py) must not get less likely under the
   new adapter than under the standing one (per answer token, skill_replay.RETENTION_TOL).
4. Adoption: copied next to the other adapters and set as the standing adapter (studio.json). Studio loads it at its
   next start. The previous standing adapter is kept in the record, so one line undoes it.

    <venv>/python -u scripts/skills_night.py --home data/home
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import json
import math
import shutil
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

from somni_studio.lab import jobs, paths  # noqa: E402
from skills_train import gated_adapter, gated_dpo  # noqa: E402

TEST = STUDIO / "scripts" / "lessons" / "focus" / "tools_first_test.json"
SKILLS = STUDIO / "scripts" / "lessons" / "skills"
# Gate 4 runs on every proven skill's held-back set as well as the mixed regression set (2026-12-16): a new skills
# adapter must not be worse on any of them, so a skill once learned cannot quietly go.
TESTS = [TEST, SKILLS / "find_notes_test.json", SKILLS / "self_look_test.json", SKILLS / "combine2_test.json",
         SKILLS / "tool_judgment_test.json"]   # when to make a tool, and one that works (2026-12-23)
# Pairs a night trains at most: 14 pairs took about 3 h on the RX 6800 (cb3, 2026-12-16), about 13 min a pair, so
# 8 is about 1.7 h. My own number, so a night fits (the user, 12-17: nights must not take forever). Round-robin over
# requests (one pair per request first), so the pairs stay spread over different requests, as the wins must be.
NIGHT_PAIRS = 8


def facts_adapter(home: Path) -> str | None:
    """Tonight's facts adapter: the newest checkpoint, adopted or passed and waiting for the morning review, that has a
    llama.cpp LoRA (lora.gguf). The skills adapter is trained on top of it, so the two fit (docs/skills-loop.md).
    Rejected sleeps never count; an older PyTorch checkpoint (experts.pt) cannot sit under a llama.cpp adapter."""
    from somni_studio.somni.home import HomePaths, registry
    paths = HomePaths(home)
    reg = registry(paths)
    # a candidate waiting for review counts only if it passed its checks: skills built on a failed facts adapter
    # (2026-12-17: coding 100 -> 0%) would be measured, and kept, on top of an adapter Somni will not use
    ok = {cid for cid, c in (reg.get("candidates") or {}).items()
          if c.get("status") == "adopted" or (c.get("status") == "awaiting review" and c.get("passed"))}
    if reg.get("active"):
        ok.add(reg["active"])
    for cid in sorted(ok, reverse=True):
        lora = paths.home / "checkpoints" / cid / "adapter" / "lora.gguf"
        if lora.exists():
            return str(lora)
    return None


def tries_files(home: Path) -> list[Path]:
    pr = home / "practice"
    files = [*pr.glob("turns-*.json"), *pr.glob("skills-turns-*.json")]
    return sorted(files, key=lambda f: f.stat().st_mtime, reverse=True)


def table(tries: list[dict]) -> dict:
    """The same table the simulated rounds report (sim_days.table), so the two compare like for like."""
    from sim_days import table as sim_table
    return sim_table(tries)


def better_or_equal(new: dict, old: dict) -> tuple[bool, str]:
    """One set's guard against learning blind lookups: 'no tool needed' and 'nothing can do it' not down by more
    than one. (The set's own total is judged with the noise in night_verdict, not here.)"""
    why = []
    for k in ("plain", "cannot"):
        if k in old and new.get(k, [0, 0])[0] < old[k][0] - 1:
            why.append(f"{k} {new.get(k, [0, 0])[0]} < {old[k][0]}")
    return not why, "; ".join(why) or "not worse"


# One-sided 95%: a drop counts as real only when chance would give one that large less than 1 time in 20
# (two-proportion z-test, the usual non-inferiority check). With 2 tries a request, chance alone moves a set of
# 24 by 3 or 4, so a strict "no set lower" refused real gains (2026-12-23: 78 vs 67 overall, two sets down 2).
Z_DROP = 1.645


def real_drop(new: list[int], old: list[int]) -> bool:
    """[solved, tries] lower than old by more than chance explains."""
    (a, n), (b, m) = new, old
    if not n or not m:
        return False
    p = (a + b) / (n + m)
    se = math.sqrt(p * (1 - p) * (1 / n + 1 / m))
    if se == 0:
        return a / n < b / m
    return (a / n - b / m) / se < -Z_DROP


def night_verdict(new: dict, old: dict, floor: dict, dipped_last: list[str]) -> tuple[bool, str, list[str]]:
    """Gate 4, per held-back set {set: table}: (ok, why, sets that dipped). Rules (the user, 2026-12-23):
    more solved over all sets than the standing adapter; a set may dip only within chance (real_drop); the same
    set may not dip two adopted nights running; and no set may fall really below the floor (the model with no
    skills adapter), so small dips cannot add up night after night."""
    why, dips, ok = [], [], True
    tot_new = sum(new[t]["all"][0] for t in new)
    tot_old = sum(old[t]["all"][0] for t in old)
    if tot_new <= tot_old:
        ok = False
        why.append(f"overall {tot_new} <= {tot_old}")
    for t in new:
        a, b = new[t]["all"], old[t]["all"]
        bits = []
        ok_t, why_t = better_or_equal(new[t], old[t])
        if not ok_t:
            ok = False
            bits.append(why_t)
        if a[0] / max(a[1], 1) < b[0] / max(b[1], 1):
            if real_drop(a, b):
                ok = False
                bits.append("dropped beyond chance")
            elif t in dipped_last:
                ok = False
                bits.append("dipped two nights running")
            else:
                dips.append(t)
                bits.append("dip within chance")
        if t in floor and real_drop(a, floor[t]["all"]):
            ok = False
            bits.append(f"below the no-skills floor {floor[t]['all']}")
        why.append(f"{t}: {a} vs {b} ({'; '.join(bits) or 'not worse'})")
    return ok, "; ".join(why), dips


def retention(model: str, base: str, new: str, old: str, replay_tries: Path, store: Path, work: Path, ctx: int,
              logs: Path) -> tuple[bool, str]:
    """Gate 5 (skill_replay.retention_verdict): per skill, the replay wins' log-probability per answer token under the
    new adapter and under the standing one (llama-somni-logprob)."""
    import skill_replay
    from dpo_train import logprobs
    rows_file = work / "retention-rows.jsonl"
    if not rows_file.exists():
        jobs.run([paths.PY, "-u", "scripts/reward_dataset.py", "--tries", str(replay_tries), "--out", str(rows_file),
                  "--base", base, "--ctx", str(ctx), "--mode", "wins"], logs / "retention-rows.log", cwd=STUDIO)
    rows = [json.loads(x) for x in rows_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    skill_of = {e["id"]: e["skill"] for e in skill_replay.load(store)}
    lp = work / "retention"
    lp.mkdir(parents=True, exist_ok=True)
    jobs.wait_for_gpu()
    logprobs(model, new, rows, ctx, lp, "new")
    logprobs(model, old, rows, ctx, lp, "standing")
    got = skill_replay.per_skill_logp(lp / "lp-new.out", rows, skill_of)
    was = skill_replay.per_skill_logp(lp / "lp-standing.out", rows, skill_of)
    return skill_replay.retention_verdict(got, was)


CONFIRM_TRIES = 4      # before a floor rises: 4 more tries a request, pooled with the night's 2 (a lucky night must
                       # not set a floor that later nights fail against for chance alone)


def make_measure(state: dict, state_file: Path, base: str, logs: Path, day: str, default_tries: int):
    """measure(label, lora, test, tries) -> the score table of one held-back set, cached in the state by set,
    adapters and tries (a set measured once is not measured again)."""
    def measure(label: str, lora: list[str], test: Path, tries: int | None = None) -> dict:
        tries = tries or default_tries
        key = test.stem + ":" + (";".join(lora) or "(none)") + (f":x{tries}" if tries != default_tries else "")
        if key in state["scores"]:
            return state["scores"][key]
        name = f"skills-{day}-{label}-{test.stem}"
        jobs.run([paths.PY, "-u", "scripts/own_practice.py", "--name", name, "--temps", *["0.7"] * tries,
                  "--chunk", "40", "--rounds", "8", "--minutes", "4", "--base", base,   # own_practice's own practice house
                  "--lora", *lora, "--problems", str(test), "--all-tries"], logs / f"{name}.log", cwd=STUDIO,
                 mode="a")
        got_file = paths.PRACTICE / f"own-{name}.partial.jsonl"
        got = [json.loads(x) for x in got_file.read_text(encoding="utf-8").splitlines() if x.strip()]
        want = len(json.loads(test.read_text(encoding="utf-8"))) * tries
        if len(got) < want:
            raise SystemExit(f"[skills] {label}: {len(got)} of {want} tries measured; run again to finish")
        state["scores"][key] = table(got)
        state_file.write_text(json.dumps(state, indent=1), encoding="utf-8")
        return state["scores"][key]
    return measure


def floor_of(state: dict, no_skills: dict) -> dict:
    """The floor per set, as score tables: the risen floor where one rose, else the model with no skills adapter."""
    risen = state.get("floor", {})
    return {t: {"all": risen.get(t, no_skills[t]["all"])} for t in no_skills}


def raise_floor(state: dict, no_skills: dict, adopted: dict, confirm) -> list[str]:
    """The user's rising floor (2026-12-23): a set's floor moves up to an adopted adapter's score only on a gain
    beyond chance, confirmed by more tries (confirm(set) -> [solved, tries]) pooled with the night's; never down.
    Returns the sets raised."""
    floor = state.setdefault("floor", {})
    raised = []
    for t, sc in adopted.items():
        now = floor.get(t, no_skills[t]["all"])
        if not real_drop(now, sc["all"]):
            continue
        more = confirm(t)
        pooled = [sc["all"][0] + more[0], sc["all"][1] + more[1]]
        if real_drop(now, pooled):
            floor[t] = pooled
            raised.append(t)
    return raised


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--home", required=True)
    p.add_argument("--probe-root", default="",
                   help="where probe-validated.json is (the probe must have flagged a known-broken adapter)")
    p.add_argument("--ctx", type=int, default=3072)
    p.add_argument("--test-tries", type=int, default=2,
                   help="tries per held-back request per set (4 sets: a safety gate, not the proof runs)")
    p.add_argument("--work", default="", help="trainer files (default: <home>/train-work/skills)")
    p.add_argument("--day", default="", help="the night's name (default today): a run stopped and restarted after "
                                             "midnight passes it to keep its folder and resume its checkpoints")
    p.add_argument("--baseline", action="store_true",
                   help="only measure the floor (no skills adapter) and raise it for the standing skills adapter")
    a = p.parse_args(argv)
    home = Path(a.home).resolve()
    os.environ["SOMNI_HOME"] = str(home)                  # the trainer and its tools come from this home's config
    a.work = a.work or str(paths.work_dir("skills", home))
    cfg = json.loads((home / "config.json").read_text(encoding="utf-8"))
    model, base = cfg.get("gguf_model", ""), cfg.get("base_model", "")
    files = tries_files(home)
    # Skills proven in the simulated tests, carried into this home (scripts/seed_skills.py): replayed every night
    # (their wins and their failure/success pairs), so a nightly retrain from the original model never drops them.
    seed = home / "skills" / "seed-tries.jsonl"
    seeds = [seed] if seed.exists() else []
    state_file = home / "skills-state.json"
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {"scores": {}}
    if a.baseline:
        return baseline(a, home, state, state_file, base)
    if not files and not seeds:
        print("[skills] no practice yet: nothing to learn from", flush=True)
        return 0
    import skill_replay
    newest = [max(f.stat().st_mtime for f in files + seeds), skill_replay.RULES]   # new practice or new data rules
    if state.get("trained_from") == newest:
        print("[skills] no new practice since the last skills adapter", flush=True)
        return 0
    day = a.day or dt.date.today().isoformat()
    work = Path(a.work) / day
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    # Stage 1 learns from the skill replay store (scripts/skill_replay.py): every skill Somni has ever shown keeps its
    # newest wins, so training from the original model never drops an old skill, and the data stays about one night.
    import skill_replay
    store = home / "skills" / "replay.jsonl"
    rep = skill_replay.update(store, files + seeds)
    replay_tries = work / "replay-tries.jsonl"
    skill_replay.write_tries(store, replay_tries)
    print(f"[skills] replay: {rep['wins']} wins over {len(rep['skills'])} skills ({rep['added']} new wins; new skills: "
          f"{', '.join(rep['new_skills']) or 'none'})", flush=True)
    # The facts are part of the base while skills train: the facts adapter is applied underneath, frozen
    # (SOMNI_FROZEN_LORA, read by the trainer, the log-probabilities and the probe), so the two adapters fit.
    # Not a merged base: merging is exact at full precision (checked 12-16), but the 8-bit copy that fits the card
    # lost about half the adapter's effect (its changes are smaller than one 8-bit step).
    facts = facts_adapter(home)
    if facts:
        os.environ["SOMNI_FROZEN_LORA"] = facts
    train_model = model
    rec_facts = {"facts_adapter": facts}
    adapter, rec = gated_adapter(jobs.run, paths.PY, work, [str(replay_tries)], base, train_model, a.ctx, logs,
                                 f"skills-{day}", probe_root=Path(a.probe_root) if a.probe_root else None)
    rec["replay"] = rep
    rec.update(rec_facts)
    # Stage 2: learn from failures, on the newest night's tries (the current model's own) and the carried-over
    # skills' pairs (replayed, like their wins)
    adapter, rec2 = gated_dpo(jobs.run, paths.PY, work, [str(f) for f in files[:2]] + [str(f) for f in seeds],
                              base, train_model, a.ctx, logs, f"skills-{day}", adapter, max_pairs=NIGHT_PAIRS)
    rec.update(rec2)

    from somni_studio.settings import load_settings, settings_path
    standing = [str(pth) for pth, _s in load_settings(settings_path()).somni.standing_paths]
    under = [facts] if facts else []                # measured as Somni will answer: base + facts + skills

    measure = make_measure(state, state_file, base, logs, day, a.test_tries)

    old, new, no_skills = {}, {}, {}
    for test in TESTS:
        old[test.stem] = measure("standing", under + standing, test)
        new[test.stem] = measure("new", under + [str(adapter)], test)
        no_skills[test.stem] = measure("floor", under, test)  # cached: measured again only when the facts change
    floor = floor_of(state, no_skills)
    ok, why, dips = night_verdict(new, old, floor, state.get("dipped", []))
    skills_standing = [s for s in standing if Path(s).name.startswith("skills-")]
    # Gate 5: every skill in the replay store at least as likely under the new adapter as under the standing one.
    if ok and skills_standing:
        ok5, why5 = retention(train_model, base, str(adapter), skills_standing[0], replay_tries, store, work, a.ctx,
                              logs)
        rec["retention"] = why5
        if not ok5:
            ok, why = False, why5
    rec.update(day=day, adapter=str(adapter), standing_before=standing, old=old, new=new, floor=floor, verdict=why)
    print(f"[skills] {day}: {why}", flush=True)
    if ok:
        keep = paths.LORAS / f"skills-{day}.gguf"
        keep.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(adapter, keep)
        from somni_studio.lab.studio import set_standing
        set_standing(keep)
        rec["adopted"] = str(keep)
        state["dipped"] = dips                       # the next night may not dip these again
        by_name = {t.stem: t for t in TESTS}
        rec["floor_raised"] = raise_floor(
            state, no_skills, new,
            lambda t: measure("confirm", under + [str(keep)], by_name[t], CONFIRM_TRIES)["all"])
        print(f"[skills] adopted {keep.name} as the standing adapter (was {standing or 'none'}); Studio loads it at "
              f"its next start", flush=True)
    state["trained_from"] = newest
    state.setdefault("nights", []).append(rec)
    state_file.write_text(json.dumps(state, indent=1), encoding="utf-8")
    return 0


def baseline(a, home: Path, state: dict, state_file: Path, base: str) -> int:
    """--baseline: the model with no skills adapter on the held-back sets (the floor), then the rising floor for the
    standing skills adapter, from its adopted night's scores."""
    from somni_studio.settings import load_settings, settings_path
    standing = [str(pth) for pth, _s in load_settings(settings_path()).somni.standing_paths]
    facts = facts_adapter(home)
    if facts:
        os.environ["SOMNI_FROZEN_LORA"] = facts
    under = [facts] if facts else []
    day = a.day or dt.date.today().isoformat()
    logs = Path(a.work or paths.work_dir("skills", home)) / day / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    measure = make_measure(state, state_file, base, logs, day, a.test_tries)
    no_skills = {t.stem: measure("floor", under, t) for t in TESTS}
    print("[skills] no skills adapter: " + "; ".join(f"{t}: {v['all']}" for t, v in no_skills.items()), flush=True)
    same = {str(Path(x).resolve()).lower() for x in standing}    # data/models is a link to D: (one file, two paths)
    night = next((n for n in reversed(state.get("nights", []))
                  if n.get("adopted") and str(Path(n["adopted"]).resolve()).lower() in same), None)
    if night is None:
        print("[skills] no adopted skills adapter is standing: the floor is the no-skills score", flush=True)
    else:
        by_name = {t.stem: t for t in TESTS}
        raised = raise_floor(state, no_skills, night["new"],
                             lambda t: measure("confirm", under + [night["adopted"]], by_name[t],
                                               CONFIRM_TRIES)["all"])
        night["floor_raised"] = raised
        print(f"[skills] floor raised for {', '.join(raised) or 'no set'} by {Path(night['adopted']).name}",
              flush=True)
    state_file.write_text(json.dumps(state, indent=1), encoding="utf-8")
    print("[skills] floor: " + "; ".join(f"{t}: {v['all']}" for t, v in floor_of(state, no_skills).items()),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
