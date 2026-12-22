"""The nightly skills step on real days (somni.skills_from_practice): after the facts sleep, a skills adapter from
everything Somni has practised so far, gated, and adopted as the standing (always-on) adapter only if it is not worse.

1. The tries: every night's practice of the day's real requests (<home>/practice/turns-*.json and skills-turns-*.json
   from scripts/nightly_practice.py), newest first, merged into the skill replay store (<home>/skills/replay.jsonl):
   every skill ever shown keeps its newest wins (coverage first, then a budget), so no old skill drops out.
2. The adapter: scripts/skills_train.py. Stage 1, wins (published settings, from the original model, the data gate,
   the probe gate); stage 2, failures (DPO on failure/success pairs from the newest practice, ETO; kept only if it
   took, did not lower the wins, and passes the probe). The same code the simulated rounds run.
3. Gate 4, regression: the held-back focus set (scripts/lessons/focus/tools_first_test.json, never trained), with the
   new adapter and with the standing one. Adopted only if it solves at least as many overall and does not drop on
   "no tool needed" or "nothing can do it" (more than one try): it must not learn to look things up blindly.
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
TESTS = [TEST, SKILLS / "find_notes_test.json", SKILLS / "self_look_test.json", SKILLS / "combine2_test.json"]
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
    """Gate 4: at least as many solved overall; 'no tool needed' and 'nothing can do it' not down by more than one."""
    why = []
    if new["all"][0] < old["all"][0]:
        why.append(f"overall {new['all'][0]} < {old['all'][0]}")
    for k in ("plain", "cannot"):
        if k in old and new.get(k, [0, 0])[0] < old[k][0] - 1:
            why.append(f"{k} {new.get(k, [0, 0])[0]} < {old[k][0]}")
    return not why, "; ".join(why) or "not worse"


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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--home", required=True)
    p.add_argument("--probe-root", default="",
                   help="where probe-validated.json is (the probe must have flagged a known-broken adapter)")
    p.add_argument("--ctx", type=int, default=3072)
    p.add_argument("--test-tries", type=int, default=2,
                   help="tries per held-back request per set (4 sets: a safety gate, not the proof runs)")
    p.add_argument("--work", default="", help="trainer files (default: <home>/train-work/skills)")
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
    if not files and not seeds:
        print("[skills] no practice yet: nothing to learn from", flush=True)
        return 0
    newest = max(f.stat().st_mtime for f in files + seeds)
    if state.get("trained_from") == newest:
        print("[skills] no new practice since the last skills adapter", flush=True)
        return 0
    day = dt.date.today().isoformat()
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
        import os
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

    def measure(label: str, lora: list[str], test: Path) -> dict:
        key = test.stem + ":" + (";".join(lora) or "(none)")
        if key in state["scores"]:
            return state["scores"][key]
        name = f"skills-{day}-{label}-{test.stem}"
        jobs.run([paths.PY, "-u", "scripts/own_practice.py", "--name", name, "--temps", *["0.7"] * a.test_tries,
                  "--chunk", "40", "--rounds", "8", "--minutes", "4", "--home", str(PRACTICE_HOME), "--base", base,
                  "--lora", *lora, "--problems", str(test), "--all-tries"], logs / f"{name}.log", cwd=STUDIO,
                 mode="a")
        got_file = paths.PRACTICE / f"own-{name}.partial.jsonl"
        tries = [json.loads(x) for x in got_file.read_text(encoding="utf-8").splitlines() if x.strip()]
        want = len(json.loads(test.read_text(encoding="utf-8"))) * a.test_tries
        if len(tries) < want:
            raise SystemExit(f"[skills] {label}: {len(tries)} of {want} tries measured; run again to finish")
        state["scores"][key] = table(tries)
        state_file.write_text(json.dumps(state, indent=1), encoding="utf-8")
        return state["scores"][key]

    old, new, whys, ok = {}, {}, [], True
    for test in TESTS:
        old[test.stem] = measure("standing", under + standing, test)
        new[test.stem] = measure("new", under + [str(adapter)], test)
        ok_t, why_t = better_or_equal(new[test.stem], old[test.stem])
        whys.append(f"{test.stem}: {new[test.stem]['all']} vs {old[test.stem]['all']} ({why_t})")
        ok = ok and ok_t
    why = "; ".join(whys)
    skills_standing = [s for s in standing if Path(s).name.startswith("skills-")]
    # Gate 5: every skill in the replay store at least as likely under the new adapter as under the standing one.
    if ok and skills_standing:
        ok5, why5 = retention(train_model, base, str(adapter), skills_standing[0], replay_tries, store, work, a.ctx,
                              logs)
        rec["retention"] = why5
        if not ok5:
            ok, why = False, why5
    rec.update(day=day, adapter=str(adapter), standing_before=standing, old=old, new=new, verdict=why)
    print(f"[skills] {day}: {why}", flush=True)
    if ok:
        keep = paths.LORAS / f"skills-{day}.gguf"
        keep.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(adapter, keep)
        from somni_studio.lab.studio import set_standing
        set_standing(keep)
        rec["adopted"] = str(keep)
        print(f"[skills] adopted {keep.name} as the standing adapter (was {standing or 'none'}); Studio loads it at "
              f"its next start", flush=True)
    state["trained_from"] = newest
    state.setdefault("nights", []).append(rec)
    state_file.write_text(json.dumps(state, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
