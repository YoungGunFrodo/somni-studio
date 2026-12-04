"""The mind's replay set (tests/replay/cases.json, somni_studio/mind/replay.py) run offline, with the adapters chosen
here instead of Studio's: so a change of model and a change of the mind's code can be told apart (2026-12-01: the
replay fell from 49/49 on k4 to 46/55 on k7 with the 11-30 mind code; which of the two did it?).

The thought call is the one Studio makes (engine/worker.py _run_think: the provider's backend.complete, greedy), on a
llama-server of its own beside Studio's. Nothing real is touched (replay sandboxes; the provider is read-only).

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/mind_replay.py --label k4 --extra-lora <teach-k4.gguf>
        [--night-lora <lora-0.gguf>] [--only id ...]
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from concurrent.futures import Future
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO)]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True)
    p.add_argument("--extra-lora", nargs="*", default=[], help="standing adapters (replace the home's)")
    p.add_argument("--night-lora", nargs="*", default=[], help="a night's adapters, routed as Studio loads them")
    p.add_argument("--only", nargs="*", default=[])
    args = p.parse_args()

    from somni_studio.engine import llama as llama_engine
    from somni_studio.engine import providers
    from somni_studio.mind import replay
    from somni_studio.settings import load_settings, settings_path

    llama_engine.LlamaServer = functools.partial(llama_engine.LlamaServer, port=8093)   # beside Studio's own
    settings = load_settings(settings_path())
    standing = ";".join(str(Path(x).resolve()) for x in args.extra_lora)
    settings = settings.merged({"somni": {"read_only": True, "standing_adapters": standing}})
    night = [Path(n).resolve() for n in args.night_lora]
    llama_engine.lora_ggufs = lambda *a, **k: list(night)
    print(f"[mind-replay] standing: {standing or 'none'}; night (routed): {', '.join(map(str, night)) or 'none'}",
          flush=True)
    provider = providers.LlamaProvider(settings)
    provider.load()
    think_backend = getattr(provider, "_think_backend", None)    # as engine/worker.py _run_think
    backend = think_backend() if think_backend else provider._tool_backend()

    def think(messages, max_new, should_stop=None):
        f: Future = Future()
        try:
            f.set_result(backend.complete(messages, max_new, should_stop=should_stop))
        except Exception as exc:   # noqa: BLE001 - the case records a model error
            f.set_exception(exc)
        return f

    cases = [c for c in replay.load_cases() if not args.only or c["id"] in args.only]
    results, t0 = [], time.time()
    try:
        for case in cases:
            r = replay.run_case(case, think).to_wire()
            results.append(r)
            said = (r.get("said") or [r.get("kept", "")])[0] if (r.get("said") or r.get("kept")) else ""
            print(f"{'PASS' if r['passed'] else 'FAIL'} {r['id']:<26} {r.get('outcome', ''):<8} {said[:90]}",
                  flush=True)
    finally:
        provider.close()
    summary = replay.summarize(results)
    out = STUDIO / "data" / "replay" / f"{time.strftime('%Y%m%d-%H%M%S')}-offline-{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"label": args.label, "summary": summary, "results": results}, indent=1),
                   encoding="utf-8")
    print(f"[mind-replay] {args.label}: {summary.get('passed')}/{summary.get('total')} in {time.time() - t0:.0f} s "
          f"-> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
