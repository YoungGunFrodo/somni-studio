"""Can Somni run and train on this model? A check for plugging in a new model, on the CPU (no GPU, no download).

    <somni>/.venv-gpu/Scripts/python.exe scripts/model_fit.py <Hugging Face snapshot folder or a cached hub id>

Everything model-specific in Somni is read from the model's chat template (somni_studio/engine/model_profile.py);
this confirms that reading works for the model before anything is trained on it (2026-12-10: the user asked for a
setup that works with any model plugged in). It checks, with Somni's own code:

  1. template   the template renders every shape of conversation Somni sends: a later system note (the mind's own
                thoughts, live context), no user message (the mind thinking alone), tool calls and their results,
                a past step's thought. A template that refuses one needs its own copy in engine/templates/.
  2. profile    the thinking switch, whether thoughts are rendered (needed to train them), the end of a turn.
  3. training   a three-step lesson (a lookup, a call, a reply, with the model's thoughts) written the way
                practice.py trains it (format auto): every step trainable (the prompt is a prefix of the whole),
                the thought and the call inside the trained answer, nothing of another model's format in it.
  4. layers     which of the layers Somni trains (DEFAULT_TARGETS) the model has, and its other linear layers
                (built empty on the meta device: no weights loaded).

What it cannot tell, and the GPU must: speed, whether the model calls tools well, how much training it fits. Those
are the exam (scripts/battery.py --only first_sleep) and own practice (scripts/own_practice.py --base <model>).
Writes data/home/model-fit/<name>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

OUT = STUDIO / "data" / "home" / "model-fit"
THOUGHT = "Goal: the time. Know: nothing yet. Missing: the clock. Next: clock_now."
CALL = {"function": {"name": "clock_now", "arguments": {"place": "Leeds"}}}


def snapshot(model: str) -> Path:
    """A local folder for a path or a hub id already in the Hugging Face cache (never downloads)."""
    p = Path(model)
    if p.exists():
        return p
    cache = Path.home() / ".cache" / "huggingface" / "hub" / ("models--" + model.replace("/", "--")) / "snapshots"
    if cache.exists() and any(cache.iterdir()):
        return sorted(cache.iterdir())[-1]
    raise SystemExit(f"{model}: not a folder and not in the Hugging Face cache (this check downloads nothing)")


def shapes() -> dict[str, list[dict]]:
    """The conversations Somni sends (engine/agent.py, mind/), as messages."""
    from somni_studio.engine.agent import inner
    user = {"role": "user", "content": "what time is it in Leeds?"}
    sys_ = {"role": "system", "content": "You are Somni."}
    call = {"role": "assistant", "content": "", "tool_calls": [CALL]}
    result = {"role": "tool", "content": json.dumps({"time": "12:00"})}
    return {
        "plain": [sys_, user],
        "later system note": [sys_, user, inner("the clock is in another room")],
        "no user message": [sys_, inner("nothing has happened for an hour")],
        "tool call and result": [sys_, user, call, result],
        "a past thought": [sys_, user, {**call, "reasoning_content": THOUGHT}, result,
                           {"role": "assistant", "content": "It's noon.", "reasoning_content": "Check: matches."}],
    }


def check_template(tok) -> dict:
    from somni_studio.engine import model_profile
    out = {}
    for name, messages in shapes().items():
        for think in (False, True):
            try:
                model_profile.render(tok, messages, think=think)
                ok = ""
            except Exception as exc:                        # noqa: BLE001 - what this check is for
                ok = f"{type(exc).__name__}: {exc}"[:200]
            out[f"{name}, thinking {'on' if think else 'off'}"] = ok or "ok"
    return out


def check_training(tok) -> dict:
    import practice
    from somni_studio.engine import model_profile
    from somni_studio.tools.catalog import BY_NAME
    user = {"role": "user", "content": "what time is it in Leeds?"}
    lookup = {"function": {"name": "find_tools", "arguments": {"need": "the time"}}}
    lesson = [user,
              {"role": "assistant", "content": "", "tool_calls": [lookup], "reasoning_content": THOUGHT},
              {"role": "tool", "content": json.dumps([{"name": "clock_now"}])},
              {"role": "assistant", "content": "", "tool_calls": [CALL],
               "reasoning_content": "Goal: the time. Know: clock_now is offered. Next: call it."},
              {"role": "tool", "content": json.dumps({"time": "12:00"})},
              {"role": "assistant", "content": "It's noon in Leeds.",
               "reasoning_content": "Check: the clock said 12:00; nothing failed."}]
    turn = {"prefix": [{"role": "system", "content": "You are Somni."}, user], "lesson": lesson,
            "found": [[{"name": "clock_now"}], None]}
    assert "clock_now" in BY_NAME
    profile = model_profile.of_tokenizer(tok)
    practice.TRAIN_FORMAT["now"] = "auto"
    try:
        steps = practice.lesson_steps(turn, tok)
    finally:
        practice.TRAIN_FORMAT["now"] = "json"
    problems = []
    if len(steps) != 3:
        problems.append(f"{len(steps)} of 3 steps trainable (the template writes the history differently once a "
                        "step is added: practice._native)")
    for q, a, kind in steps:
        if profile.reasoning_field and profile.thinks and "Goal:" not in a and "Check:" not in a:
            problems.append(f"the {kind} step's answer lacks its thought")
        if kind == "tool" and ("clock_now" not in a or "Leeds" not in a):
            problems.append("the call or its argument is missing from the trained answer")
        if profile.turn_end and a.rstrip().endswith(profile.turn_end):
            problems.append("the end-of-turn marker is inside the trained answer")
        if "<tool_call>" in a and not practice.json_fits(tok):
            problems.append("another model's call format in the answer")
    if not profile.reasoning_field:
        problems.append("the template does not render a past thought: thoughts cannot be trained in its own format "
                        "(docs/somni-thinking.md, 'a model without a thinking mode')")
    return {"steps": [{"kind": k, "answer": a[-300:]} for _q, a, k in steps], "problems": problems}


def check_layers(folder: Path) -> dict:
    import torch
    from accelerate import init_empty_weights
    from sleepai.models.experts import DEFAULT_TARGETS
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(str(folder))
    with init_empty_weights():
        try:
            model = AutoModelForCausalLM.from_config(cfg)
        except ValueError:
            from transformers import AutoModel
            model = AutoModel.from_config(cfg)
    counts: dict[str, int] = {}
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and "lm_head" not in name and "visual" not in name:
            counts[name.rsplit(".", 1)[-1]] = counts.get(name.rsplit(".", 1)[-1], 0) + 1
    text_cfg = getattr(cfg, "text_config", cfg)
    return {"targets_found": {t: counts.get(t, 0) for t in DEFAULT_TARGETS},
            "other_linear": {k: v for k, v in counts.items() if k not in DEFAULT_TARGETS},
            "context": getattr(text_cfg, "max_position_embeddings", None),
            "parameters_b": round(sum(p.numel() for p in model.parameters()) / 1e9, 2),
            "experts": getattr(text_cfg, "num_experts", None) or getattr(text_cfg, "num_local_experts", None)}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--no-layers", action="store_true", help="skip building the model empty (only the template)")
    a = p.parse_args()
    from somni_studio.engine import llama, model_profile
    folder = snapshot(a.model)
    name = llama.model_name(folder)
    tok = llama.tokenizer(folder)
    own = llama.chat_template_for(folder)
    if not getattr(tok, "chat_template", None):
        print(f"{name}: needs work\n  - no chat template: a base model, not a chat model. Somni needs a chat (instruct)"
              " model, or a template for it in somni_studio/engine/templates/")
        return 1
    profile = model_profile.of_tokenizer(tok)
    report = {"model": name, "folder": str(folder),
              "template": f"Somni's own ({own.name})" if own else "the model's own",
              "profile": profile.__dict__, "renders": check_template(tok), "training": check_training(tok)}
    if not a.no_layers:
        try:
            report["layers"] = check_layers(folder)
        except Exception as exc:                            # noqa: BLE001 - reported, not fatal
            report["layers"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    fails = [f"renders {k}: {v}" for k, v in report["renders"].items() if v != "ok"]
    fails += [f"training: {x}" for x in report["training"]["problems"]]
    layers = report.get("layers") or {}
    if layers.get("targets_found") and not any(layers["targets_found"].values()):
        fails.append("layers: none of Somni's target layers exist in this model (practice.py train --targets)")
    if layers.get("other_linear"):
        # Not a failure: training runs. But these layers learn nothing unless named (Qwen3.5: its 24 DeltaNet
        # layers of 32 have no q/k/v/o, so the default trains attention in only 8).
        report["untrained_layers"] = layers["other_linear"]
    report["verdict"] = "fits" if not fails else "needs work"
    report["fails"] = fails
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(f"{name}: {report['verdict']} ({report['template']} template; thinking switch {profile.switch}, "
          f"thoughts rendered {profile.reasoning_field}, turn end {profile.turn_end!r})")
    for f in fails:
        print("  -", f)
    if layers and "targets_found" in layers:
        print(f"  layers: {layers['targets_found']}; others {layers['other_linear']}; "
              f"{layers['parameters_b']}B parameters, context {layers['context']}, experts {layers['experts']}")
    if report.get("untrained_layers"):
        print(f"  note: layers the default training leaves alone: {report['untrained_layers']} (practice.py train "
              f"--targets {' '.join(report['untrained_layers'])})")
    print(f"  -> {path}")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
