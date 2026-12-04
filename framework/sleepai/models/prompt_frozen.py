"""Training on examples longer than the GPU's room: the prompt is read without gradients, only the answer trains.

An example is a prompt and an answer; the loss is on the answer's tokens only. Full training keeps every layer's
activations for the whole sequence, so a 3,000-token tool lesson needs ~3,000 x (MB per token) of VRAM. Here the
prompt is read first under torch.no_grad (in chunks, so attention scores stay chunk x prompt) into the model's own
cache; then the answer part runs with gradients, attending to that cache. The answer's outputs are exactly the
same as in full training (tests/test_prompt_frozen.py checks it); what differs is that the adapter does not learn
from how the prompt itself is read (no gradient reaches the prompt positions). The adapter is still applied while
the prompt is read.

Works with any model whose decoder takes `past_key_values` (ordinary attention: keys and values; linear attention
such as Qwen3.5's Gated DeltaNet: conv and recurrent states). The cache is FROZEN for the answer pass: every read
returns the prompt's state joined with the new tokens and nothing is ever written, so a layer run again by gradient
checkpointing sees exactly what it saw the first time.

ExpertTrainer uses this only for examples the VRAM planner says do not fit whole (resources.VramPlanner): it is a
fallback that keeps long examples instead of skipping them. Added in Somni Studio's copy, 2026-12-03 (the user:
training should "recognize when a model is too big and change methods ... so it is a usable system by other people
using their models"). An earlier version (Studio's practice-only patch, 2026-11-29) handled ordinary attention only.
"""
from __future__ import annotations

PREFILL_CHUNK = 512


def answer_start(labels) -> int:
    """The first position whose label is trained, over a batch (labels: (batch, length), -100 = not trained)."""
    import torch
    trained = labels != -100
    if not bool(trained.any()):
        return labels.shape[1]
    first = torch.where(trained.any(1), trained.float().argmax(1), torch.full_like(trained[:, 0], labels.shape[1],
                                                                                 dtype=torch.long))
    return int(first.min())


def _frozen_class(base):
    """A subclass of the cache's own class (isinstance checks in the model still pass) whose writes are reads."""
    import torch

    class FrozenPrompt(base):
        def update(self, key_states, value_states, layer_idx, *args, **kwargs):
            layer = self.layers[layer_idx]
            return (torch.cat([layer.keys, key_states], dim=-2), torch.cat([layer.values, value_states], dim=-2))

        def update_conv_state(self, conv_states, layer_idx, state_idx=0, **kwargs):
            prev = self.layers[layer_idx].conv_states[state_idx]
            return torch.cat([prev.to(conv_states.dtype), conv_states], dim=-1)

        def update_recurrent_state(self, recurrent_states, layer_idx, state_idx=0, **kwargs):
            return recurrent_states

    FrozenPrompt.__name__ = f"FrozenPrompt{base.__name__}"
    return FrozenPrompt


_CLASSES: dict = {}


def freeze(cache):
    """The filled cache, read-only from now on (same layers, no copies)."""
    base = type(cache)
    if base not in _CLASSES:                         # made once per class: a class made per step is a reference
        _CLASSES[base] = _frozen_class(base)         # cycle that kept each step's cache on the GPU (2026-11-30)
    frozen = object.__new__(_CLASSES[base])
    frozen.__dict__.update(cache.__dict__)
    return frozen


def allow_cache_under_checkpointing(decoder) -> None:
    """Gradient checkpointing drops a cache unless the layer allows it; this cache never changes, so a layer run
    again in backward sees the same state."""
    for layer in getattr(decoder, "layers", []):
        layer._can_checkpoint_with_cache = True


def forward(decoder, input_ids, attention_mask, split: int, prefill_chunk: int = PREFILL_CHUNK, on_tail=None):
    """decoder(...).last_hidden_state for the whole batch, the first `split` positions read without gradients
    (their hidden states are returned as zeros: no loss may use them). Right padding only (the prompt part has
    no padding). on_tail: called after the prompt is read, before the answer part runs (the trainer turns its
    gate recording back on there)."""
    import torch
    from transformers.cache_utils import DynamicCache
    if split <= 0:
        return decoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    b, n = input_ids.shape
    dev = input_ids.device
    filled = DynamicCache(config=decoder.config)
    allow_cache_under_checkpointing(decoder)         # before the prompt read too: checkpointing drops caches
    with torch.no_grad():
        for s in range(0, split, prefill_chunk):
            e = min(split, s + prefill_chunk)
            decoder(input_ids=input_ids[:, s:e], attention_mask=attention_mask[:, :e], past_key_values=filled,
                    position_ids=torch.arange(s, e, device=dev).unsqueeze(0).expand(b, -1), use_cache=True)
    if on_tail is not None:
        on_tail()
    tail = decoder(input_ids=input_ids[:, split:], attention_mask=attention_mask, past_key_values=freeze(filled),
                   position_ids=torch.arange(split, n, device=dev).unsqueeze(0).expand(b, -1), use_cache=True)
    h = tail.last_hidden_state
    return torch.cat([h.new_zeros(b, split, h.shape[-1]), h], dim=1)
