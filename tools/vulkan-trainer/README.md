# Somni's trainer

Somni learns in its sleep by training a LoRA adapter on its own model, on the graphics card, through llama.cpp's
Vulkan backend (any NVIDIA, AMD or Intel card with a Vulkan driver). That trainer is
[qvac-fabric-llm.cpp](https://github.com/tetherto/qvac-fabric-llm.cpp) (MIT, a llama.cpp fork with LoRA training)
at commit `2548412d932a09eebce6a3c508a4e1efd9c0cb91`, with Somni's changes in `somni-trainer.patch`:

- per-example weights and assistant-only loss for chat data;
- one optimizer step per several examples (`SOMNI_ACCUM`), learning-rate warmup and linear/cosine schedules;
- training on top of a frozen adapter (`SOMNI_FROZEN_LORA`: skills on top of facts);
- gradient-norm clipping before each step (`SOMNI_CLIP`, default 1.0, as PyTorch's `clip_grad_norm_` and the
  Hugging Face Trainer), with the norm logged every step;
- skipping padding and forward-only prompt pieces (`SOMNI_SKIP_PAD`, `SOMNI_FWD_PROMPT`: about 7x faster, same
  adapter bit for bit);
- `llama-somni-logprob`: log-probabilities of answers, for the skills gates.

`setup.ps1` downloads it ready-built into `bin/`. To build it yourself instead (Windows: Visual Studio 2022 with
"Desktop development with C++", CMake, and the [Vulkan SDK](https://vulkan.lunarg.com/)):

```
git clone https://github.com/tetherto/qvac-fabric-llm.cpp fabric
cd fabric
git checkout 2548412d932a09eebce6a3c508a4e1efd9c0cb91
git apply --whitespace=nowarn <studio>\tools\vulkan-trainer\somni-trainer.patch
cmake -B build -DGGML_VULKAN=ON -DLLAMA_CURL=OFF
cmake --build build --config Release --target llama-finetune-lora llama-somni-logprob
```

Then copy `build\bin\Release\*` into `tools\vulkan-trainer\bin\`, or set `llamacpp_trainer` in the Somni home's
`config.json` to the built `llama-finetune-lora.exe`.
