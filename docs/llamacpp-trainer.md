# The llama.cpp training backend (Vulkan)

Somni's sleep trains with whatever suits the machine (framework `sleepai/models/backends.py`). On AMD under Windows,
PyTorch's ROCm previews took this PC down five times training Qwen3.5 (docs/gpu-crashes.md); llama.cpp over Vulkan
trained the 9B for 9 hours without a fault. This is how that backend is set up.

## Build (once)

1. Vulkan SDK (LunarG), CMake, Visual Studio 2022 C++ tools.
2. `git clone https://github.com/tetherto/qvac-fabric-llm.cpp` (the commit Somni was built on is in
   `scripts/vulkan/fabric-somni.patch`'s header) and apply `scripts/vulkan/fabric-somni.patch`
   (per-example weights in the loss, -w log p with a 2% floor for pushes down; skip-pad; validation split).
3. `cmake -B build-w -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=ON` then
   `cmake --build build-w --config Release --target llama-finetune-lora test-backend-ops`.
4. Check the loss: `test-backend-ops grad -o CROSS_ENTROPY_LOSS_MASKED -b CPU` and
   `test-backend-ops test -o CROSS_ENTROPY_LOSS_MASKED,CROSS_ENTROPY_LOSS_MASKED_BACK -b Vulkan0` must pass.

## Point the home at it

In the home's `config.json`: `"trainer": "auto"`, `"llamacpp_trainer": "<build-w>/bin/Release/llama-finetune-lora.exe"`,
`"llamacpp_device": "Vulkan0"` (the GPU; `llama-finetune-lora --list-devices`). Studio fills `gguf_model` and
`llamacpp_server` before each night with exactly what wake runs (`sleep_entry.llamacpp_paths`).

Switching a home from PyTorch experts: put a `REBUILD` file in the home; the next night relearns every memory from
the base model (the old experts cannot be continued by this trainer).

## Before the first real night (not yet done on this PC)

1. `scripts/vulkan/check_weights.py`: no weight = the unpatched trainer; +1 makes an answer likelier, -1 less likely.
2. Wake's llama-server loads a `lora.gguf` from this trainer and its answers change (format check).
3. One small night with the watchdog (`scripts/experiments/gpu_watchdog.ps1`).
