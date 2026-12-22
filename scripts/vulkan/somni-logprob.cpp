// Somni: log-probability of each completion under a model (+ optional LoRA, --lora), for DPO's reference and
// policy terms (scripts/dpo_train.py). Same tokenization as the trainer's prompt/completion rows (common/finetune.cpp):
// the whole text tokenized once, the prompt's own token count marks where the completion starts.
//   llama-somni-logprob -m model.gguf [--lora a.gguf] -f rows.jsonl -c 3072 -b 3072 -ub 512 -ngl 999 [-dev Vulkan0]
// Prints one JSON line per row: {"i": n, "logp": sum, "n": completion tokens}.
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "log.h"
#include <nlohmann/json.hpp>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_PERPLEXITY)) {
        return 1;
    }
    common_init();
    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    llama_context * ctx = init->context();
    if (!model || !ctx) {
        LOG_ERR("unable to load the model\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_ctx = (int) llama_n_ctx(ctx);
    const int n_batch = (int) llama_n_batch(ctx);

    std::ifstream in(params.prompt_file);
    if (!in) {
        LOG_ERR("cannot read %s\n", params.prompt_file.c_str());
        return 1;
    }
    std::string line;
    int i = -1;
    while (std::getline(in, line)) {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        ++i;
        auto row = nlohmann::json::parse(line);
        const std::string prompt = row.at("prompt").get<std::string>();
        const std::string completion = row.at("completion").get<std::string>();
        auto toks = common_tokenize(ctx, prompt + completion, false, true);
        const size_t n_prompt = common_tokenize(ctx, prompt, false, true).size();
        if (toks.size() <= n_prompt || (int) toks.size() > n_ctx || n_prompt == 0) {
            printf("{\"i\": %d, \"logp\": null, \"n\": 0}\n", i);
            fflush(stdout);
            continue;
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        double sum = 0.0;
        const int n = (int) toks.size();
        common_batch batch(ctx);
        for (int start = 0; start < n - 1; start += n_batch) {
            const int end = std::min(n - 1, start + n_batch);   // the last token is only predicted, never fed
            batch.clear();
            for (int t = start; t < end; ++t) {
                // logits only where the next token is a completion token
                batch.add(toks[t], t, 0, (size_t) (t + 1) >= n_prompt);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                LOG_ERR("decode failed on row %d\n", i);
                return 1;
            }
            for (int t = start; t < end; ++t) {
                if ((size_t) (t + 1) < n_prompt) continue;
                const float * lg = llama_get_logits_ith(ctx, t - start);   // by the token's place in the batch
                double mx = lg[0];
                for (int v = 1; v < n_vocab; ++v) mx = std::max(mx, (double) lg[v]);
                double z = 0.0;
                for (int v = 0; v < n_vocab; ++v) z += std::exp((double) lg[v] - mx);
                sum += (double) lg[toks[t + 1]] - mx - std::log(z);
            }
        }
        printf("{\"i\": %d, \"logp\": %.6f, \"n\": %d}\n", i, sum, (int) (toks.size() - n_prompt));
        fflush(stdout);
    }
    llama_backend_free();
    return 0;
}
