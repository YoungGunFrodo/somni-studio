"""The prompt read without gradients (models/prompt_frozen.py): same answer outputs as a whole forward, for
ordinary attention (Qwen3) and hybrid linear attention (Qwen3.5's Gated DeltaNet), with and without gradient
checkpointing. Tiny random models on the CPU."""
import unittest

import torch

from sleepai.models import prompt_frozen


def tiny(kind: str):
    from transformers import AutoModelForCausalLM
    if kind == "qwen3":
        from transformers import Qwen3Config
        cfg = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512)
    else:
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        cfg = Qwen3_5TextConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                                num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
                                linear_value_head_dim=16, linear_conv_kernel_dim=4, max_position_embeddings=512,
                                layer_types=["linear_attention", "linear_attention", "linear_attention",
                                             "full_attention"])
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg).float().eval()
    return model


class PromptFrozenTest(unittest.TestCase):
    def check(self, kind: str):
        model = tiny(kind)
        torch.manual_seed(1)
        ids = torch.randint(3, 128, (2, 150))
        att = torch.ones_like(ids)
        att[1, 140:] = 0                                      # right padding on the second row
        split = 120
        with torch.no_grad():
            whole = model.model(input_ids=ids, attention_mask=att).last_hidden_state
            part = prompt_frozen.forward(model.model, ids, att, split, prefill_chunk=50)
        self.assertTrue(torch.allclose(whole[0, split:], part[0, split:], atol=1e-4),
                        (whole[0, split:] - part[0, split:]).abs().max())
        self.assertTrue(torch.allclose(whole[1, split:140], part[1, split:140], atol=1e-4))
        self.assertEqual(float(part[:, :split].abs().sum()), 0.0)

        # Gradients reach the weights from the answer part, the same with gradient checkpointing.
        def grads(ckpt: bool):
            m = tiny(kind)
            m.train()
            if ckpt:
                m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            h = prompt_frozen.forward(m.model, ids, att, split, prefill_chunk=50)
            m.lm_head(h[:, split:]).float().logsumexp(-1).sum().backward()
            w = m.model.layers[0].mlp.up_proj.weight.grad
            self.assertIsNotNone(w)
            return w.clone()
        self.assertTrue(torch.allclose(grads(False), grads(True), atol=1e-4))

    def test_ordinary_attention(self):
        self.check("qwen3")

    def test_hybrid_linear_attention(self):
        self.check("qwen3.5")

    def check_experts(self, kind: str):
        """Through Somni's expert wrappers (models/experts.py, the trainer's own layers): the answer's outputs equal
        a whole forward's, and the experts' gradients are identical with and without gradient checkpointing."""
        from sleepai.models import experts
        torch.manual_seed(1)
        ids = torch.randint(3, 128, (1, 140))
        att = torch.ones_like(ids)
        split = 110

        def build(ckpt: bool):
            m = tiny(kind)
            m.train()
            ctx = {"gates": [], "record": False}
            wrapped = experts.wrap(m, {"q_proj", "v_proj", "up_proj", "down_proj", "in_proj_qkv", "out_proj"}, ctx)
            params = experts.add_expert(wrapped, rank=4, alpha=8, gate_bias=3.0)
            torch.manual_seed(2)
            with torch.no_grad():
                for prm in params:
                    prm.add_(torch.randn_like(prm) * 0.05)     # B starts at zero: give the expert an effect
            if ckpt:
                m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                m.enable_input_require_grads()
            return m, params

        m, _ = build(False)
        with torch.no_grad():
            whole = m.model(input_ids=ids, attention_mask=att).last_hidden_state
            part = prompt_frozen.forward(m.model, ids, att, split, prefill_chunk=40)
        self.assertTrue(torch.allclose(whole[:, split:], part[:, split:], atol=1e-4))

        def grads(ckpt: bool):
            m, params = build(ckpt)
            h = prompt_frozen.forward(m.model, ids, att, split, prefill_chunk=40)
            m.lm_head(h[:, split:]).float().logsumexp(-1).sum().backward()
            return torch.cat([prm.grad.flatten() for prm in params if prm.grad is not None])
        plain, ckpt = grads(False), grads(True)
        self.assertGreater(float(plain.abs().sum()), 0.0)
        self.assertTrue(torch.allclose(plain, ckpt, atol=1e-5), (plain - ckpt).abs().max())

    def test_experts_ordinary_attention(self):
        self.check_experts("qwen3")

    def test_experts_hybrid_linear_attention(self):
        self.check_experts("qwen3.5")

    def test_answer_start(self):
        lab = torch.full((2, 10), -100)
        lab[0, 6:] = 1
        lab[1, 4:8] = 1
        self.assertEqual(prompt_frozen.answer_start(lab), 4)


if __name__ == "__main__":
    unittest.main()
