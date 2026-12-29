import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from northwind.test_study import Tokenizer

from . import run as r
from .attention import Memory, transition, weights


class Cross(unittest.TestCase):
    def test_distribution(self):
        torch.manual_seed(4)
        valid = torch.tensor([[1, 0, 0], [1, 1, 1], [1, 1, 0]], dtype=torch.bool)
        scores = torch.randn(2, 4, 7, 3, 3)
        a = transition({"nodes": [1, 2, 3], "edges": [(0, 1, 0), (1, 0, 0)]}, "cpu")
        expected = (
            scores.masked_fill(~valid, -torch.inf)
            .flatten(-2)
            .softmax(-1)
            .view_as(scores)
        )
        torch.testing.assert_close(weights(scores, valid, a, 0), expected)
        mixed = weights(scores, valid, a, 0.5)
        p = expected.sum(-1)
        torch.testing.assert_close(mixed.sum(-1), 0.5 * (p + p @ a))
        self.assertEqual(mixed[..., ~valid].count_nonzero().item(), 0)
        scores[..., 0, :] = -1e6
        shifted = weights(scores, valid, a, 0.5)
        self.assertTrue(torch.isfinite(shifted).all())
        self.assertTrue((shifted[..., 0, 0] > 0).all())

    @torch.inference_mode()
    def test_cache_and_hooks(self):
        torch.manual_seed(12)
        model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=101,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=3,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                eos_token_id=100,
                pad_token_id=0,
            )
        ).eval()
        tok = Tokenizer()
        layer = model.model.layers[1]
        g = r.read(r.bench.HOME / "graph.json")
        bank = Memory.encode(model, tok, layer, g)
        ids = torch.tensor([[1, 5, 8, 4, 5]])

        def f():
            return model(ids, use_cache=True).logits

        base = f()
        outs = []
        for alpha, mix in [(0, 0.5), (0.1, 0), (0.1, 0.5)]:
            hook = bank.attach(alpha, mix, [])
            try:
                outs.append(f())
            finally:
                hook.remove()
        torch.testing.assert_close(outs[0], base, rtol=0, atol=0)
        self.assertGreater((outs[1] - outs[2]).abs().max().item(), 1e-7)
        cases = r.bench.cases()
        rows = [r.infer(model, tok, bank, cases[0], m, cap=3) for m in r.LABELS]
        self.assertEqual(len({a["prompt"] for a in rows}), 1)
        for a in rows:
            self.assertNotIn("work_orders", a["prompt"])
            self.assertEqual(
                a["input_tokens"] + a["output_tokens"] - 1, a["cache_length"]
            )
            self.assertEqual(a["relative_delta"] == 0, a["mode"] == "A")
        torch.testing.assert_close(f(), base)
        self.assertFalse(layer.self_attn._forward_hooks)

    def test_report(self):
        import io
        import tempfile
        from contextlib import redirect_stdout
        from pathlib import Path
        from unittest.mock import patch

        from . import review

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(r, "ROOT", Path(tmp)),
            patch.object(review, "ROOT", Path(tmp)),
            redirect_stdout(io.StringIO()),
        ):
            r.save(r.ROOT / "manifest.json", r.check())
            paths = [item for i in range(2) for item in r.pending(i, 2)]
            self.assertEqual(len({x[2] for x in paths}), 48)
            for q, m, path in paths:
                r.save(
                    path,
                    {
                        "id": q["id"],
                        "mode": m,
                        "prompt": r.base.prompt({"schema": ""}, q["question"], "A"),
                        "sql": "SELECT 1",
                        "text": "SELECT 1",
                        "input_tokens": 20,
                        "output_tokens": 2,
                        "graph_tokens": 0 if m == "A" else 60,
                        "seconds": 0.1,
                        "capped": False,
                        "relative_delta": 0.01,
                        "original": "wrong result",
                        "variant": "wrong result",
                        "correct": False,
                    },
                )
            self.assertFalse(list(r.pending(0, 1)))
            review.report()
            self.assertEqual(len(r.read(r.ROOT / "results.json")["rows"]), 48)
            self.assertIn(
                "16/16 matched questions", (r.ROOT / "report.html").read_text()
            )
