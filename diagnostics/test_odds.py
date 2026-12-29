import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from northwind.dataset import build
from northwind.test_study import Tokenizer
from steering import Steering

from .odds import display, evaluate, pair, summary


class Labels(Tokenizer):
    def encode(self, text, **kwargs):
        return [ord(text)]


class Odds(unittest.TestCase):
    def test_direction(self):
        q = dict(
            id=1,
            kind="test",
            cases=[{}, dict(gold="A", prompt="same"), dict(gold="B", prompt="same")],
        )
        x = dict(a=3, b=0, mass=0.5, top_ab=True)
        y = dict(a=3, b=1, mass=0.5, top_ab=True)
        self.assertEqual(pair(q, "C", x, y)["delta"], 1)
        q["cases"][1:] = reversed(q["cases"][1:])
        self.assertEqual(pair(q, "C", x, y)["delta"], -1)
        self.assertEqual(pair(q, "C", x, x)["delta"], 0)

    @torch.inference_mode()
    def test_replay(self):
        torch.manual_seed(1)
        _, items = build()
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
        layer = model.model.layers[1]
        base = torch.randn(4, 32)
        banks = [
            Steering(
                dict(edges=[[j, (j + i) % 4, j % 2] for j in range(4)]),
                base,
                torch.randn(4, 32),
                torch.randn(2, 32),
            )
            for i in [1, 2]
        ]
        rows = evaluate(model, Labels(), layer, banks, items)
        self.assertEqual(len(rows), 480)
        self.assertFalse(model._forward_hooks or layer._forward_hooks)
        self.assertTrue(all(r["delta"] == 0 for r in rows if r["mode"] in "AB"))
        self.assertTrue(any(r["delta"] for r in rows if r["mode"] == "C"))
        stats = summary(rows)
        self.assertIn("Stable", display(stats))
        self.assertTrue(
            all(
                s["toward"] + s["flat"] + s["away"] == 68 and s["stable_n"] == 12
                for s in stats
                if s["kind"] == "overall"
            )
        )
