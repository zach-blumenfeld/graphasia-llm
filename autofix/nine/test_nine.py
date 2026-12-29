import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from northwind.test_study import Tokenizer

from . import review, run


class Extension(unittest.TestCase):
    def test_split(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "ROOT", Path(tmp)):
            paths = [p for i in range(2) for _, _, p in run.pending(i, 2)]
            self.assertEqual(len(paths), 48)
            self.assertEqual(len(set(paths)), 48)
            paths[0].touch()
            self.assertEqual(len(list(run.pending(0, 1))), 47)

    def test_names(self):
        for q in run.bench.cases():
            self.assertTrue(review.names(q["sql"])[0])
        self.assertEqual(
            review.names("SELECT v.model FROM vehicles v WHERE v.make='parts'"),
            ({"vehicles"}, {"make", "model"}),
        )

    @torch.inference_mode()
    def test_infer(self):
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
        tok = Tokenizer()
        graph = run.read(run.bench.HOME / "graph.json")
        bank = run.base.setup_bank(model, tok, layer, graph)
        q = run.bench.cases()[0]
        prompts = set()
        for m, expected in zip("GHI", "ABC"):
            r = run.base.infer(model, tok, layer, bank, run.EMPTY, q, run.NEW[m], cap=3)
            self.assertEqual(bank.mode, expected)
            self.assertEqual(r["actual_rho"] is None, m == "G")
            prompts.add(r["prompt"])
            self.assertIn(q["question"], r["prompt"])
            for t in run.bench.TABLES:
                self.assertNotIn(t, r["prompt"])
        self.assertEqual(len(prompts), 1)
