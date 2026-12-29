import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from pilot import LEVELS, decode
from steering import Steering, documents, encode


class TestPilot(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(27)
        self.graph = {"edges": [[0, 1, 0], [0, 2, 1], [1, 0, 0], [2, 1, 1]]}
        self.s = Steering(
            self.graph, torch.randn(3, 32), torch.randn(3, 32), torch.randn(2, 32)
        )

    def test_launcher_without_arguments(self):
        # Reach the supervisor device check without loading weights on any GPU.
        with tempfile.TemporaryDirectory() as folder:
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("pilot.py"))],
                env=dict(os.environ, RUN=folder, WORKERS="0"),
                capture_output=True,
                text=True,
                timeout=90,
            )
            self.assertIn("RuntimeError: Check nvidia-smi and WORKERS", proc.stderr)

    def test_sparse(self):
        p = torch.tensor([[0.3, 0.4, 0.3]])
        expected = p.lerp(
            p @ torch.tensor([[0.0, 0.5, 0.5], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), 0.5
        )
        torch.testing.assert_close(self.s.propagate(p), expected)
        torch.testing.assert_close(self.s.propagate(p, torch.ones(1, 2)), expected)
        torch.testing.assert_close(
            self.s.propagate(p, torch.tensor([[0.8, 0.2]])),
            p.lerp(torch.tensor([[0.4, 0.54, 0.06]]), 0.5),
        )

    @torch.inference_mode()
    def test_qwen(self):
        config = Qwen3Config(
            vocab_size=101,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
        m = Qwen3ForCausalLM(config).eval()
        layer = m.model.layers[1]
        prompt = torch.tensor([[3, 5, 7]])
        from transformers import BatchEncoding

        def tokenizer(texts, **kwargs):
            ids = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(x) for x in texts], batch_first=True
            )
            return BatchEncoding(
                {"input_ids": ids, "attention_mask": (ids != 0).long()}
            )

        texts = [[1, 2, 3], [1, 3]]
        torch.testing.assert_close(
            encode(m, tokenizer, layer, texts),
            encode(m, tokenizer, layer, texts, batch=1),
            atol=1e-6,
            rtol=1e-5,
        )
        for mode in "ABCDE":
            rows = decode(
                m,
                layer,
                self.s,
                prompt,
                mode,
                [0.0] if mode == "A" else LEVELS,
                [-1],
                7,
            )
            for r in rows:
                seq = torch.cat([prompt, torch.tensor([r["ids"]])], 1)
                pred = m(seq).logits[0, 2:-1].log_softmax(-1)
                self.assertAlmostEqual(
                    -pred[range(7), r["ids"]].mean().item(), r["base_nll"], places=5
                )
                self.assertAlmostEqual(r["rho"], r["actual_rho"], places=5)
                if mode == "A":
                    self.assertEqual(pred.argmax(-1).tolist(), r["ids"])
                else:
                    self.assertGreater(r["kl"], 0)
            self.assertFalse(layer._forward_hooks)

    def test_frozen(self):
        if not Path("data/graph.json").exists():
            self.skipTest("prepare first")
        g = json.loads(Path("data/graph.json").read_text())
        items = json.loads(Path("data/inputs.json").read_text())
        self.assertEqual(len(g["nodes"]), 5000)
        self.assertEqual(len(set(x["prompt"] for x in items)), 20)
        self.assertEqual(len(set(a for a, b, r in g["edges"])), 5000)
        self.assertEqual(len(set(r for a, b, r in g["edges"])), 18)
        docs = list(documents(g, True))
        for q in items:
            if q["task"] != "relationship":
                continue
            a, b = q["endpoints"]
            self.assertEqual(
                [g["relations"][r] for x, y, r in g["edges"] if (x, y) == (a, b)],
                [q["answer"]],
            )
            self.assertIn(q["answer"] + " — " + g["nodes"][b]["name"], docs[a])


if __name__ == "__main__":
    unittest.main()
