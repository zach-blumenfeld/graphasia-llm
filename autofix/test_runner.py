import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from northwind.test_study import Tokenizer

from . import review
from . import runner as r


class Pilot(unittest.TestCase):
    def test_inputs(self):
        graph = r.read(r.bench.HOME / "graph.json")
        self.assertEqual(len(graph["nodes"]), 32)
        self.assertEqual(len(graph["edges"]), 74)
        for q in r.bench.cases():
            inputs = [r.prompt(graph, q["question"], m) for m in r.MODES]
            self.assertEqual(len(set(inputs)), 2)
            for m, p in zip(r.MODES, inputs):
                self.assertIn(q["question"], p)
                self.assertNotIn(q["sql"], p)
                self.assertEqual(graph["context"] in p, m in "DEF")
        self.assertEqual(r.clean("```sql\nSELECT 1\n```"), "SELECT 1")
        self.assertFalse(r.score("Q01", "DROP TABLE vehicles")["correct"])
        self.assertTrue(r.score("Q01", r.bench.cases()[0]["sql"])["correct"])

    @torch.inference_mode()
    def test_hook(self):
        torch.manual_seed(11)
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
        g = r.read(r.bench.HOME / "graph.json")
        bank = r.setup_bank(model, tok, layer, g)
        for m in r.MODES:
            out = r.infer(model, tok, layer, bank, g, r.bench.cases()[0], m, cap=3)
            self.assertEqual(
                bank.mode,
                {"A": "A", "B": "B", "C": "C", "D": "A", "E": "B", "F": "C"}[m],
            )
            self.assertEqual(out["actual_rho"] is None, m in "AD")
            self.assertFalse(layer._forward_hooks)

    def test_resume_and_report(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(r, "ROOT", Path(folder)),
            redirect_stdout(io.StringIO()),
        ):
            r.freeze(2)
            r.freeze(2)
            with self.assertRaises(RuntimeError):
                r.freeze(1)
            with self.assertRaises(RuntimeError):
                review.report(r.ROOT)
            for q in r.bench.cases():
                for m in r.MODES:
                    r.save(
                        r.ROOT / f"{q['id']}-{m}.json",
                        {
                            "id": q["id"],
                            "mode": m,
                            "original": "pass",
                            "variant": "pass" if m == "C" else "wrong result",
                            "correct": m == "C",
                            "capped": False,
                            "input_tokens": 10,
                            "output_tokens": 1,
                            "seconds": 0.5,
                            "text": "<script>",
                            "prompt": "x",
                        },
                    )
            review.report(r.ROOT)
            self.assertIn("C vs B   16 / 0", review.display(r.ROOT))
            self.assertNotIn("<script>", (r.ROOT / "report.html").read_text())
