import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import BatchEncoding, Qwen3Config, Qwen3ForCausalLM

from .dataset import MODES, build
from .review import collect, report, score, stats
from .runner import load, prompt, run_batches


class Tokenizer:
    pad_token_id = 0
    padding_side = "right"

    def apply_chat_template(self, chat, **kwargs):
        return chat[0]["content"]

    def __call__(self, texts, **kwargs):
        ids = [torch.tensor([1] + [2 + (ord(c) % 96) for c in t[:30]]) for t in texts]
        left = self.padding_side == "left"
        x = torch.nn.utils.rnn.pad_sequence(
            [i.flip(0) if left else i for i in ids], batch_first=True
        )
        if left:
            x = x.flip(1)
        return BatchEncoding(dict(input_ids=x, attention_mask=(x != 0).long()))

    def decode(self, ids, **kwargs):
        return str(ids)


class Northwind(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graphs, cls.items = build()

    def test_facts(self):
        a, b, c = self.graphs
        self.assertEqual(b["nodes"], c["nodes"])
        self.assertEqual(a["facts"], b["facts"])
        self.assertEqual(
            Counter(e[2] for e in b["facts"]), {0: 77, 1: 77, 2: 830, 3: 2155}
        )
        for end in [0, 1]:
            degree = lambda g: Counter((e[end], e[2]) for e in g["facts"])
            self.assertEqual(degree(b), degree(c))
        self.assertEqual(len({tuple(e[:3]) for e in c["facts"]}), 3139)
        self.assertTrue(
            all(n["name"] != m["name"] for n, m in zip(a["nodes"], b["nodes"]))
        )
        self.assertEqual(len(set(n["name"] for n in b["nodes"])), 1035)
        self.assertEqual(len(self.items), 160)
        self.assertEqual(
            Counter(
                q["cases"][1]["gold"] for q in self.items if q["format"] == "choice"
            ),
            {"A": 40, "B": 40},
        )
        for q in self.items:
            a, b, c = q["cases"]
            self.assertEqual(b["gold"] == c["gold"], q["kind"] == "unchanged")
            for m in "ABCDE":
                self.assertEqual(prompt(b, m), prompt(c, m))
            for z in [b, c]:
                if q["format"] == "choice":
                    self.assertIn(z["gold"] + ") " + z["truth"], z["prompt"])
                elif q["kind"] != "units":
                    for term in z["truth"].split(" | "):
                        self.assertNotIn(term, z["prompt"])
                if q["kind"] == "units":
                    self.assertEqual(
                        int(z["truth"]),
                        sum(
                            int(s.split("quantity ")[1][:-1])
                            for s in z["evidence"].splitlines()
                        ),
                    )

    def test_report(self):
        rows = [
            dict(
                id=q["id"],
                version=v,
                mode=m,
                text=q["cases"][v if m == "F" else 1]["gold"],
                capped=False,
                correct=score(q["cases"][v if m == "F" else 1]["gold"], case["gold"]),
            )
            for q in self.items
            for m in MODES
            for v, case in enumerate(q["cases"])
        ]
        for s in stats(self.items, rows):
            if s["kind"] == "overall":
                self.assertEqual(s["both"], int(s["mode"] == "F"))
                self.assertEqual(s["drift"], 0)
        with tempfile.TemporaryDirectory() as d:
            report(Path(d), self.items, rows)
            self.assertEqual(
                (Path(d) / "report.html").read_text().count("<details"), 160
            )
        self.assertTrue(score("b | a.", "A | B"))
        self.assertFalse(score("A or B", "A"))

    @torch.inference_mode()
    def test_generation(self):
        torch.manual_seed(14)
        config = Qwen3Config(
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
        model = Qwen3ForCausalLM(config).eval()
        tok = Tokenizer()
        layer = model.model.layers[1]
        tiny = [
            dict(
                nodes=g["nodes"][:3],
                edges=[[0, 1, 0], [1, 2, 1], [2, 0, 0]],
                typed=g["typed"][:3],
                relations=g["relations"],
            )
            for g in self.graphs
        ]
        with (
            tempfile.TemporaryDirectory() as d,
            patch("northwind.runner.ROOT", Path(d)),
            patch.dict(os.environ, WORKERS="1"),
        ):
            banks = load(model, tok, layer, tiny, 0)
            subset = self.items[:4]
            for _ in range(2):
                run_batches(model, tok, layer, banks, subset, 0, 1, Path(d))
            rows = collect(Path(d))
            self.assertEqual(len(rows), 72)
            self.assertFalse(layer._forward_hooks)
            for s in stats(subset, rows):
                if s["mode"] in "AB" and s["changed"]:
                    self.assertEqual(s["flipped"], 0)
