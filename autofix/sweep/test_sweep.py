import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import BatchEncoding, Qwen3Config, Qwen3ForCausalLM

from . import run as r
from .intervention import applied, encode, identifiers


class Tok:
    pad_token_id = 0

    def apply_chat_template(self, chat, **kw):
        return chat[0]["content"] + "\n"

    def __call__(self, s, **kw):
        def ids(x):
            return [ord(c) % 95 + 1 for c in x]

        if isinstance(s, str):
            return {
                "input_ids": ids(s),
                "offset_mapping": [(i, i + 1) for i in range(len(s))],
            }
        padded = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(ids(x)) for x in s], batch_first=True
        )
        return BatchEncoding(
            {"input_ids": padded, "attention_mask": (padded != 0).long()}
        )

    def decode(self, ids, **kw):
        return str(ids)


class TestSweep(unittest.TestCase):
    def test_split(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(r, "ROOT", Path(tmp)):
            jobs = [p for rank in range(2) for *_, p in r.pending(rank, 2)]
            self.assertEqual(len(jobs), 1296)
            self.assertEqual(len(set(jobs)), 1296)
            jobs[0].touch()
            self.assertEqual(len(list(r.pending(0, 1))), 1295)

    def test_targets(self):
        g = r.read(r.bench.HOME / "graph.json")
        for q in r.bench.cases():
            ts = identifiers(g, q["sql"], Tok()(q["sql"])["offset_mapping"])
            self.assertIn("table", [k for _, k, _ in ts])
        sql = "SELECT 'vehicles', code, code FROM dtc_codes"
        self.assertEqual(
            [a for a, _, _ in identifiers(g, sql, Tok()(sql)["offset_mapping"])],
            ["code", "dtc_codes"],
        )

    @torch.inference_mode()
    def test_inference(self):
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
        tok = Tok()
        g = r.read(r.bench.HOME / "graph.json")
        bank = encode(model, tok, g, [1, 2])
        q = r.bench.cases()[0]
        x = torch.tensor([[1, 4, 3, 5, 6, 7]])
        with patch.dict(r.DEPTH, {"tiny": [1, 2]}):
            rows = [
                r.infer(
                    model,
                    tok,
                    bank,
                    g,
                    q,
                    m,
                    "tiny" if m != "A" else "none",
                    0.05 if m != "A" else 0.0,
                    cap=3,
                )
                for m in "ABCDE"
            ]
        self.assertEqual(len({a["prompt"] for a in rows}), 1)
        self.assertNotIn("dtc_codes", rows[0]["prompt"])
        for row in rows:
            self.assertEqual(len(row["actual_rho"]), 0 if row["mode"] == "A" else 2)
            self.assertTrue(all(0 <= a["probability"] <= 1 for a in row["identifiers"]))
        for mode in "BCDE":
            with applied(model, bank, mode, [1, 2], 0.05, positions=3):
                full = model(x, use_cache=False).logits[:, -3:]
            with applied(model, bank, mode, [1, 2], 0.05):
                cache = None
                parts = []
                for chunk in (x[:, :4], x[:, 4:5], x[:, 5:]):
                    out = model(chunk, past_key_values=cache, use_cache=True)
                    cache = out.past_key_values
                    parts.append(out.logits[:, -1:])
                torch.testing.assert_close(
                    full, torch.cat(parts, dim=1), atol=1e-5, rtol=1e-4
                )
            self.assertTrue(all(not l._forward_hooks for l in model.model.layers))

    def test_full_report(self):
        import io
        from contextlib import redirect_stdout

        from . import review

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(r, "ROOT", Path(tmp)),
            patch.object(review, "ROOT", Path(tmp)),
            redirect_stdout(io.StringIO()),
        ):
            r.save(r.ROOT / "manifest.json", r.check())
            for q, m, d, rho, p in r.pending(0, 1):
                r.save(
                    p,
                    {
                        "id": q["id"],
                        "mode": m,
                        "depth": d,
                        "rho": rho,
                        "actual_rho": {"1": rho},
                        "input_tokens": 5,
                        "output_tokens": 2,
                        "capped": False,
                        "seconds": 1,
                        "sql": "SELECT 1",
                        "text": "<script>bad</script>",
                        "prompt": r.base.prompt({"schema": ""}, q["question"], "A"),
                        "correct": m == "C",
                        "original": "pass",
                        "variant": "pass" if m == "C" else "wrong result",
                        "table_recall": 0.0,
                        "column_recall": None,
                        "name_precision": 0.0,
                        "identifiers": [
                            {
                                "name": "vehicles",
                                "logp": -1 if m == "C" else -2,
                                "probability": 0.1,
                            }
                        ],
                    },
                )
            self.assertFalse(list(r.pending(0, 1)))
            review.report()
            data = r.read(r.ROOT / "results.json")
            self.assertEqual(len(data["metrics"]), 81)
            c = data["metrics"][2]
            self.assertEqual((c["control"], c["wins"]), ("B", 16))
            self.assertAlmostEqual(c["id_ratio"], 2.718281828)
            self.assertNotIn("<script>bad", (r.ROOT / "report.html").read_text())
            self.assertTrue((r.ROOT / "results.json.gz").exists())
