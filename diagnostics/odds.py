"""First-token A/B log odds on the frozen Northwind choice pairs."""

import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
from statistics import mean, median

from northwind import runner as run
from northwind.review import LABELS


def check(root):
    meta = run.read(root / "manifest.json")
    data = run.read(root / "dataset.json")
    if (meta["model"], meta["revision"], meta["block"], meta["rho"], meta["batch"]) != (
        run.MODEL,
        run.REV,
        23,
        run.RHO,
        run.BATCH,
    ):
        raise ValueError("Model or settings differ from the Northwind run.")
    if (
        hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
        != meta["data"]
    ):
        raise ValueError("dataset.json differs from the frozen experiment")
    for path in ("steering.py", "northwind/runner.py"):
        if run.digest(Path(path)) != meta["files"][path]:
            raise ValueError("Changed " + path)
    for name in ("base-hidden", "typed-1", "typed-2", "relations"):
        if not (root / (name + ".pt")).is_file():
            raise FileNotFoundError(
                f"Missing {name}.pt. Run on the original VM with its cache."
            )
    return data


def label_ids(tok):
    labels = [tok.encode(k, add_special_tokens=False) for k in "AB"]
    if any(len(ids) != 1 for ids in labels) or labels[0] == labels[1]:
        raise ValueError("Expected separate one-token A and B labels")
    return [ids[0] for ids in labels]


def probe(model, tok, layer, bank, mode, prompts, ids):
    # Reuse the exact chat template, left padding, hook and generation settings.
    captured = []

    def record(module, args, out):
        z = out.logits[:, -1].float()
        pair = z[:, ids]
        mass = (pair.logsumexp(1) - z.logsumexp(1)).exp()
        captured.append((pair.tolist(), mass.tolist(), z.argmax(1).tolist()))

    handle = model.register_forward_hook(record)
    try:
        run.generate(model, tok, layer, bank, mode, prompts, 1)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError("Expected one forward pass")
    logits, masses, tops = captured[0]
    return [
        dict(a=a, b=b, mass=mass, top=tok.decode([top]), top_ab=top in ids)
        for (a, b), mass, top in zip(logits, masses, tops, strict=True)
    ]


def pair(q, mode, x, y):
    blind, swap = q["cases"][1:]
    target = swap["gold"]
    if (
        blind["prompt"] != swap["prompt"]
        or target not in ("A", "B")
        or blind["gold"] not in ("A", "B")
    ):
        raise ValueError("Invalid A/B pair")
    sign = 1 if target == "A" else -1
    before = sign * (x["a"] - x["b"])
    after = sign * (y["a"] - y["b"])
    if not all(map(math.isfinite, [before, after])):
        raise ValueError("Nonfinite logits")
    return dict(
        id=q["id"],
        kind=q["kind"],
        mode=mode,
        changed=target != blind["gold"],
        blind_gold=blind["gold"],
        swap_gold=target,
        delta=after - before,
        blind_margin=before,
        swap_margin=after,
        **{
            f"{v}_{k}": val
            for v, s in [("blind", x), ("swap", y)]
            for k, val in s.items()
        },
    )


def summary(rows):
    result = []
    for kind in ["overall", *sorted({r["kind"] for r in rows if r["changed"]})]:
        for m in run.MODES:
            group = [
                r
                for r in rows
                if r["mode"] == m and (kind == "overall" or r["kind"] == kind)
            ]
            if not group:
                continue
            d = [r["delta"] for r in group if r["changed"]]
            stable = [abs(r["delta"]) for r in group if not r["changed"]]
            if not d:
                continue
            result.append(
                dict(
                    kind=kind,
                    mode=m,
                    n=len(d),
                    mean_delta=mean(d),
                    median_delta=median(d),
                    toward=sum(v > 0 for v in d),
                    flat=d.count(0),
                    away=sum(v < 0 for v in d),
                    mean_abs_change=mean(map(abs, d)),
                    stable_n=len(stable),
                    stable_abs=mean(stable) if stable else None,
                    ab_mass=mean(
                        r[v + "_mass"] for r in group for v in ("blind", "swap")
                    ),
                    top_ab=mean(
                        r[v + "_top_ab"] for r in group for v in ("blind", "swap")
                    ),
                )
            )
    return result


def display(stats):
    out = [
        "GraphSteer · Northwind | choice | 68 changed + 12 stable",
        "Mode                  Mean Δ    Median Δ   Toward  Flat  Away   Mean |Δ|   Stable |Δ|   A+B mass  Top A/B",
    ]
    for s in stats:
        if s["kind"] != "overall":
            continue
        out.append(
            f"{s['mode']} {LABELS[s['mode']]:<16} {s['mean_delta']:+10.5f} {s['median_delta']:+10.5f} {s['toward']:7} {s['flat']:5} {s['away']:5} {s['mean_abs_change']:10.5f} {s['stable_abs']:12.5f} {s['ab_mass']:10.2%} {s['top_ab']:8.2%}"
        )
    out += [
        "Positive Δ favors the new answer. Stable |Δ| measures movement on unchanged questions.",
        "A and B should stay flat. F receives evidence. Check A+B mass before interpreting tiny shifts.",
    ]
    if any(
        s["mode"] in "AB" and (s["mean_abs_change"] or s["stable_abs"]) for s in stats
    ):
        out.append(
            "WARNING: negative controls moved. Check numerical noise before claiming an effect."
        )
    return "\n".join(out)


def evaluate(model, tok, layer, banks, items):
    ids = label_ids(tok)
    rows = []
    for n, batch in run.blocks(items):
        if batch[0]["format"] != "choice":
            continue
        for m in run.MODES:
            x, y = [
                probe(
                    model,
                    tok,
                    layer,
                    bank,
                    m,
                    [run.prompt(q["cases"][v], m) for q in batch],
                    ids,
                )
                for v, bank in enumerate(banks, 1)
            ]
            rows.extend(pair(q, m, a, b) for q, a, b in zip(batch, x, y, strict=True))
        print(
            f"{len(rows) // len(run.MODES)} questions scored across six modes",
            flush=True,
        )
    return rows


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from steering import Steering

    root = run.ROOT
    data = check(root)
    if not torch.cuda.is_available():
        raise RuntimeError("Run on the VM with one free CUDA GPU")
    device = "cuda:0"
    print("Loading cached Qwen3-8B and graph activations on one GPU...", flush=True)
    tok = AutoTokenizer.from_pretrained(run.MODEL, revision=run.REV)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        run.MODEL, revision=run.REV, torch_dtype=torch.bfloat16, device_map={"": device}
    ).eval()

    def mat(name):
        return torch.load(root / (name + ".pt"), map_location=device, weights_only=True)

    with torch.inference_mode():
        base, rel = mat("base-hidden"), mat("relations")
        banks = [
            Steering(data["graphs"][v], base, mat(f"typed-{v}"), rel) for v in (1, 2)
        ]
        rows = evaluate(model, tok, model.model.layers[23], banks, data["questions"])
    stats = summary(rows)
    if len(rows) != 480 or any(
        (s["n"], s["stable_n"]) != (68, 12) for s in stats if s["kind"] == "overall"
    ):
        raise ValueError("Incomplete choice data")
    out = root / "odds"
    out.mkdir(exist_ok=True)
    for name, values in [("pairs", rows), ("summary", stats)]:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)
        tmp = out / f"{name}.{os.getpid()}.tmp"
        tmp.write_text(buf.getvalue())
        tmp.replace(out / f"{name}.csv")
    run.save(
        out / "scores.json",
        dict(
            manifest_sha256=run.digest(root / "manifest.json"),
            torch=str(torch.__version__),
            token_ids=label_ids(tok),
            summary=stats,
            rows=rows,
        ),
    )
    print(display(stats))
    print("Saved", out)


if __name__ == "__main__":
    main()
