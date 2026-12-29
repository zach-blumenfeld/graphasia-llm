"""One-time graph encoding and matched block-output interventions."""

import math
import re
from contextlib import ExitStack, contextmanager

import torch
import torch.nn.functional as F

from autofix.cross.attention import Memory
from steering import Steering, documents


def encode(model, tok, graph, blocks):
    """One pass for the original pooled nodes and one for ordered node tokens."""
    tok.padding_side = "right"
    pooled = {}
    memory = {}
    for compact in [True, False]:
        texts = list(documents(graph, False))
        if not compact:
            texts = [s.removesuffix("\nConcept:") for s in texts]
        data = tok(
            texts,
            padding=True,
            add_special_tokens=False,
            truncation=False,
            return_tensors="pt",
        ).to(model.device)
        pos = data.attention_mask.sum(1) - 1

        lookup = {}

        def capture(
            layer,
            args,
            out,
            compact=compact,
            pos=pos,
            mask=data.attention_mask,
            lookup=lookup,
        ):
            i = lookup[layer]
            if compact:
                h = out[0][torch.arange(len(pos), device=model.device), pos]
                pooled[i] = Steering(graph, h, h, h[: len(graph["relations"])])
            else:
                memory[i] = Memory(
                    model.model.layers[i - 1].self_attn, out, mask, graph
                )

        with ExitStack() as stack:
            for i in blocks:
                block = model.model.layers[i - 1]
                target = block if compact else block.input_layernorm
                lookup[target] = i
                stack.enter_context(target.register_forward_hook(capture))
            model.model(**data, use_cache=False)
    if set(pooled) != set(blocks) or set(memory) != set(blocks):
        raise RuntimeError("Incomplete graph capture")
    return {i: (pooled[i], memory[i]) for i in blocks}


@contextmanager
def applied(model, banks, mode, blocks, rho, positions=1):
    """Only update predictor positions, including all reference positions during scoring."""
    stats = {i: [] for i in blocks}
    with ExitStack() as stack:
        for i in blocks:
            block = model.model.layers[i - 1]
            pooled, memory = banks[i]
            if mode in ("B", "C"):
                pooled.mode = mode
                pooled.stats = []
                pooled.rho = torch.tensor([rho], device=model.device)

            def change(layer, args, out, i=i, pooled=pooled, memory=memory):
                x = out[0][:, -positions:, :]
                if mode in ("B", "C"):
                    y = pooled.shift(x.flatten(0, 1)).view_as(x)
                    actual = pooled.stats.pop()[:, 0]
                else:
                    # Use the native pre-attention representation for the query.
                    query = layer.input_layernorm(args[0][:, -positions:, :])
                    direction = memory.read(query, 0.5 if mode == "E" else 0.0).float()
                    h = x.float()
                    norm = h.norm(dim=-1, keepdim=True)
                    y = (h + rho * norm * F.normalize(direction, dim=-1)).to(x.dtype)
                    actual = (y.float() - h).norm(dim=-1) / norm.squeeze(-1).clamp_min(
                        1e-9
                    )
                stats[i].append(actual.mean())
                out[0][:, -positions:, :] = y
                return out

            stack.enter_context(block.register_forward_hook(change))
        yield stats


def identifiers(graph, sql, offsets):
    catalog = {
        n["name"].split(".")[-1].lower(): n["type"]
        for n in graph["nodes"]
        if n["type"] in ("table", "column")
    }
    seen = set()
    targets = []
    for m in re.finditer(r"'(?:''|[^'])*'|[A-Za-z_]\w*", sql):
        name = m[0].lower()
        if name not in catalog or name in seen:
            continue
        seen.add(name)
        idx = [i for i, (a, b) in enumerate(offsets) if b > m.start() and a < m.end()]
        if not idx:
            raise ValueError(name)
        targets.append((name, catalog[name], idx))
    if not targets:
        raise ValueError("No reference identifiers")
    return targets


def diagnostic(model, tok, graph, ids, sql, banks, mode, blocks, rho):
    # Isolated teacher-forced pass after generation. No cache reuse with generation.
    ref = tok(sql, add_special_tokens=False, return_offsets_mapping=True)
    targets = identifiers(graph, sql, ref["offset_mapping"])
    labels = torch.tensor([ref["input_ids"]], device=model.device)
    n = labels.shape[1]
    seq = torch.cat([ids, labels[:, :-1]], dim=1)
    with applied(model, banks, mode, blocks, rho, positions=n):
        logits = (
            model(input_ids=seq, use_cache=False, logits_to_keep=n).logits[0].float()
        )
    logp = -F.cross_entropy(logits, labels[0], reduction="none")
    values = logp.tolist()
    details = []
    for name, kind, idx in targets:
        total = sum(values[j] for j in idx)
        details.append(
            {
                "name": name,
                "kind": kind,
                "tokens": len(idx),
                "logp": total,
                "probability": math.exp(total),
                "first_token_logp": values[idx[0]],
            }
        )
    return details
