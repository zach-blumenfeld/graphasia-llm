"""GraphSteer steering at the last position of a Qwen3 decoder block."""

import torch
import torch.nn.functional as F


def documents(graph, typed):
    nodes = graph["nodes"]
    for n in nodes:
        text = f"{n['type']}: {n['name']}. {n['description']}"
        if typed:
            for k, b in n["neighbors"]:
                text += f"\n{n['name']} — {graph['relations'][k]} — {nodes[b]['name']}"
        yield text + "\nConcept:"


@torch.inference_mode()
def encode(model, tok, layer, texts, batch=8):
    # Right padding, gather the last real token. Keep only one block output.
    result = []
    for start in range(0, len(texts), batch):
        data = tok(texts[start : start + batch], padding=True, return_tensors="pt").to(
            model.device
        )
        positions = data.attention_mask.sum(1) - 1

        def capture(module, args, out):
            result.append(
                out[0][
                    torch.arange(len(positions), device=model.device), positions
                ].cpu()
            )

        hook = layer.register_forward_hook(capture)
        try:
            model.model(**data, use_cache=False)
        finally:
            hook.remove()
        if start % (batch * 50) == 0:
            print("encoding", start, "/", len(texts), flush=True)
    return torch.cat(result)


class Steering:
    def __init__(self, graph, base, typed, relations, tau=0.04, mix=0.5):
        self.tau = tau
        self.mix = mix
        self.bank = {}
        # Center and normalize to remove the shared activation background.
        for key, h in [("base", base), ("typed", typed), ("rels", relations)]:
            mu = h.float().mean(0)
            self.bank[key] = (F.normalize(h.float() - mu), mu)
        self.a, self.b, self.r = torch.tensor(
            graph["edges"], device=base.device
        ).T.contiguous()
        self.count = torch.bincount(self.a, minlength=len(base)).float().clamp_min(1)
        self.nr = len(relations)
        self.centers = [self.bank[k][0].mean(0) for k in ("base", "typed")]
        self.mode = "A"
        self.stats = []

    def propagate(self, p, q=None):
        # p carries node relevance, q gates edge types. Equal gates recover C.
        a, b, r = self.a, self.b, self.r

        def scatter(w, idx):
            return torch.zeros_like(p).scatter_add_(1, idx.expand(len(p), -1), w)

        if q is None:
            weights = (p / self.count)[:, a]
        else:
            gates = q[:, r].clamp_min(1e-12)
            weights = (p / scatter(gates, a).clamp_min(1e-12))[:, a] * gates
        return p.lerp(scatter(weights, b), self.mix)

    def shift(self, x):
        h = x.float()
        H, mu = self.bank["typed" if self.mode == "D" else "base"]

        def relevance(M, center):
            return (F.normalize(h - center) @ M.T / self.tau).softmax(-1)

        p = relevance(H, mu)
        if self.mode == "E":
            w = self.propagate(p, relevance(*self.bank["rels"]))
        elif self.mode in ("C", "D"):
            w = self.propagate(p)
        else:
            w = p
        v = w @ H - self.centers[self.mode == "D"]
        norm = h.norm(dim=-1, keepdim=True)
        y = (h + self.rho[:, None] * norm * F.normalize(v)).to(x.dtype)
        self.stats.append(
            torch.stack(
                [
                    ((y.float() - h).norm(dim=-1) / norm.flatten().clamp_min(1e-9)),
                    -(p * p.clamp_min(1e-30).log()).sum(-1),
                ],
                dim=1,
            )
        )
        return y

    def __call__(self, module, args, output):
        if self.mode == "A":
            return
        h = output[0]
        h[:, -1, :] = self.shift(h[:, -1, :])
        return output
