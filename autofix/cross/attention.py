"""Frozen Qwen3 graph branch. No graph positions in language attention."""

import torch


def transition(graph, device):
    n = len(graph["nodes"])
    a = torch.zeros(n, n)
    for i, j, _ in graph["edges"]:
        a[i, j] = 1
    isolated = a.sum(1) == 0
    a[isolated, isolated] = 1
    return (a / a.sum(1, keepdim=True)).to(device)


def weights(scores, valid, adj, mix):
    """[..., node, token]. Factorize the flat softmax for stable redistribution."""
    s = scores.float().masked_fill(~valid, -torch.inf)
    p = s.logsumexp(-1).softmax(-1)
    w = p.lerp(p @ adj, mix)
    return s.softmax(-1) * w.unsqueeze(-1)


class Memory:
    def __init__(self, attn, hidden, valid, graph):
        self.attn = attn
        self.valid = valid.bool()
        if not self.valid.any(-1).all():
            raise ValueError("Empty node")
        self.adj = transition(graph, hidden.device)
        n, t, _ = hidden.shape

        def expand(x):
            # [node, token, KV head, width] -> [query head, node*token, width]
            return (
                x.flatten(0, 1)
                .transpose(0, 1)
                .repeat_interleave(attn.num_key_value_groups, dim=0)
            )

        shape = (n, t, -1, attn.head_dim)
        self.keys = expand(attn.k_norm(attn.k_proj(hidden).view(shape)))
        self.values = expand(attn.v_proj(hidden).view(shape))

    @classmethod
    def encode(cls, model, tok, layer, graph):
        docs = [f"{n['type']}: {n['name']}. {n['description']}" for n in graph["nodes"]]
        tok.padding_side = "right"
        data = tok(
            docs,
            padding=True,
            truncation=False,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(model.device)
        captured = []
        handle = layer.input_layernorm.register_forward_hook(
            lambda _m, _args, x: captured.append(x)
        )
        try:
            model.model(**data, use_cache=False)
        finally:
            handle.remove()
        (hidden,) = captured
        return cls(layer.self_attn, hidden, data.attention_mask, graph)

    def read(self, x, mix):
        a = self.attn
        b, t, _ = x.shape
        q = a.q_norm(a.q_proj(x).view(b, t, -1, a.head_dim)).transpose(1, 2)
        scores = (q @ self.keys.transpose(-1, -2)).float() * a.scaling
        w = weights(scores.unflatten(-1, self.valid.shape), self.valid, self.adj, mix)
        heads = w.flatten(-2).to(self.values.dtype) @ self.values
        return a.o_proj(heads.transpose(1, 2).reshape(b, t, -1))

    def attach(self, alpha, mix, stats):
        def hook(_module, _args, kwargs, output):
            language = output[0]
            delta = self.read(kwargs["hidden_states"], mix) * alpha
            y = language + delta
            stats.append(
                torch.stack(
                    [
                        (y[:, -1].float() - language[:, -1].float()).norm(),
                        language[:, -1].float().norm(),
                    ]
                )
            )
            return (y, *output[1:])

        return self.attn.register_forward_hook(hook, with_kwargs=True)
