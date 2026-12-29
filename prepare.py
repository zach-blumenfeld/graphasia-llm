"""Build the fixed pilot from a verified STaRK archive and Euphasia sources."""

import hashlib
import io
import json
import pickle
import random
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from live.scoring import register
from live.tasks import build
from live.worker import message

SHA = "f6f265f60b761784fb7c2f052359f9cd3bf9ea20c4a307865f62ce173b294dfc"
URL = "https://huggingface.co/datasets/snap-stanford/stark/resolve/main/skb/prime/processed.zip"
SEED = 521
DATA = Path("data")


def read_graph():
    p = DATA / "prime.zip"
    if not p.exists():
        tmp = p.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.replace(p)
    if hashlib.sha256(p.read_bytes()).hexdigest() != SHA:
        raise ValueError("STaRK archive failed verification")
    with zipfile.ZipFile(p) as z:
        # Never deserialize unverified pickles.
        def read(k):
            return z.read("processed/" + k)

        nodes = pickle.loads(read("node_info.pkl"))
        names = pickle.loads(read("edge_type_dict.pkl"))

        def tensor(k):
            return torch.load(
                io.BytesIO(read(k + ".pt")), map_location="cpu", weights_only=True
            ).numpy()

        x, y = tensor("edge_index")
        return nodes, names, x, y, tensor("edge_types")


def subgraph(nodes, x, y, limit=5000):
    # Seeded breadth-first traversal with a per-node fanout to avoid a single hub.
    from collections import deque

    order = np.argsort(x, kind="stable")
    ends = np.searchsorted(x, np.arange(len(nodes) + 1), sorter=order)
    rng = random.Random(SEED)
    start = next(
        i
        for i in sorted(nodes)
        if str(nodes[i]["name"]).lower() == "metformin" and nodes[i]["type"] == "drug"
    )
    tree = set()
    queue = deque([start])
    ids = {start: 0}
    while queue and len(ids) < limit:
        i = queue.popleft()
        neighbors = sorted(set(y[order[ends[i] : ends[i + 1]]].tolist()) - ids.keys())
        for j in rng.sample(neighbors, min(len(neighbors), 32, limit - len(ids))):
            tree.add((ids[i], len(ids)))
            ids[j] = len(ids)
            queue.append(j)
    if len(ids) != limit:
        raise ValueError("graph too small")
    return list(ids), tree


def description(n):
    d = n.get("details") or {}
    for key in (
        "description",
        "mondo_definition",
        "umls_description",
        "orphanet_definition",
        "summary",
        "summation",
    ):
        v = d.get(key)
        if isinstance(v, list) and v:
            v = v[0]
        if isinstance(v, dict):
            v = v.get("text")
        if isinstance(v, str) and v.strip().lower() not in ("", "nan", "none"):
            return " ".join(v.split()[:64])
    return ""


def relationships(nodes, edges, rels):
    pairs = {}
    choices = ["indication", "contraindication", "off-label use"]
    for a, b, k in edges:
        if nodes[a]["type"] == "drug" and nodes[b]["type"] == "disease":
            pairs.setdefault((a, b), set()).add(rels[k])
    out = []
    used = set()
    rng = random.Random(SEED)
    for ans in choices + choices[:2]:
        candidates = sorted(
            (a, b)
            for (a, b), labels in pairs.items()
            if labels == {ans}
            and a not in used
            and b not in used
            and (rels.index(ans), b) in nodes[a]["neighbors"]
        )
        a, b = rng.choice(candidates)
        used.update([a, b])
        prompt = f"Which relationship does STaRK-Prime record from the drug {nodes[a]['name']} to the disease {nodes[b]['name']}? Return exactly one label from this list: indication, contraindication, off-label use."
        out.append(
            dict(
                task="relationship",
                id=f"edge/{a}/{b}",
                prompt=prompt,
                answer=ans,
                endpoints=[a, b],
            )
        )
    rng.shuffle(out)
    return out


def main():
    DATA.mkdir(exist_ok=True)
    raw, types, x, y, k = read_graph()
    ids, tree = subgraph(raw, x, y)
    index = np.full(len(raw), -1)
    index[ids] = np.arange(len(ids))
    mask = (index[x] >= 0) & (index[y] >= 0)
    # Bound each outgoing relation independently while retaining the spanning tree.
    all_edges = np.unique(
        np.stack((index[x[mask]], k[mask], index[y[mask]]), 1), axis=0
    )
    groups = np.flatnonzero(
        np.r_[True, np.any(np.diff(all_edges[:, :2], axis=0), axis=1), True]
    )
    edges = []
    rng = random.Random(SEED)
    for start, end in zip(groups, groups[1:]):
        a, r = map(int, all_edges[start, :2])
        targets = all_edges[start:end, 2].tolist()
        keep = set(rng.sample(targets, min(len(targets), 12)))
        keep.update(b for b in targets if (a, b) in tree or (b, a) in tree)
        if types[r] in ("indication", "contraindication", "off-label use"):
            keep.update(targets)
        edges.extend([a, b, r] for b in sorted(keep))
    rels = [types[i] for i in range(len(types))]
    nodes = [
        dict(
            index=i,
            name=str(raw[i]["name"]),
            type=raw[i]["type"],
            description=description(raw[i]),
        )
        for i in ids
    ]
    adj = [[] for _ in nodes]
    for a, b, r in edges:
        adj[a].append((r, b))
    for i, node in enumerate(nodes):
        rng = random.Random(SEED + i)
        nb = adj[i].copy()
        rng.shuffle(nb)
        nb.sort(
            key=lambda t: (
                rels[t[0]] not in ("indication", "contraindication", "off-label use")
            )
        )
        node["neighbors"] = nb[:8]
    print("graph", len(nodes), len(edges), len(set(e[2] for e in edges)), flush=True)
    questions = relationships(nodes, edges, rels)
    items, pool = build(Path("data/euph"))
    rng = random.Random(SEED)
    names = [
        n["name"]
        for n in nodes
        if len(n["name"]) >= 5 and n["description"] and n["type"] == "disease"
    ]
    labels = {n["name"].casefold() for n in nodes if len(n["name"]) >= 5}
    pattern = re.compile(
        r"(?<!\w)(?:"
        + "|".join(map(re.escape, sorted(labels, key=lambda s: (-len(s), s))))
        + r")(?!\w)",
        re.IGNORECASE,
    )
    inputs = []
    for name in rng.sample(sorted(set(names)), 5):
        inputs.append(
            dict(
                task="explain",
                id="explain/" + name,
                prompt=message(name, "", "A", "explain"),
                source=name,
                coverage=[name],
            )
        )
    for task in ("summarize", "rewrite"):
        candidates = []
        for row in items:
            if row["task"] != task:
                continue
            source = row["lay"]
            found = sorted(set(pattern.findall(source.casefold())))
            if found:
                candidates.append(
                    dict(
                        task=task,
                        id=row["id"],
                        source=source,
                        prompt=message(source, "", "A", task),
                        abstract=row["abstract"],
                        coverage=found,
                    )
                )
        print(task, len(candidates))
        inputs.extend(rng.sample(candidates, 5))
    for q in questions:
        q["in_text"] = any(
            [rels.index(q["answer"]), q["endpoints"][1]] == list(t)
            for t in nodes[q["endpoints"][0]]["neighbors"]
        )
        inputs.append(q)
    for file, obj in [
        ("graph", dict(nodes=nodes, edges=edges, relations=rels, seed=SEED, sha=SHA)),
        ("inputs", inputs),
        ("weights", register(pool)),
    ]:
        p = DATA / (file + ".json")
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, sort_keys=True))
        tmp.replace(p)
    print("Frozen", len(inputs), "inputs", len(pool), "reference pairs")


if __name__ == "__main__":
    main()
