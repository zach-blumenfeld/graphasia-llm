"""Public Northwind, blinded copy and degree-preserving counterfactual."""

import csv
import hashlib
import random
import sqlite3
import urllib.request
from collections import defaultdict
from contextlib import closing
from pathlib import Path

SOURCE = "https://data.neo4j.com/northwind/"
SEED = 904517
TYPES = {
    "Product": "productName",
    "Category": "categoryName",
    "Supplier": "companyName",
    "Customer": "companyName",
    "Order": "orderID",
}
REL = ["PART_OF", "SUPPLIES", "PURCHASED", "ORDERS"]
WORDS = [
    "belongs to category",
    "supplies",
    "purchased",
    "contains",
    "includes product",
    "supplied by",
    "purchased by",
    "included in order",
]
VERSIONS = ["original", "blind", "swap"]
MODES = "ABCDEF"


def sources(folder):
    folder.mkdir(parents=True, exist_ok=True)
    tables = {}
    for line in Path(__file__).with_name("sources.sha256").read_text().splitlines():
        digest, file = line.split()
        path = folder / file
        if not path.exists():
            with urllib.request.urlopen(SOURCE + file, timeout=60) as resp:
                raw = resp.read()
        else:
            raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Source changed: " + file)
        if not path.exists():
            path.write_bytes(raw)
        with path.open(encoding="utf-8-sig", newline="") as f:
            tables[file[:-4]] = list(csv.DictReader(f))
    return tables


def build(folder=Path("data/northwind")):
    t = sources(folder)
    original = []
    ids = {}
    blind = []
    rng = random.Random(SEED)
    for kind, col in TYPES.items():
        entries = t[kind.lower() + "s" if kind != "Category" else "categories"]
        codes = rng.sample(range(100000, 999999), len(entries))
        for row, code in zip(entries, codes):
            i = len(original)
            ids[kind, row[kind.lower() + "ID"]] = i
            original.append(dict(type=kind, name=row[col]))
            blind.append(dict(type=kind, name=kind[:2].upper() + str(code)))
    assert len(ids) == len(original) == 1035
    edges = []

    def link(a, b, k, row, qty=0):
        edges.append(
            [ids[a, row[a.lower() + "ID"]], ids[b, row[b.lower() + "ID"]], k, qty]
        )

    for row in t["products"]:
        link("Product", "Category", 0, row)
        link("Supplier", "Product", 1, row)
    for row in t["orders"]:
        link("Customer", "Order", 2, row)
    for row in t["order-details"]:
        link("Order", "Product", 3, row, int(row["quantity"]))
    assert len(edges) == 3139 and len({tuple(e[:3]) for e in edges}) == 3139
    changed = [e[:] for e in edges]
    # Only one question subject per swap. Its partner is never a second trial.
    specs = []
    suppliers = {b: a for a, b, k, q in edges if k == 1}
    lines = defaultdict(list)
    for j, (a, b, k, q) in enumerate(edges):
        if k == 3:
            lines[a].append(j)
    orders = list(lines)
    rng.shuffle(orders)
    singles = [lines[o][0] for o in orders if len(lines[o]) == 1]
    reserved = set()

    def swap(pool, col, kind, n, valid):
        pool = list(pool)
        rng.shuffle(pool)
        for _ in range(n):
            j = pool.pop()
            a, b, _, _ = edges[j]
            z = next(z for z in pool if valid(edges[j], edges[z]))
            pool.remove(z)
            changed[j][col], changed[z][col] = edges[z][col], edges[j][col]
            specs.append((kind, edges[j][1 - col], None))
            reserved.update((edges[j][1 - col], edges[z][1 - col]))

    distinct = lambda x, y: x[1] != y[1] and suppliers[x[1]] != suppliers[y[1]]
    swap(singles, 1, "order-product", 16, distinct)
    swap(
        [j for j in singles if edges[j][0] not in reserved],
        1,
        "order-supplier",
        12,
        distinct,
    )
    fixed_products = {b for a, b, k, q in edges if k == 3 and a in reserved}
    swap(
        [j for j, e in enumerate(edges) if e[2] == 1 and e[1] not in fixed_products],
        0,
        "product-supplier",
        8,
        lambda x, y: x[0] != y[0],
    )
    swap(
        [j for j, e in enumerate(edges) if e[2] == 2 and e[1] not in reserved],
        0,
        "order-customer",
        16,
        lambda x, y: x[0] != y[0],
    )
    # Swap entire product baskets between orders of the same size.
    baskets = [o for o in orders if len(lines[o]) == 2 and o not in reserved]
    for _ in range(8):
        x = baskets.pop()
        y = next(
            y
            for y in baskets
            if {edges[j][1] for j in lines[x]}.isdisjoint(edges[j][1] for j in lines[y])
        )
        baskets.remove(y)
        for a, b in [(x, y), (y, x)]:
            for j in lines[a]:
                changed[j][0] = b
        reserved.update((x, y))
        specs.append(("basket", x, None))
    # Change quantities only for these two-line orders. Connectivity stays fixed.
    total = lambda x: sum(edges[j][3] for j in lines[x])
    for _ in range(8):
        x = baskets.pop()
        y = next(y for y in baskets if total(x) != total(y))
        baskets.remove(y)
        for a, b in zip(lines[x], lines[y]):
            changed[a][3], changed[b][3] = edges[b][3], edges[a][3]
        reserved.update((x, y))
        specs.append(("units", x, None))
    for o in [o for o in orders if o not in reserved][:12]:
        specs.append(("unchanged", o, None))
    return [
        graph(original, edges),
        graph(blind, edges),
        graph(blind, changed),
    ], questions([original, blind, blind], [edges, edges, changed], specs)


def graph(nodes, edges):
    # Canonical edges remain directed. Inverse arcs are for message passing only.
    arcs = []
    adj = defaultdict(list)
    for a, b, k, q in edges:
        for u, v, r in ((a, b, k), (b, a, k + 4)):
            arcs.append([u, v, r])
            adj[u].append((r, v, q))
    # Two customers have no orders.
    for u in range(len(nodes)):
        if not adj[u]:
            arcs.append([u, u, 8])
    texts = []
    for u, n in enumerate(nodes):
        doc = f"{n['type']}: {n['name']}."
        for r, v, q in sorted(
            adj[u], key=lambda e: ({5: 0, 6: 0, 3: 1}.get(e[0], 2), e[1])
        )[:8]:
            doc += f"\n{n['name']} {WORDS[r]} {nodes[v]['name']}" + (
                f" (quantity {q})" if q else ""
            )
        texts.append(doc + "\nConcept:")
    return dict(
        nodes=nodes,
        edges=sorted(arcs),
        facts=edges,
        relations=WORDS + ["self"],
        typed=texts,
    )


SQL = {
    "order-product": "select b from e where k=3 and a=?",
    "basket": "select b from e where k=3 and a=?",
    "units": "select sum(q) from e where k=3 and a=?",
    "order-customer": "select a from e where k=2 and b=?",
    "unchanged": "select a from e where k=2 and b=?",
    "order-supplier": "select s.a from e l join e s on l.b=s.b where l.k=3 and s.k=1 and l.a=?",
    "product-supplier": "select a from e where k=1 and b=?",
}
TEMPLATES = {
    "order-product": "Which product is on order {}?",
    "basket": "Which two products are on order {}?",
    "units": "How many total units were purchased on order {}?",
    "order-customer": "Which customer placed order {}?",
    "unchanged": "Which customer placed order {}?",
    "order-supplier": "Which supplier supplies the product on order {}?",
    "product-supplier": "Which supplier supplies product {}?",
}


def lookup(nodes, edges, specs):
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("create table e(a int,b int,k int,q int)")
        db.executemany("insert into e values(?,?,?,?)", edges)
        data = []
        name = lambda i: nodes[i]["name"]
        for kind, u, _ in specs:
            keys = [x[0] for x in db.execute(SQL[kind], (u,))]
            assert len(keys) == (2 if kind == "basket" else 1)
            ans = (
                str(keys[0]) if kind == "units" else " | ".join(sorted(map(name, keys)))
            )
            facts = []
            for a, b, k, q in edges:
                if (
                    (kind in ("unchanged", "order-customer") and k == 2 and b == u)
                    or (kind == "product-supplier" and k == 1 and b == u)
                    or (
                        kind in ("units", "basket", "order-product", "order-supplier")
                        and k == 3
                        and a == u
                    )
                ):
                    facts.append(
                        f"{name(a)} {WORDS[k]} {name(b)}"
                        + (f" (quantity {q})" if q else "")
                    )
                    if kind == "order-supplier":
                        facts.extend(
                            f"{name(s)} supplies {name(b)}"
                            for s, p, k2, _ in edges
                            if k2 == 1 and p == b
                        )
            data.append((ans, "\n".join(facts)))
        return data


def questions(banks, versions, specs):
    answers = [lookup(n, e, specs) for n, e in zip(banks, versions)]
    rng = random.Random(SEED + 1)
    bits = {}
    for k in SQL:
        n = sum(t == k for t, _, _ in specs)
        bits[k] = [0, 1] * (n // 2)
        rng.shuffle(bits[k])
    out = []
    for j, (kind, u, _) in enumerate(specs):
        side = bits[kind].pop()
        assert (answers[1][j][0] == answers[2][j][0]) == (kind == "unchanged")
        for fmt in ["choice", "recall"]:
            cases = []
            for v, nodes in enumerate(banks):
                truth, facts = answers[v][j]
                prompt = TEMPLATES[kind].format(nodes[u]["name"])
                if fmt == "choice":
                    if not v or kind == "unchanged":
                        options = sorted(
                            {
                                a
                                for (a, _), (t, _, _) in zip(answers[v], specs)
                                if t == kind and a != truth
                            }
                        )
                        distractor = options[j % len(options)]
                        opts = [truth, distractor]
                    else:
                        opts = [answers[1][j][0], answers[2][j][0]]
                    if side:
                        opts.reverse()
                    prompt += f"\nA) {opts[0]}\nB) {opts[1]}\nReturn only A or B."
                    gold = "AB"[opts.index(truth)]
                else:
                    prompt += " Return only " + (
                        "the number."
                        if kind == "units"
                        else "the two exact product names or codes separated by |."
                        if kind == "basket"
                        else "the exact name or code."
                    )
                    gold = truth
                cases.append(
                    dict(prompt=prompt, gold=gold, truth=truth, evidence=facts)
                )
            assert cases[1]["prompt"] == cases[2]["prompt"]
            out.append(dict(id=len(out), pair=j, kind=kind, format=fmt, cases=cases))
    return out
