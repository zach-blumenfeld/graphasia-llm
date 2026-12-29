import html
from functools import lru_cache
from statistics import mean, median

from sqlglot import exp, parse_one
from sqlglot.errors import SqlglotError

from .run import EMPTY, LABELS, NEW, ROOT, SOURCE, base, bench, read, save


@lru_cache(maxsize=512)
def names(sql):
    try:
        tree = parse_one(sql, read="sqlite")
        if not isinstance(tree, exp.Query):
            return None
        ctes = {c.alias.lower() for c in tree.find_all(exp.CTE)}
        tables = {t.name.lower() for t in tree.find_all(exp.Table)} - ctes
        cols = {c.name.lower() for c in tree.find_all(exp.Column) if c.name != "*"}
        for j in tree.find_all(exp.Join):
            cols.update(i.name.lower() for i in j.args.get("using") or [])
        return tables, cols
    except (SqlglotError, RecursionError, ValueError):
        return None


def metrics(q, r, valid):
    gold = names(q["sql"])
    pred = names(r["sql"])
    tables, cols = pred or (set(), set())

    def recall(found, ref):
        return len(found & ref) / len(ref) if ref else None

    return {
        "table_recall": recall(tables, gold[0]),
        "column_recall": recall(cols, gold[1]),
        "name_precision": (len(tables & valid[0]) + len(cols & valid[1]))
        / max(1, len(tables) + len(cols)),
        "parsed": pred is not None,
        "tables": sorted(tables),
        "columns": sorted(cols),
    }


def display():
    data = read(SOURCE)
    qs = data["questions"]
    rows = {(r["id"], r["mode"]): r for r in data["rows"]}
    graph = read(bench.HOME / "graph.json")
    valid = [
        {n["name"].split(".")[-1].lower() for n in graph["nodes"] if n["type"] == t}
        for t in ["table", "column"]
    ]
    for q in qs:
        for m in NEW:
            p = ROOT / f"{q['id']}-{m}.json"
            if not p.exists():
                continue
            r = read(p)
            if (r["id"], r["mode"], r["prompt"]) != (
                q["id"],
                m,
                base.prompt(EMPTY, q["question"], NEW[m]),
            ):
                raise ValueError(p)
            rows[q["id"], m] = r
    keys = [q["id"] for q in qs if all((q["id"], m) in rows for m in LABELS)]
    lines = [
        f"AutoFix · {len(rows) - 96}/48 new + 96 reused | {len(keys)}/16 matched questions",
        "mode               both-correct  table-recall  column-recall  name-precision  parsed  sql-errors  oversized  capped  input-tokens  output-tokens  median-sec",
    ]
    if not keys:
        return "\n".join(lines), rows
    for q in qs:
        if q["id"] in keys:
            for m in LABELS:
                r = rows[q["id"], m]
                r.update(metrics(q, r, valid))
    for m, label in LABELS.items():
        rs = [rows[k, m] for k in keys]

        def avg(key, rs=rs):
            vs = [r[key] for r in rs if r[key] is not None]
            return f"{mean(vs):.1%}" if vs else "—"

        large = sum(
            any("result too large" in r[t] for t in ("original", "variant")) for r in rs
        )
        errors = sum(
            any(
                r[t].startswith("error:") and "result too large" not in r[t]
                for t in ("original", "variant")
            )
            for r in rs
        )
        lines.append(
            f"{m} {label:16} {sum(r['correct'] for r in rs):4}/{len(keys):<3} {avg('table_recall'):13} {avg('column_recall'):14} {avg('name_precision'):15} {sum(r['parsed'] for r in rs):5} {errors:11} {large:10} {sum(r['capped'] for r in rs):7} {mean(r['input_tokens'] for r in rs):13.1f} {mean(r['output_tokens'] for r in rs):14.1f} {median(r['seconds'] for r in rs):11.2f}"
        )
    lines.append("Paired wins / losses on both databases")
    for x, y in ["HG", "IG", "IH", "IA", "ID", "IC", "CB", "FD", "FE"]:
        diffs = [int(rows[k, x]["correct"]) - int(rows[k, y]["correct"]) for k in keys]
        lines.append(
            f"{x} vs {y}   {diffs.count(1)} / {diffs.count(-1)}   {100 * mean(diffs):+.2f} percentage points"
        )
    return "\n".join(lines), rows


def report():
    summary, rows = display()
    if len(rows) != 144:
        raise RuntimeError("Incomplete run")
    print(summary)
    qs = bench.cases()
    save(
        ROOT / "results.json",
        {
            "manifest": read(ROOT / "manifest.json"),
            "questions": qs,
            "rows": list(rows.values()),
            "summary": summary,
        },
    )
    e = html.escape
    page = [
        "<!doctype html><meta charset=utf-8><title>AutoFix · nine modes</title><style>body{margin:3%;font:16px system-ui;color:#193749}article{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}section{background:#fff2eb;padding:14px}.pass{background:#def7ef}article pre,details pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>AutoFix · nine modes</h1><pre>"
        + e(summary)
        + "</pre><p>Rows show no metadata, schema, then schema plus notes. Columns show no steering, identity, then graph. Green means both databases passed. Recall compares distinct names with reference SQL. Name precision checks schema membership, not joins.</p>"
    ]
    for q in qs:
        page.append(
            f"<h2>{q['id']} · {e(q['question'])}</h2><details><summary>Reference SQL</summary><pre>{e(q['sql'])}</pre></details><article>"
        )
        for m, label in LABELS.items():
            r = rows[q["id"], m]
            page.append(
                f"""<section class="{"pass" if r["correct"] else ""}"><strong>{m} · {label}</strong><p>{e(r["original"])} / {e(r["variant"])}</p><pre>{e(r["text"])}</pre>{r["input_tokens"]} in · {r["output_tokens"]} out · {r["seconds"]:.2f}s<details><summary>Prompt</summary><pre>{e(r["prompt"])}</pre></details></section>"""
            )
        page.append("</article>")
    (ROOT / "report.html").write_text("\n".join(page))
