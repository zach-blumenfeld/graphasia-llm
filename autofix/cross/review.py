import html
from statistics import mean, median

from autofix.nine.review import metrics

from .run import LABELS, ROOT, base, bench, read, save


def display():
    g = read(bench.HOME / "graph.json")
    valid = [
        {n["name"].split(".")[-1].lower() for n in g["nodes"] if n["type"] == t}
        for t in ["table", "column"]
    ]
    qs = bench.cases()
    rows = {}
    keys = []
    for q in qs:
        k = q["id"]
        for m in LABELS:
            path = ROOT / f"{k}-{m}.json"
            if not path.exists():
                continue
            row = read(path)
            if (row["id"], row["mode"], row["prompt"]) != (
                k,
                m,
                base.prompt({"schema": ""}, q["question"], "A"),
            ):
                raise ValueError(f"Unexpected row {path}")
            row.update(metrics(q, row, valid))
            rows[k, m] = row
        if all((k, m) in rows for m in LABELS):
            if len({rows[k, m]["input_tokens"] for m in LABELS}) != 1:
                raise ValueError("Input length mismatch")
            keys.append(k)
    lines = [
        f"AutoFix · separate cross-attention · {len(rows)}/48 generated · {len(keys)}/16 matched questions",
        "mode                both-correct  table-recall  column-recall  name-precision  sql-errors  oversized  capped  input-tokens  graph-tokens  output-tokens  median-sec  relative-delta",
    ]
    if keys:
        for m, label in LABELS.items():
            rs = [rows[k, m] for k in keys]

            def avg(key, rs=rs):
                vals = [r[key] for r in rs if r[key] is not None]
                return f"{mean(vals):.1%}" if vals else "—"

            errors = sum(
                any(
                    r[t].startswith("error:") and "too large" not in r[t]
                    for t in ["original", "variant"]
                )
                for r in rs
            )
            oversized = sum(
                any("too large" in r[t] for t in ["original", "variant"]) for r in rs
            )
            lines.append(
                f"{m} {label:16} {sum(r['correct'] for r in rs):4}/{len(keys):<3} {avg('table_recall'):>13} {avg('column_recall'):>14} {avg('name_precision'):>15} {errors:11} {oversized:10} {sum(r['capped'] for r in rs):7} {mean(r['input_tokens'] for r in rs):13.1f} {rs[0]['graph_tokens']:13} {mean(r['output_tokens'] for r in rs):14.1f} {median(r['seconds'] for r in rs):11.2f} {avg('relative_delta'):>15}"
            )
        for x, y in ["BA", "CA", "CB"]:
            delta = [
                int(rows[k, x]["correct"]) - int(rows[k, y]["correct"]) for k in keys
            ]
            lines.append(
                f"{x} vs {y}   {delta.count(1)} wins / {delta.count(-1)} losses   {100 * mean(delta):+.2f} percentage points"
            )
    return "\n".join(lines), rows


def report():
    summary, rows = display()
    if len(rows) != 48:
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
        "<!doctype html><meta charset=utf-8><title>AutoFix cross-attention</title><style>body{font:16px system-ui;color:#203647;margin:3%}article{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}section{padding:14px;background:#fff0e8}.ok{background:#e1f8ed}article pre,details pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>AutoFix · separate token memory</h1><pre>"
        + e(summary)
        + "</pre><p>Green means correct on both databases. Only C propagates attention across edges. Relative delta compares the added signal to the self-attention output at the last position. Latency excludes graph preparation and grading.</p>"
    ]
    for q in qs:
        k = q["id"]
        page.append(
            f"""<h2>{k} · {e(q["question"])}</h2><details><summary>Shared prompt and reference SQL</summary><pre>{e(rows[k, "A"]["prompt"])}\n\n{e(q["sql"])}</pre></details><article>"""
        )
        for m, label in LABELS.items():
            r = rows[k, m]
            page.append(
                f"""<section class="{"ok" if r["correct"] else ""}"><strong>{m} · {label}</strong><p>{e(r["original"])} / {e(r["variant"])}</p><pre>{e(r["text"])}</pre>{r["input_tokens"]} in · {r["output_tokens"]} out · {r["seconds"]:.2f}s</section>"""
            )
        page.append("</article>")
    (ROOT / "report.html").write_text("\n".join(page))
