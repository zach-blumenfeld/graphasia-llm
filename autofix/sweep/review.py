import csv
import gzip
import html
import json
import math
import time
from statistics import mean, median

from .run import ROOT, base, bench, path, read, save, settings


def collect():
    rows = {}
    for q in bench.cases():
        k = q["id"]
        prompt = base.prompt({"schema": ""}, q["question"], "A")
        for s in settings():
            p = path(k, s)
            if not p.exists():
                continue
            r = read(p)
            if (
                (r["mode"], r["depth"], r["rho"]) != s
                or r["id"] != k
                or r["prompt"] != prompt
            ):
                raise ValueError(f"Incorrect row {p}")
            rows[k, s] = r
    return rows


def avg(rows, key):
    vs = [r[key] for r in rows if r[key] is not None]
    return mean(vs) if vs else None


def lp(r):
    return mean(a["logp"] for a in r["identifiers"])


def summaries(rows):
    keys = [q["id"] for q in bench.cases()]
    for s in settings():
        m, d, rho = s
        ctrl = {"A": "A", "B": "A", "C": "B", "D": "A", "E": "D"}[m]
        other = (ctrl, d, rho) if ctrl != "A" else ("A", "none", 0.0)
        pairs = [
            (rows[k, s], rows[k, other])
            for k in keys
            if (k, s) in rows and (k, other) in rows
        ]
        if not pairs:
            continue
        rs = [a for a, _ in pairs]
        for a, b in pairs:
            if a["input_tokens"] != b["input_tokens"] or [
                x["name"] for x in a["identifiers"]
            ] != [x["name"] for x in b["identifiers"]]:
                raise ValueError("Paired input mismatch")
        delta = [int(a["correct"]) - int(b["correct"]) for a, b in pairs]
        errors = sum(
            any(
                r[t].startswith("error:") and "too large" not in r[t]
                for t in ("original", "variant")
            )
            for r in rs
        )
        oversized = sum(
            any("too large" in r[t] for t in ("original", "variant")) for r in rs
        )
        yield {
            "mode": m,
            "depth": d,
            "rho": rho,
            "n": len(rs),
            "correct": sum(r["correct"] for r in rs),
            "control": ctrl,
            "wins": delta.count(1),
            "losses": delta.count(-1),
            "table": avg(rs, "table_recall"),
            "column": avg(rs, "column_recall"),
            "precision": avg(rs, "name_precision"),
            "id_prob": math.exp(mean(lp(a) for a in rs)),
            "id_ratio": math.exp(mean(lp(a) - lp(b) for a, b in pairs)),
            "errors": errors,
            "oversized": oversized,
            "capped": sum(r["capped"] for r in rs),
            "inputs": avg(rs, "input_tokens"),
            "outputs": avg(rs, "output_tokens"),
            "seconds": median(r["seconds"] for r in rs),
            "actual": mean(
                mean(r["actual_rho"].values()) if r["actual_rho"] else 0 for r in rs
            ),
        }


def display():
    rows = collect()
    cells = list(summaries(rows))
    eta = ""
    if (ROOT / "clock.json").exists() and read(ROOT / "status.json") == "running":
        start, n = read(ROOT / "clock.json")
        if len(rows) - n >= 8:
            eta = f" · roughly {(time.time() - start) * (1296 - len(rows)) / (len(rows) - n) / 60:.0f} min left"
    lines = [
        f"AutoFix sweep · {len(rows)}/1296 generated{eta}",
        "A baseline   B compressed   C compressed+graph   D token   E token+graph",
        "Paired wins/losses and identifier probability ratio versus control. Above 1x favors the intervention.",
        "mode depth          rho   both-correct  control  wins losses  table-recall  column-recall  name-precision  identifier-prob  id-ratio  sql-errors  oversized  capped  input-tokens  output-tokens  median-sec  actual-rho",
    ]
    for c in cells:

        def percent(k, c=c):
            return f"{c[k]:.1%}" if c[k] is not None else "—"

        lines.append(
            f"{c['mode']:4} {c['depth']:12} {c['rho']:5.3f}    {c['correct']:3}/{c['n']:<3} {c['control']:8} {c['wins']:4} {c['losses']:6} {percent('table'):>13} {percent('column'):>14} {percent('precision'):>15} {c['id_prob']:16.3g} {c['id_ratio']:8.3f}x {c['errors']:10} {c['oversized']:10} {c['capped']:7} {c['inputs']:13.1f} {c['outputs']:14.1f} {c['seconds']:11.2f} {c['actual']:11.4f}"
        )
    return "\n".join(lines), rows, cells


def report():
    summary, rows, cells = display()
    if len(rows) != 1296 or len(cells) != 81:
        raise RuntimeError("Incomplete sweep")
    print(summary)
    with (ROOT / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)
    qs = bench.cases()
    save(
        ROOT / "results.json",
        {
            "manifest": read(ROOT / "manifest.json"),
            "questions": qs,
            "rows": list(rows.values()),
            "metrics": cells,
        },
    )
    with gzip.open(ROOT / "results.json.gz", "wb") as f:
        f.write((ROOT / "results.json").read_bytes())
    e = html.escape
    data = {
        k: {
            f"{s[0]} {s[1]} {s[2]}": {
                key: r[key] for key in ("text", "original", "variant", "identifiers")
            }
            for (keyid, s), r in rows.items()
            if keyid == k
        }
        for k in [q["id"] for q in qs]
    }
    page = [
        """<!doctype html><meta charset=utf-8><title>AutoFix strength × depth</title><style>body{font:16px system-ui;margin:3%;color:#173747}article{display:grid;grid-template-columns:1fr 1fr;gap:12px}section{min-width:0;background:#eef5f7;padding:14px}section pre,details pre{white-space:pre-wrap;overflow-wrap:anywhere}select{font:inherit;padding:8px}nav{background:white;position:sticky;top:0;padding:10px}</style><h1>AutoFix · strength × depth</h1><p>Identifier probability is the geometric mean of reference identifier probabilities given the preceding reference SQL. This diagnostic runs separately after generation. Accuracy requires matching both databases. Times exclude scoring and graph setup.</p><details open><summary>Paired metrics</summary><pre>"""
        + e(summary)
        + "</pre></details><nav><select></select> versus <select></select></nav>"
    ]
    for q in qs:
        page.append(
            f"""<h3>{q["id"]} · {e(q["question"])}</h3><details><summary>Reference SQL</summary><pre>{e(q["sql"])}</pre></details><article data-key="{q["id"]}"><section></section><section></section></article>"""
        )
    page.append(
        "<script>const data="
        + json.dumps(data).replace("<", r"\u003c")
        + r""";
const selects=Array.from(document.querySelectorAll('select'));
function draw(){document.querySelectorAll('article').forEach(a=>Array.from(a.children).forEach((s,i)=>{
const label=selects[i].value,r=data[a.dataset.key][label];
s.textContent=label+' · '+r.original+' / '+r.variant;
s.style.background=r.original==='pass' && r.variant==='pass'?'#e1f7ec':'#fff0e9';
const pre=document.createElement('pre');pre.textContent=r.text+'\n\nReference identifier probabilities\n'+r.identifiers.map(x=>x.name+'  '+x.probability.toPrecision(3)).join('\n');s.append(pre)
}))}
selects.forEach((s,i)=>{Object.keys(data.Q01).forEach(k=>s.add(new Option(k,k)));s.selectedIndex=i;s.onchange=draw});draw()</script>"""
    )
    (ROOT / "report.html").write_text("\n".join(page))
