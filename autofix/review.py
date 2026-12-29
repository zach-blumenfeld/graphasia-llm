import html
from statistics import mean, median

from .bench import cases
from .runner import MODES, read, save


def collect(root):
    rows = {}
    for q in cases():
        for m in MODES:
            p = root / f"{q['id']}-{m}.json"
            if p.exists():
                r = read(p)
                assert (r["id"], r["mode"]) == (q["id"], m)
                rows[q["id"], m] = r
    return rows


def display(root):
    rows = collect(root)
    keys = [q["id"] for q in cases() if all((q["id"], m) in rows for m in MODES)]
    lines = [
        f"AutoFix {len(rows)}/{6 * len(cases())} generated | {len(keys)} matched questions",
        "mode                both-correct  original  variant   executable  capped  input-tokens  output-tokens  median-sec",
    ]
    if not keys:
        return "\n".join(lines)
    for m, label in MODES.items():
        rs = [rows[k, m] for k in keys]
        counts = [
            sum(r["correct"] for r in rs),
            *[sum(r[t] == "pass" for r in rs) for t in ("original", "variant")],
            sum(
                all(not r[t].startswith("error:") for t in ["original", "variant"])
                for r in rs
            ),
            sum(r["capped"] for r in rs),
        ]
        lines.append(
            f"{m} {label:16} {counts[0]:4}/{len(keys):<3} {counts[1]:9} {counts[2]:8} {counts[3]:12} {counts[4]:7} {mean(r['input_tokens'] for r in rs):13.1f} {mean(r['output_tokens'] for r in rs):14.1f} {median(r['seconds'] for r in rs):11.2f}"
        )
    lines.append("Paired wins / losses on both databases, remaining questions tied")
    for x, y in ["CA", "CB", "CD", "FD", "FE", "DA"]:
        d = [int(rows[k, x]["correct"]) - int(rows[k, y]["correct"]) for k in keys]
        lines.append(
            f"{x} vs {y}   {d.count(1)} / {d.count(-1)}   {100 * mean(d):+.1f} percentage points"
        )
    return "\n".join(lines)


def report(root):
    from .bench import HERE
    from .runner import digest

    if read(root / "manifest.json")["hashes"]["autofix/evaluation.json"] != digest(
        HERE / "evaluation.json"
    ):
        raise RuntimeError("Evaluation changed since run")
    rows = collect(root)
    if len(rows) != 6 * len(cases()):
        raise RuntimeError("Incomplete run")
    summary = display(root)
    print(summary)
    save(
        root / "results.json",
        {
            "manifest": read(root / "manifest.json"),
            "questions": cases(),
            "rows": list(rows.values()),
            "summary": summary,
        },
    )
    esc = html.escape
    page = [
        '<!doctype html><meta charset="utf-8"><title>AutoFix SQL</title><style>body{font:16px system-ui;margin:3%;color:#192b42}article{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:12px}section{background:#fff4ed;padding:12px;overflow:auto}.ok{background:#e6f8f0}section pre,details pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>GraphSteer · AutoFix</h1><pre>'
        + esc(summary)
        + "</pre><p>Counts use matched questions. Green means correct on both instances. Tokens are means. Latency includes prompt processing and generation, excluding grading and model setup.</p>"
    ]
    for q in cases():
        page.append(
            f"<h2>{q['id']} · {esc(q['question'])}</h2><details><summary>Reference SQL</summary><pre>{esc(q['sql'])}</pre></details><article>"
        )
        for m, label in MODES.items():
            r = rows[q["id"], m]
            page.append(
                f"""<section class="{"ok" if r["correct"] else ""}"><b>{m} · {label}</b><p>Original {esc(r["original"])} · Variant {esc(r["variant"])}</p><pre>{esc(r["text"])}</pre>{r["input_tokens"]} in · {r["output_tokens"]} out · {r["seconds"]:.2f}s {"· capped" if r["capped"] else ""}<details><summary>Prompt</summary><pre>{esc(r["prompt"])}</pre></details></section>"""
            )
        page.append("</article>")
    (root / "report.html").write_text("\n".join(page))
