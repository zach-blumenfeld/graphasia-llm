import html
import json
import unicodedata
from statistics import mean

from .dataset import MODES

LABELS = dict(
    zip(
        MODES,
        [
            "Baseline",
            "Identity",
            "Graph",
            "Text + graph",
            "Relation heads",
            "Given records",
        ],
    )
)


def collect(root):
    return [
        r for p in sorted(root.glob("block-*.json")) for r in json.loads(p.read_text())
    ]


def normalized(text):
    return sorted(
        " ".join(part.split())
        for part in unicodedata.normalize("NFC", text)
        .strip()
        .casefold()
        .rstrip(".")
        .split("|")
    )


def score(text, gold):
    return int(normalized(text) == normalized(gold))


def stats(items, rows):
    idx = {(r["id"], r["mode"], r["version"]): r for r in rows}
    if len(idx) != len(rows):
        raise ValueError("Duplicate response")
    complete = [
        q for q in items if all((q["id"], m, v) in idx for m in MODES for v in range(3))
    ]
    out = []
    for fmt in ["choice", "recall"]:
        qs = [q for q in complete if q["format"] == fmt]
        for kind in ["overall", *sorted({q["kind"] for q in qs})]:
            for mode in MODES:
                data = [
                    (q, [idx[q["id"], mode, v] for v in range(3)])
                    for q in qs
                    if kind == "overall" or kind == q["kind"]
                ]
                changed = [rs for q, rs in data if q["kind"] != "unchanged"]
                same = [rs for q, rs in data if q["kind"] == "unchanged"]

                def flip(rs):
                    return normalized(rs[1]["text"]) != normalized(rs[2]["text"])

                def avg(values):
                    return mean(values) if values else None

                out.append(
                    dict(
                        format=fmt,
                        kind=kind,
                        mode=mode,
                        n=len(data),
                        changed=len(changed),
                        stable=len(same),
                        original=avg([rs[0]["correct"] for _, rs in data]),
                        blind=avg([rs[1]["correct"] for _, rs in data]),
                        swap=avg([rs[2]["correct"] for _, rs in data]),
                        both=avg(
                            [rs[1]["correct"] * rs[2]["correct"] for rs in changed]
                        ),
                        flipped=avg([flip(rs) for rs in changed]),
                        drift=avg([flip(rs) for rs in same]),
                        cap=avg([r["capped"] for _, rs in data for r in rs]),
                    )
                )
    return out


def display(items, rows):
    lines = [
        f"GraphSteer · Northwind    {len(rows)}/{len(items) * 18} responses",
        "Only matched questions shown. Both = correct before AND after an answer change.",
        "Drift = answer changed on unchanged controls. F receives the source records.",
    ]
    for s in stats(items, rows):
        if s["kind"] != "overall":
            continue
        if s["mode"] == "A":
            lines.extend(
                [
                    f"\n{s['format'].upper()}   {s['changed']} changed + {s['stable']} stable",
                    "Mode                   Original   Blind    Swap    Both    Flip   Drift     Cap",
                ]
            )
        lines.append(
            f"{s['mode']} {LABELS[s['mode']]:<21}"
            + "".join(
                f"{s[k]:8.1%}" if s[k] is not None else "       —"
                for k in (
                    "original",
                    "blind",
                    "swap",
                    "both",
                    "flipped",
                    "drift",
                    "cap",
                )
            )
        )
    return "\n".join(lines)


def report(root, items, rows):
    idx = {(r["id"], r["mode"], r["version"]): r for r in rows}
    if len(rows) != len(items) * 18:
        raise ValueError("Incomplete run")
    summary = stats(items, rows)
    body = [
        """<!doctype html><meta charset=utf-8><title>GraphSteer • Northwind</title><style>
 body{font:16px/1.5 system-ui;margin:3% auto;width:94%;max-width:1250px;color:#163642}pre{background:#edf4f4;padding:18px;overflow:auto}
 td,th{padding:10px;vertical-align:top;border-bottom:1px solid #cbd9da;white-space:pre-wrap;overflow-wrap:anywhere}table{table-layout:fixed;width:100%;text-align:left;border-collapse:collapse}
 details{padding:12px 0;border-top:1px solid #bfd2d2}summary{cursor:pointer;font-weight:600}.ok{background:#e0f5ea}.bad{background:#fff0e4}select{padding:8px}header{position:sticky;top:0;background:white;padding:10px 0}</style>
 <h1>GraphSteer / Northwind</h1><p>Read the <b>Both</b> column first. Did the model give the right answer twice when the underlying fact changed? Check stable controls for unrelated changes. A and B should stay fixed across the two hidden versions. F has the relevant records in its prompt.</p>
 <p>Choice supplies two candidates. Recall supplies neither. A change in wording alone can count as a flip. Exact scoring ignores case, spacing, a trailing period and basket order. Original uses public names and different distractors. Its scores provide context only.</p>""",
        "<pre>" + html.escape(display(items, rows)) + "</pre>",
    ]
    if any(s["mode"] in "AB" and (s["flipped"] or s["drift"]) for s in summary):
        body.append(
            "<h2>Control changed. Investigate numerical noise or leakage before interpreting results.</h2>"
        )
    body.append(
        '<header>Task <select id="task"><option value="">All tasks</option>'
        + "".join(f"<option>{k}</option>" for k in sorted({q["kind"] for q in items}))
        + '</select> Format <select id="fmt"><option value="">Both formats</option><option>choice</option><option>recall</option></select></header>'
    )
    for q in items:
        esc = html.escape
        cases = q["cases"]
        body.append(
            f"""<details data-kind="{q["kind"]}" data-fmt="{q["format"]}"><summary>{q["id"] + 1} · {q["format"]} · {q["kind"]} · {esc(cases[1]["prompt"].splitlines()[0])}</summary><table><tr><th>Mode</th><th>Original</th><th>Blind</th><th>Swap</th></tr>"""
        )
        for field in ["prompt", "evidence", "gold", "truth"]:
            body.append(
                "<tr><th>"
                + field
                + "</th>"
                + "".join("<td>" + esc(c[field]) + "</td>" for c in cases)
                + "</tr>"
            )
        for m in MODES:
            body.append(f"<tr><th>{m} · {LABELS[m]}</th>")
            for v in range(3):
                r = idx[q["id"], m, v]
                body.append(
                    f"""<td class="{"ok" if r["correct"] else "bad"}">{"✓" if r["correct"] else "×"} {esc(r["text"])} {"[cap]" if r["capped"] else ""}</td>"""
                )
            body.append("</tr>")
        body.append("</table></details>")
    body.append(
        """<script>const t=document.querySelector('#task'),f=document.querySelector('#fmt');t.onchange=f.onchange=()=>document.querySelectorAll('details').forEach(d=>d.hidden=!!((t.value&&t.value!==d.dataset.kind)||(f.value&&f.value!==d.dataset.fmt)))</script>"""
    )
    for key, obj in [("rows", rows), ("summary", summary), ("questions", items)]:
        (root / (key + ".json")).write_text(json.dumps(obj, ensure_ascii=False))
    (root / "report.html").write_text("".join(body))
