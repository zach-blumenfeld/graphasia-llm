"""Offline first-look results by task, mode and steering strength."""

import math
import sys
import time
from html import escape
from pathlib import Path
from statistics import mean, median

from pilot import LEVELS, ROOT, TASKS, read, save


def collect():
    return [r for f in sorted(ROOT.glob("block-*.json")) for r in read(f)]


def grade(rows, embed=None):
    from live.detectors import detectors
    from live.vectors import encoder
    from live.worker import REVISIONS

    items = read(Path("data/inputs.json"))
    expected = {
        (i["id"], m, l)
        for i in items
        for m in "ABCDE"
        for l in ([0] if m == "A" else LEVELS)
    }
    if len(rows) != 340 or {(r["id"], r["mode"], r["rho"]) for r in rows} != expected:
        raise ValueError("Incomplete or duplicated pilot")
    if embed is None:
        name = "sentence-transformers/all-MiniLM-L6-v2"
        embed, _ = encoder(name, REVISIONS[name])
    for i, item in enumerate(items):
        if item["task"] == "relationship":
            continue
        subset = [r for r in rows if r["id"] == item["id"] and r["words"]]
        texts = list(dict.fromkeys(r["text"] for r in subset))
        if not texts:
            continue
        print("Scoring", i + 1, item["id"], flush=True)
        hits = detectors(texts)
        if "abstract" in item:
            v = embed([item["source"], item["abstract"]] + texts)
            sims = dict(zip(texts, (v[2:] @ v[:2].T).tolist()))
        for r in subset:
            text = r["text"]
            if "abstract" in item:
                r["source_cosine"], r["abstract_cosine"] = sims[text]
            r["slopless"] = 1000 * len(hits[text]["less_hits"]) / r["words"]
            r["slop_guard"] = hits[text]["guard"]
            r["sloptrim"] = hits[text]["trim"]
    return rows


def summary(rows):
    out = []
    for task in TASKS:
        group = [r for r in rows if r["task"] == task]
        for mode in "ABCDE":
            for rho in [0] if mode == "A" else LEVELS:
                block = [r for r in group if r["mode"] == mode and r["rho"] == rho]
                if not block:
                    continue
                d = dict(task=task, mode=mode, rho=rho, n=len(block))
                keys = dict(
                    correct="relationship-accuracy",
                    register="domain-expression",
                    slopless="anti-slop",
                    rep3="generation-integrity",
                    source_cosine="content-preservation",
                    input_tokens="input-tokens",
                    output_tokens="output-tokens",
                    latency_ms="median-latency-ms",
                    token_limit="token-limit",
                    loop_flag="loop-rate",
                    kl="KL",
                    actual_rho="actual-rho",
                    entropy="concept-entropy",
                    base_nll="base-NLL",
                )
                for k, label in keys.items():
                    vals = [r[k] for r in block if r.get(k) is not None]
                    d[label] = (
                        (median if k == "latency_ms" else mean)(vals) if vals else None
                    )
                lat = sorted(r["latency_ms"] for r in block)
                d["p95-ms"] = lat[math.ceil(0.95 * len(lat)) - 1]
                d["max-ms"] = lat[-1]
                out.append(d)
    return out


def dashboard(rows):
    lines = [
        f"GRAPHSTEER   {len(rows)}/340  | A baseline   B identity   C graph   D text+graph   E relation heads",
        "Provisional until all inputs finish. Slopless and source cosine appear after scoring. Rates are fractions.",
    ]
    data = summary(rows)
    for task in TASKS:
        lines.append(task.upper())
        items = [d for d in data if d["task"] == task]
        if items:
            keys = [
                k
                for k in items[0]
                if k != "task" and any(i[k] is not None for i in items)
            ]
            lines.append(" ".join(k.rjust(max(len(k), 7)) for k in keys))
            for item in items:

                def fmt(v):
                    return (
                        "—"
                        if v is None
                        else f"{v:.4g}"
                        if isinstance(v, float)
                        else str(v)
                    )

                lines.append(" ".join(fmt(item[k]).rjust(max(len(k), 7)) for k in keys))
    return "\n".join(lines)


def export(rows):
    items = read(Path("data/inputs.json"))
    save(ROOT / "rows.json", rows)
    save(ROOT / "summary.json", summary(rows))
    save(ROOT / "inputs.json", items)
    html = (
        """<!doctype html><meta charset=utf-8><title>GraphSteer pilot</title><style>body{font:17px/1.55 system-ui;color:#153440;margin:3%}pre{padding:1em;background:#edf6f5;overflow:auto}summary{cursor:pointer;font-weight:bold}details{border-top:1px solid #acc;padding:1em}article{max-width:85ch;white-space:pre-wrap}b{color:#146f69}h2{margin-top:2em}</style><h1>GraphSteer · Pilot</h1>
 <p>Five inputs per task. Compare B to A, C to B, and D and E to C at the same strength. Each row averages available values except latency percentiles. Relationship accuracy measures agreement with recorded edges. These questions test known links, not clinical correctness.</p>
 <p>Higher specialist vocabulary and source cosine indicate stronger register and similarity. Lower Slopless hits per 1,000 words, repeated trigram fractions, loops and cutoffs are preferable. KL is steered vs frozen on matched prefixes, in nats. Timings exclude reference scoring. Baseline batch size differs.</p><pre>"""
        + escape(dashboard(rows))
        + "</pre>"
    )
    for i in items:
        html += (
            "<details><summary>"
            + escape(i["id"])
            + "</summary><article>"
            + escape(i["prompt"])
            + "</article>"
        )
        if "answer" in i:
            html += "<b>Graph label · " + escape(i["answer"]) + "</b>"
        for r in rows:
            if r["id"] == i["id"]:
                html += (
                    f"<h3>{r['mode']} · ρ {r['rho']}"
                    + (" · CAPPED" if r["token_limit"] else "")
                    + "</h3><article>"
                    + escape(r["text"])
                    + "</article>"
                )
        html += "</details>"
    (ROOT / "report.html").write_text(html)
    code = """import json
from pathlib import Path
from IPython.display import HTML, display
rows=json.loads(Path('rows.json').read_text())
inputs=json.loads(Path('inputs.json').read_text())
display(HTML(Path('report.html').read_text()))"""
    save(
        ROOT / "pilot.ipynb",
        dict(
            nbformat=4,
            nbformat_minor=4,
            metadata={},
            cells=[
                dict(
                    cell_type="code",
                    metadata={},
                    execution_count=None,
                    outputs=[],
                    source=code.splitlines(True),
                )
            ],
        ),
    )


if __name__ == "__main__":
    if sys.argv[1] == "report":
        export(grade(collect()))
    else:
        while True:
            status = (
                read(ROOT / "status.json")
                if (ROOT / "status.json").exists()
                else "waiting"
            )
            rows = read(ROOT / "rows.json") if status == "done" else collect()
            print("\033[2J\033[H" + status, dashboard(rows), flush=True)
            if status in ("done", "failed") or sys.argv[1] == "snapshot":
                break
            time.sleep(5)
