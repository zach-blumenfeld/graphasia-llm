"""AutoFix pilot. One process per GPU, one question at a time."""

import fcntl
import json
import os
import re
import resource
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from northwind.runner import MODEL, REV, RHO, digest, generate, read, save

from . import bench

ROOT = Path(os.getenv("AUTOFIX_RUN", "runs/autofix"))
MODES = {
    "A": "schema",
    "B": "identity",
    "C": "graph",
    "D": "text",
    "E": "text+identity",
    "F": "text+graph",
}
HOOK = dict(zip(MODES, "ABCABC"))
CAP = 512


def prompt(graph, question, mode):
    schema = graph["schema"]
    if mode in "DEF":
        schema += "\n" + graph["context"]
    return (
        "Write one read-only SQLite SELECT or WITH query. Output SQL only, no comments or markdown. "
        "Return only requested columns in requested order. PK marks primary key columns.\n"
        + schema
        + "\nQuestion: "
        + question
    )


def clean(text):
    m = re.fullmatch(
        r"```(?:sqlite|sql)?\s*(.*?)\s*```", text.strip(), re.DOTALL | re.IGNORECASE
    )
    return m[1].strip() if m else text.strip()


def judge(key):
    # Only this short-lived process executes model SQL.
    resource.setrlimit(resource.RLIMIT_AS, (384 * 1024**2,) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (4, 4))
    q = next(q for q in bench.cases() if q["id"] == key)
    print(
        json.dumps(bench.grade([bench.db_for(i) for i in [0, 1]], q, sys.stdin.read()))
    )


def score(key, sql):
    try:
        p = subprocess.run(
            [sys.executable, "-m", "autofix.runner", "judge", key],
            check=False,
            text=True,
            input=sql,
            capture_output=True,
            timeout=10,
        )
    except subprocess.TimeoutExpired:
        return {
            "original": "error: timeout",
            "variant": "error: timeout",
            "correct": False,
        }
    if p.returncode in (-9, -24) or "MemoryError" in p.stderr:
        return {
            "original": "error: judge resource limit",
            "variant": "error: judge resource limit",
            "correct": False,
        }
    if p.returncode:
        raise RuntimeError(p.stderr)
    return json.loads(p.stdout)


def setup_bank(model, tok, layer, g):
    from steering import Steering, documents, encode

    tok.padding_side = "right"
    h = encode(model, tok, layer, list(documents(g, False))).to(model.device)
    # Only the base node bank is used. C propagates over graph edges.
    return Steering(g, h, h, h[: len(g["relations"])])


def infer(model, tok, layer, bank, g, q, mode, cap=CAP):
    import torch

    msg = prompt(g, q["question"], mode)
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    start = time.monotonic()
    (row,) = generate(model, tok, layer, bank, HOOK[mode], [msg], cap)
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.monotonic() - start
    actual = None
    if HOOK[mode] != "A":
        if not bank.stats:
            raise RuntimeError("Missing steering hook")
        actual = torch.cat(bank.stats)[:, 0].mean().item()
        if abs(actual - RHO) > 0.005:
            raise RuntimeError(f"Unexpected steering strength {actual}")
    sql = clean(row["text"])
    return dict(
        **row,
        mode=mode,
        id=q["id"],
        prompt=msg,
        sql=sql,
        seconds=seconds,
        actual_rho=actual,
        **score(q["id"], sql),
    )


def worker(rank, count):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.cuda.set_device(rank)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REV, torch_dtype=torch.bfloat16, device_map={"": f"cuda:{rank}"}
    ).eval()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    g = read(bench.HOME / "graph.json")
    layer = model.model.layers[23]
    with torch.inference_mode():
        bank = setup_bank(model, tok, layer, g)
        for i, q in enumerate(bench.cases()):
            if i % count != rank:
                continue
            modes = list(MODES)
            for mode in modes[i % 6 :] + modes[: i % 6]:
                path = ROOT / f"{q['id']}-{mode}.json"
                if path.exists():
                    continue
                result = infer(model, tok, layer, bank, g, q, mode)
                save(path, result)
                print(
                    rank,
                    q["id"],
                    mode,
                    result["original"],
                    result["variant"],
                    flush=True,
                )


def freeze(count):
    import torch
    import transformers

    files = [
        *bench.HERE.glob("*.py"),
        bench.HERE / "evaluation.json",
        bench.HERE / "sources.sha256",
        bench.HOME / "graph.json",
        bench.HOME / "autofix.sqlite",
        Path("steering.py"),
        Path("northwind/runner.py"),
    ]
    obj = {
        "model": MODEL,
        "revision": REV,
        "rho": RHO,
        "layer": 24,
        "workers": count,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "sqlite": sqlite3.sqlite_version,
        "hashes": {
            str(p.resolve().relative_to(bench.HERE.parent)): digest(p) for p in files
        },
    }
    p = ROOT / "manifest.json"
    if p.exists():
        if read(p) != obj:
            raise RuntimeError(
                "Run inputs changed. Choose a fresh AUTOFIX_RUN directory."
            )
    elif list(ROOT.glob("Q*-?.json")):
        raise RuntimeError("Missing manifest")
    else:
        save(p, obj)


def pilot():
    import torch

    ROOT.mkdir(exist_ok=True, parents=True)
    lock = (ROOT / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = ROOT / "status.json"
    try:
        save(status, "checking")
        count = int(os.getenv("WORKERS", "2"))
        if not 1 <= count <= torch.cuda.device_count():
            raise RuntimeError("Check nvidia-smi and WORKERS")
        freeze(count)
        save(status, "running")
        torch.multiprocessing.spawn(worker, args=(count,), nprocs=count)
        freeze(count)
        from .review import report

        report(ROOT)
        save(status, "done")
    except BaseException:
        save(status, "failed")
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "judge":
        judge(sys.argv[2])
    elif action == "pilot":
        pilot()
    else:
        from .review import display, report

        if action == "report":
            report(ROOT)
        else:
            while True:
                p = ROOT / "status.json"
                state = read(p) if p.exists() else "waiting"
                print(
                    ("\033[2J\033[H" if action == "watch" else "")
                    + state
                    + "\n"
                    + display(ROOT),
                    flush=True,
                )
                if action != "watch" or state in ["done", "failed"]:
                    break
                time.sleep(3)
