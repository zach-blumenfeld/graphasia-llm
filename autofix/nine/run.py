"""Extend a completed six-mode run in a separate directory."""

import fcntl
import os
import sys
import time
from pathlib import Path

from autofix import bench
from autofix import runner as base
from autofix.runner import digest, read, save

SOURCE = base.ROOT / "results.json"
ROOT = Path(os.getenv("AUTOFIX_NINE", "runs/autofix-nine"))
NEW = {"G": "A", "H": "B", "I": "C"}
LABELS = {"G": "none", "H": "none+identity", "I": "none+graph", **base.MODES}
EMPTY = {"schema": ""}


def check():
    import torch
    import transformers

    data = read(SOURCE)
    meta = data["manifest"]
    if data["questions"] != bench.cases() or len(data["rows"]) != 96:
        raise ValueError("Expected the complete original AutoFix results.json")
    for path, h in meta["hashes"].items():
        if digest(Path(path)) != h:
            raise ValueError(f"Original input changed: {path}")
    for k, v in [
        ("model", base.MODEL),
        ("revision", base.REV),
        ("layer", 24),
        ("rho", base.RHO),
        ("torch", str(torch.__version__)),
        ("transformers", transformers.__version__),
        ("sqlite", base.sqlite3.sqlite_version),
    ]:
        if meta[k] != v:
            raise ValueError(f"Changed {k}")
    graph = read(bench.HOME / "graph.json")
    rows = {(r["id"], r["mode"]): r for r in data["rows"]}
    for q in bench.cases():
        for m in base.MODES:
            r = rows[q["id"], m]
            if r["prompt"] != base.prompt(graph, q["question"], m) or r["correct"] != (
                r["original"] == r["variant"] == "pass"
            ):
                raise ValueError("Invalid source row")
    if ROOT.resolve() == SOURCE.parent.resolve():
        raise ValueError("Choose a separate output folder")
    manifest = {
        **meta,
        "source_sha256": digest(SOURCE),
        "extension": {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
    }
    p = ROOT / "manifest.json"
    if p.exists() and read(p) != manifest:
        raise ValueError("Changed run. Set AUTOFIX_NINE to a fresh path.")
    if not p.exists() and list(ROOT.glob("Q*-?.json")):
        raise ValueError("Missing manifest")
    return manifest


def pending(rank, count):
    for i, q in enumerate(bench.cases()):
        if i % count != rank:
            continue
        for j in range(3):
            m = "GHI"[(i + j) % 3]
            path = ROOT / f"{q['id']}-{m}.json"
            if not path.exists():
                yield q, m, path


def worker(rank, count):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.cuda.set_device(rank)
    model = AutoModelForCausalLM.from_pretrained(
        base.MODEL,
        revision=base.REV,
        torch_dtype=torch.bfloat16,
        device_map={"": f"cuda:{rank}"},
    ).eval()
    tok = AutoTokenizer.from_pretrained(base.MODEL, revision=base.REV)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    layer = model.model.layers[23]
    with torch.inference_mode():
        bank = base.setup_bank(model, tok, layer, read(bench.HOME / "graph.json"))
        for q, m, path in pending(rank, count):
            row = base.infer(model, tok, layer, bank, EMPTY, q, NEW[m])
            row["mode"] = m
            save(path, row)
            print(rank, q["id"], m, row["original"], row["variant"], flush=True)


def pilot():
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = ROOT / "status.json"
        try:
            save(status, "checking")
            import torch

            from .review import report

            meta = check()
            save(ROOT / "manifest.json", meta)
            count = meta["workers"]
            if list(pending(0, 1)):
                if not 1 <= count <= torch.cuda.device_count():
                    raise RuntimeError("Check GPU availability")
                save(status, "running")
                torch.multiprocessing.spawn(worker, args=(count,), nprocs=count)
            check()
            report()
            save(status, "done")
        except BaseException:
            save(status, "failed")
            raise


def main(action):
    if action == "pilot":
        return pilot()
    from .review import display, report

    if action == "check":
        check()
        print(
            "96 saved responses verified. Remaining generations:",
            len(list(pending(0, 1))),
        )
        return
    if action == "report":
        check()
        return report()
    while True:
        p = ROOT / "status.json"
        state = read(p) if p.exists() else "waiting"
        print(
            ("\033[2J\033[H" if action == "watch" else "")
            + state
            + "\n"
            + display()[0],
            flush=True,
        )
        if action != "watch" or state in ("done", "failed"):
            break
        time.sleep(3)


if __name__ == "__main__":
    main(sys.argv[1])
