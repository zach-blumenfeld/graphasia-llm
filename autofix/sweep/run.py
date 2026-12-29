import fcntl
import os
import sys
import time
from pathlib import Path

from autofix import bench
from autofix import runner as base
from autofix.runner import digest, read, save

ROOT = Path(os.getenv("SWEEP_RUN", "runs/autofix-sweep"))
DEPTH = {
    "single": [24],
    "early": [4, 8, 12],
    "middle": [14, 18, 22],
    "late": [24, 28, 32],
    "distributed": [4, 10, 16, 22, 28, 34],
}
RHOS = [0.025, 0.05, 0.10, 0.20]
LABELS = {
    "A": "baseline",
    "B": "compressed",
    "C": "compressed+graph",
    "D": "token",
    "E": "token+graph",
}


def settings():
    yield ("A", "none", 0.0)
    for depth in DEPTH:
        for rho in RHOS:
            for m in "BCDE":
                yield (m, depth, rho)


def path(key, setting):
    m, d, r = setting
    return ROOT / f"{key}-{m}-{d}-{r:.3f}.json"


def pending(rank, count):
    qs = [q for i, q in enumerate(bench.cases()) if i % count == rank]
    for setting in settings():
        m, d, rho = setting
        for q in qs:
            p = path(q["id"], setting)
            if not p.exists():
                yield q, m, d, rho, p


def check():
    import torch
    import transformers

    files = [
        *Path("autofix/sweep").glob("*.py"),
        *[
            Path(s)
            for s in [
                "steering.py",
                "autofix/runner.py",
                "autofix/bench.py",
                "autofix/evaluation.json",
                "autofix/local/graph.json",
                "autofix/local/autofix.sqlite",
                "autofix/nine/review.py",
                "autofix/cross/attention.py",
                "northwind/runner.py",
            ]
        ],
    ]
    meta = {
        "model": base.MODEL,
        "revision": base.REV,
        "depth": DEPTH,
        "rho": RHOS,
        "workers": int(os.getenv("WORKERS", "2")),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "sqlite": base.sqlite3.sqlite_version,
        "hashes": {str(p): digest(p) for p in files},
    }
    p = ROOT / "manifest.json"
    if p.exists() and read(p) != meta:
        raise ValueError("Changed inputs. Set SWEEP_RUN to a fresh directory.")
    if not p.exists() and list(ROOT.glob("Q*.json")):
        raise ValueError("Missing manifest")
    return meta


def infer(model, tok, banks, graph, q, m, depth, rho, cap=base.CAP):
    import torch

    from autofix.nine.review import metrics

    from .intervention import applied, diagnostic

    blocks = DEPTH[depth] if m != "A" else []
    prompt = base.prompt({"schema": ""}, q["question"], "A")
    msg = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        enable_thinking=False,
        tokenize=False,
        add_generation_prompt=True,
    )
    data = tok([msg], add_special_tokens=False, return_tensors="pt").to(model.device)
    nt = data.input_ids.shape[1]
    with applied(model, banks, m, blocks, rho) as stats:
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        start = time.monotonic()
        out = model.generate(
            **data,
            max_new_tokens=cap,
            use_cache=True,
            do_sample=False,
            num_beams=1,
            temperature=1.0,
            top_p=1.0,
            top_k=50,
            pad_token_id=tok.pad_token_id,
            return_dict_in_generate=True,
        )
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.monotonic() - start
    seq = out.sequences[0, nt:].tolist()
    if out.past_key_values.get_seq_length() != nt + len(seq) - 1:
        raise RuntimeError("Unexpected cache length")
    del out
    measured = {}
    for i, values in stats.items():
        actual = torch.stack(values).mean().item()
        if len(values) != len(seq) or not abs(actual - rho) < 0.005:
            raise RuntimeError(f"Invalid intervention at block {i}: {actual}")
        measured[str(i)] = actual
    eos = model.generation_config.eos_token_id
    stop = seq[-1] in ([eos] if isinstance(eos, int) else eos)
    text = tok.decode(seq[:-1] if stop else seq, skip_special_tokens=True).strip()
    sql = base.clean(text)
    details = diagnostic(
        model, tok, graph, data.input_ids, q["sql"], banks, m, blocks, rho
    )
    valid = [
        {n["name"].split(".")[-1].lower() for n in graph["nodes"] if n["type"] == t}
        for t in ("table", "column")
    ]
    row = dict(
        id=q["id"],
        mode=m,
        depth=depth,
        rho=rho,
        actual_rho=measured,
        prompt=prompt,
        text=text,
        sql=sql,
        capped=not stop,
        input_tokens=nt,
        output_tokens=len(seq),
        seconds=elapsed,
        identifiers=details,
        **base.score(q["id"], sql),
    )
    row.update(metrics(q, row, valid))
    return row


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
    from .intervention import encode

    graph = read(bench.HOME / "graph.json")
    with torch.inference_mode():
        banks = encode(
            model, tok, graph, sorted({i for ids in DEPTH.values() for i in ids})
        )
        for q, m, d, rho, p in pending(rank, count):
            row = infer(model, tok, banks, graph, q, m, d, rho)
            save(p, row)
            print(rank, q["id"], m, d, rho, row["original"], row["variant"], flush=True)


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
                save(
                    ROOT / "clock.json", [time.time(), 1296 - len(list(pending(0, 1)))]
                )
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
            "AutoFix sweep. Remaining generations:",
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
        time.sleep(8)


if __name__ == "__main__":
    main(sys.argv[1])
