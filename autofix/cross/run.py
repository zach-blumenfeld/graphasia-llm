import fcntl
import os
import sys
import time
from pathlib import Path

from autofix import bench
from autofix import runner as base
from autofix.runner import digest, read, save

ROOT = Path(os.getenv("CROSS_RUN", "runs/autofix-cross"))
LABELS = {"A": "baseline", "B": "token attention", "C": "token + graph"}
ALPHA = float(os.getenv("CROSS_ALPHA", "0.1"))
MIX = 0.5


def check():
    import torch
    import transformers

    if not 0 < ALPHA <= 1:
        raise ValueError("Choose 0 < CROSS_ALPHA <= 1")
    files = [
        *Path("autofix/cross").glob("*.py"),
        Path("autofix/runner.py"),
        Path("autofix/bench.py"),
        Path("autofix/evaluation.json"),
        Path("autofix/local/graph.json"),
        Path("autofix/local/autofix.sqlite"),
        Path("autofix/nine/review.py"),
        Path("northwind/runner.py"),
    ]
    meta = {
        "model": base.MODEL,
        "revision": base.REV,
        "alpha": ALPHA,
        "mix": MIX,
        "layer": 24,
        "workers": int(os.getenv("WORKERS", "2")),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "sqlite": base.sqlite3.sqlite_version,
        "hashes": {str(p): digest(p) for p in files},
    }
    path = ROOT / "manifest.json"
    if path.exists() and read(path) != meta:
        raise ValueError("Run changed. Set CROSS_RUN to another folder.")
    if not path.exists() and list(ROOT.glob("Q*-?.json")):
        raise ValueError("Missing manifest")
    return meta


def infer(model, tok, bank, q, m, cap=base.CAP):
    import torch

    prompt = base.prompt({"schema": ""}, q["question"], "A")
    msg = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        enable_thinking=False,
        tokenize=False,
        add_generation_prompt=True,
    )
    data = tok([msg], add_special_tokens=False, return_tensors="pt").to(model.device)
    nt = data.input_ids.shape[1]
    stats = []
    handle = None if m == "A" else bank.attach(ALPHA, MIX if m == "C" else 0.0, stats)
    try:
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
    finally:
        if handle:
            handle.remove()
    seq = out.sequences[0, nt:].tolist()
    cache = out.past_key_values.get_seq_length()
    if cache != nt + len(seq) - 1:
        raise RuntimeError("Unexpected language cache length")
    ratio = 0.0
    if m != "A":
        if len(stats) != len(seq):
            raise RuntimeError("Missing cross-attention calls")
        norms = torch.stack(stats)
        ratio = (norms[:, 0] / norms[:, 1].clamp_min(1e-9)).mean().item()
        if not 0 < ratio < float("inf"):
            raise RuntimeError("No finite cross-attention signal")
    eos = model.generation_config.eos_token_id
    stop = seq[-1] in ([eos] if isinstance(eos, int) else eos)
    text = tok.decode(seq[:-1] if stop else seq, skip_special_tokens=True).strip()
    sql = base.clean(text)
    return dict(
        id=q["id"],
        mode=m,
        prompt=prompt,
        input_tokens=nt,
        output_tokens=len(seq),
        cache_length=cache,
        graph_tokens=0 if m == "A" else int(bank.valid.sum()),
        relative_delta=ratio,
        seconds=elapsed,
        capped=not stop,
        text=text,
        sql=sql,
        **base.score(q["id"], sql),
    )


def pending(rank, count):
    for i, q in enumerate(bench.cases()):
        if i % count != rank:
            continue
        for j in range(3):
            m = "ABC"[(i + j) % 3]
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
        from .attention import Memory

        bank = Memory.encode(model, tok, layer, read(bench.HOME / "graph.json"))
        for q, m, path in pending(rank, count):
            row = infer(model, tok, bank, q, m)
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
            "AutoFix cross-attention. Remaining generations:",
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
