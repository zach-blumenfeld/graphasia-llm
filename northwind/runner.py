"""Run the Northwind counterfactual study independently of the writing pilot."""

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .dataset import MODES, build
from .review import collect, display, report, score

MODEL = "Qwen/Qwen3-8B"
REV = "b968826d9c46dd6066d109eabc6255188de91218"
RHO = 0.05
BATCH = 8
ROOT = Path(os.getenv("NW_RUN", "runs/northwind"))


def save(p, obj):
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    tmp.replace(p)


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare():
    ROOT.mkdir(exist_ok=True, parents=True)
    graphs, items = build()
    data = dict(graphs=graphs, questions=items)
    manifest = dict(
        model=MODEL,
        revision=REV,
        rho=RHO,
        batch=BATCH,
        block=23,
        files={
            str(p): digest(p)
            for p in [
                Path("steering.py"),
                Path("northwind/sources.sha256"),
                *Path("northwind").glob("*.py"),
            ]
        },
        data=hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest(),
    )
    p = ROOT / "manifest.json"
    if p.exists() and read(p) != manifest:
        raise ValueError("Code or data changed. Use NW_RUN=runs/northwind-2")
    if not p.exists() and list(ROOT.glob("block*")):
        raise ValueError("Missing manifest on existing run")
    save(p, manifest)
    save(ROOT / "dataset.json", data)
    print(
        "Frozen",
        len(graphs[0]["nodes"]),
        "nodes",
        len(graphs[0]["facts"]),
        "edges",
        len(items),
        "prompts x 3 versions x 6 modes",
    )
    return data


def prompt(case, mode):
    return ("Records\n" + case["evidence"] + "\n\n" if mode == "F" else "") + case[
        "prompt"
    ]


def generate(model, tok, layer, bank, mode, prompts, cap):
    import torch

    messages = [
        tok.apply_chat_template(
            [dict(role="user", content=p)],
            enable_thinking=False,
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in prompts
    ]
    tok.padding_side = "left"
    data = tok(
        messages, add_special_tokens=False, padding=True, return_tensors="pt"
    ).to(model.device)
    bank.stats = []
    bank.mode = mode if mode in "BCDE" else "A"
    bank.rho = torch.full((len(prompts),), RHO, device=model.device)
    hook = layer.register_forward_hook(bank)
    try:
        ids = model.generate(
            **data,
            max_new_tokens=cap,
            do_sample=False,
            num_beams=1,
            top_p=1.0,
            temperature=1.0,
            top_k=50,
            pad_token_id=tok.pad_token_id,
            use_cache=True,
        )
    finally:
        hook.remove()
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)
    out = []
    for inp, seq in zip(
        data.attention_mask.sum(-1).tolist(), ids[:, data.input_ids.shape[1] :].tolist()
    ):
        end = next((j for j, t in enumerate(seq) if t in stops), len(seq))
        out.append(
            dict(
                text=tok.decode(seq[:end], skip_special_tokens=True).strip(),
                input_tokens=inp,
                output_tokens=min(end + 1, len(seq)),
                capped=end == len(seq),
            )
        )
    return out


def load(model, tok, layer, graphs, rank):
    import torch

    from steering import Steering, encode

    tok.padding_side = "right"

    def cache(name, docs):
        p = ROOT / (name + ".pt")
        if not p.exists():
            print("GPU", rank, "encoding", name, len(docs), flush=True)
            temp = p.with_suffix(f".{rank}.tmp")
            torch.save(encode(model, tok, layer, docs), temp)
            temp.replace(p)
        return torch.load(p, map_location=model.device, weights_only=True)

    # One worker owns each cache. The second worker can build the typed variants concurrently.
    def docs(g):
        return [f"{n['type']}: {n['name']}.\nConcept:" for n in g["nodes"]]

    entries = [
        ("base-public", docs(graphs[0])),
        ("base-hidden", docs(graphs[1])),
        (
            "relations",
            ["Relationship: " + r + "\nConcept:" for r in graphs[0]["relations"]],
        ),
    ]
    entries.extend(("typed-" + str(i), g["typed"]) for i, g in enumerate(graphs))
    count = int(os.environ["WORKERS"])
    for i, (key, values) in enumerate(entries):
        if i % count == rank:
            cache(key, values)
    while not all((ROOT / (key + ".pt")).exists() for key, _ in entries):
        time.sleep(1)
    mats = [cache(key, values) for key, values in entries]
    return [
        Steering(g, mats[min(i, 1)], mats[i + 3], mats[2]) for i, g in enumerate(graphs)
    ]


def blocks(items):
    n = 0
    for fmt in ["choice", "recall"]:
        group = [q for q in items if q["format"] == fmt]
        for start in range(0, len(group), BATCH):
            yield n, group[start : start + BATCH]
            n += 1


def run_batches(model, tok, layer, banks, items, rank, count, root):
    for n, batch in blocks(items):
        if n % count != rank:
            continue
        for mode in MODES:
            file = root / f"block-{n:03}-{mode}.json"
            if file.exists():
                continue
            rows = []
            for v, bank in enumerate(banks):
                cases = [q["cases"][v] for q in batch]
                outputs = generate(
                    model,
                    tok,
                    layer,
                    bank,
                    mode,
                    [prompt(c, mode) for c in cases],
                    12 if batch[0]["format"] == "choice" else 40,
                )
                for q, c, o in zip(batch, cases, outputs, strict=True):
                    rows.append(
                        dict(
                            id=q["id"],
                            mode=mode,
                            version=v,
                            correct=score(o["text"], c["gold"]),
                            **o,
                        )
                    )
            save(file, rows)
            print("GPU", rank, "finished", n, mode, flush=True)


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
    layer = model.model.layers[23]
    d = read(ROOT / "dataset.json")
    with torch.inference_mode():
        banks = load(model, tok, layer, d["graphs"], rank)
        run_batches(model, tok, layer, banks, d["questions"], rank, count, ROOT)


def main(action):
    if action in ("watch", "snapshot", "report"):
        while True:
            if (ROOT / "dataset.json").exists():
                items = read(ROOT / "dataset.json")["questions"]
                rows = collect(ROOT)
                if action == "report":
                    report(ROOT, items, rows)
                    return
                status = (
                    read(ROOT / "status.json")
                    if (ROOT / "status.json").exists()
                    else "prepared"
                )
                print(
                    "\033[2J\033[H" + status + "\n" + display(items, rows), flush=True
                )
                if action == "snapshot" or status in ("done", "failed"):
                    return
            else:
                print("Waiting for Northwind preparation...", flush=True)
            time.sleep(5)
    ROOT.mkdir(exist_ok=True, parents=True)
    lock = (ROOT / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if action == "prepare":
        prepare()
        return
    if action != "pilot":
        raise ValueError(action)
    children = []
    try:
        save(ROOT / "status.json", "preparing")
        items = prepare()["questions"]
        import torch

        count = int(os.environ.setdefault("WORKERS", "2"))
        if not 1 <= count <= torch.cuda.device_count():
            raise RuntimeError("Check GPUs and WORKERS")
        save(ROOT / "status.json", "encoding / inference")
        for i in range(count):
            children.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "northwind.runner",
                        "worker",
                        str(i),
                        str(count),
                    ]
                )
            )
        while any(p.poll() is None for p in children):
            if any(p.poll() for p in children):
                raise RuntimeError("Worker failed")
            time.sleep(2)
        if any(p.returncode for p in children):
            raise RuntimeError("Worker failed")
        rows = collect(ROOT)
        report(ROOT, items, rows)
        print(display(items, rows), ROOT / "report.html")
        save(ROOT / "status.json", "done")
    except BaseException:
        save(ROOT / "status.json", "failed")
        raise
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
        for p in children:
            p.wait()


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker(int(sys.argv[2]), int(sys.argv[3]))
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "pilot")
