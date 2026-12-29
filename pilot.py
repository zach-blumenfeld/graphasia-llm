import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.getenv("RUN", "runs/pilot"))
MODEL = "Qwen/Qwen3-8B"
LAYER = 23
LEVELS = [0.01, 0.025, 0.05, 0.10]
TASKS = ["explain", "summarize", "rewrite", "relationship"]


def read(p):
    return json.loads(p.read_text())


def save(p, obj):
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(p)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def manifest():
    from live.worker import REVISIONS

    return dict(
        model=MODEL,
        revision=REVISIONS[MODEL],
        block_index=LAYER,
        strengths=LEVELS,
        temperature=0.04,
        mix=0.5,
        files={
            str(p): digest(p)
            for p in [
                *sorted(Path(".").glob("*.py")),
                *(Path("data", k + ".json") for k in ["graph", "inputs", "weights"]),
            ]
        },
    )


def load_bank(model, tok, layer, graph, rank):
    import torch

    from steering import Steering, documents, encode

    key = digest(ROOT / "manifest.json")[:16]
    p = ROOT / f"activations-{key}.pt"
    if not p.exists() and rank == 0:
        mats = [
            encode(model, tok, layer, list(documents(graph, t))) for t in [False, True]
        ]
        mats.append(
            encode(
                model,
                tok,
                layer,
                ["Relationship: " + s + "\nConcept:" for s in graph["relations"]],
            )
        )
        tmp = p.with_suffix(".tmp")
        torch.save(mats, tmp)
        tmp.replace(p)
    while not p.exists():
        time.sleep(2)
    return Steering(graph, *torch.load(p, map_location=model.device, weights_only=True))


def decode(model, layer, steer, ids, mode, levels, eos, cap):
    import torch

    # Two independent KV histories. Reference consumes the same generated tokens.
    n = len(levels)
    x = ids.expand(n, -1)
    steer.stats = []
    steer.rho = torch.tensor(levels, device=x.device)
    done = torch.zeros(n, dtype=torch.bool, device=x.device)
    eos = torch.tensor(eos, device=x.device).flatten()
    cache = ref = None
    steps = []
    stamps = []

    def stamp():
        if x.is_cuda:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            return e
        return time.perf_counter()

    hook = layer.register_forward_hook(steer)
    try:
        for _ in range(cap):
            steer.mode = mode
            prefix_token = x
            start = stamp()
            out = model(
                input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1
            )
            cache = out.past_key_values
            z = out.logits[:, -1].float()
            x = z.argmax(1, keepdim=True)
            stamps.append((start, stamp()))
            if mode != "A":
                steer.mode = "A"
                raw = model(
                    input_ids=prefix_token,
                    past_key_values=ref,
                    use_cache=True,
                    logits_to_keep=1,
                )
                ref = raw.past_key_values
                logp = raw.logits[:, -1].float().log_softmax(-1)
                logq = z.log_softmax(-1)
                kl = (logq.exp() * (logq - logp)).sum(-1).clamp_min(0)
                rho, entropy = steer.stats[-1].T
            else:
                logp = z.log_softmax(-1)
                kl = rho = entropy = z.new_zeros(n)
            stop = torch.isin(x.flatten(), eos)
            steps.append(
                torch.stack(
                    [x.flatten(), stop, kl, rho, entropy, -logp.gather(1, x).flatten()],
                    1,
                )
            )
            done |= stop
            if done.all().item():
                break
    finally:
        hook.remove()
    stats = torch.stack(steps, 1).cpu()
    times = [a.elapsed_time(b) if ids.is_cuda else (b - a) * 1000 for a, b in stamps]
    results = []
    for s, level in zip(stats, levels):
        ends = s[:, 1].nonzero()
        length = int(ends[0, 0]) + 1 if len(ends) else len(s)
        t = s[:length]
        results.append(
            dict(
                mode=mode,
                rho=level,
                ids=t[:, 0].long().tolist(),
                input_tokens=ids.shape[1],
                output_tokens=length,
                token_limit=int(not len(ends)),
                latency_ms=sum(times[:length]),
                kl=t[:, 2].mean().item(),
                actual_rho=t[:, 3].mean().item(),
                entropy=t[:, 4].mean().item() if level else None,
                base_nll=t[:, 5].mean().item(),
            )
        )
    return results


def worker(rank, count):
    import torch
    from live.scoring import vocabulary, words
    from live.telemetry import exact_loop
    from live.worker import REVISIONS
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"
    tok = AutoTokenizer.from_pretrained(
        MODEL, revision=REVISIONS[MODEL], padding_side="right"
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision=REVISIONS[MODEL],
        torch_dtype=torch.bfloat16,
        device_map={"": device},
    ).eval()
    layer = model.model.layers[LAYER]
    weights = read(Path("data/weights.json"))
    with torch.inference_mode():
        steer = load_bank(model, tok, layer, read(Path("data/graph.json")), rank)
        for i, item in enumerate(read(Path("data/inputs.json"))):
            if i % count != rank:
                continue
            prompt = tok.apply_chat_template(
                [dict(role="user", content=item["prompt"])],
                tokenize=True,
                enable_thinking=False,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(device)
            for mode in "ABCDE":
                path = ROOT / f"block-{i:02}-{mode}.json"
                if path.exists():
                    continue
                relation = item["task"] == "relationship"
                print("GPU", rank, item["id"], mode, flush=True)
                rows = decode(
                    model,
                    layer,
                    steer,
                    prompt,
                    mode,
                    [0.0] if mode == "A" else LEVELS,
                    model.generation_config.eos_token_id,
                    32 if relation else 1024,
                )
                for r in rows:
                    text = tok.decode(r.pop("ids"), skip_special_tokens=True).strip()
                    w = words(text)
                    grams = list(zip(w, w[1:], w[2:]))
                    r.update(
                        task=item["task"],
                        id=item["id"],
                        text=text,
                        words=len(w),
                        rep3=1 - len(set(grams)) / len(grams) if grams else None,
                        **exact_loop(text)[0],
                    )
                    if relation:
                        r["correct"] = int(
                            text.casefold().rstrip(".").strip() == item["answer"]
                        )
                    else:
                        r["register"] = vocabulary(text, weights)[0]
                save(path, rows)


def supervise(count):
    import fcntl

    import torch

    ROOT.mkdir(exist_ok=True, parents=True)
    lock = (ROOT / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if count < 1 or torch.cuda.device_count() < count:
        raise RuntimeError("Check nvidia-smi and WORKERS")
    m = manifest()
    p = ROOT / "manifest.json"
    if p.exists() and read(p) != m:
        raise ValueError("Inputs or implementation changed. Set RUN=runs/new-name")
    save(p, m)
    children = []
    try:
        save(ROOT / "status.json", "generating")
        for i in range(count):
            children.append(
                subprocess.Popen(
                    [sys.executable, "-u", __file__, "worker", str(i), str(count)]
                )
            )
        from report import collect, dashboard, export, grade

        while True:
            codes = [c.poll() for c in children]
            if any(code for code in codes):
                raise RuntimeError("Worker failed. See the log above.")
            if all(code == 0 for code in codes):
                break
            print(dashboard(collect()), flush=True)
            time.sleep(15)
        save(ROOT / "status.json", "scoring")
        rows = grade(collect())
        export(rows)
        save(ROOT / "status.json", "done")
        print(dashboard(rows), ROOT / "report.html")
    except BaseException:
        save(ROOT / "status.json", "failed")
        raise
    finally:
        for c in children:
            if c.poll() is None:
                c.terminate()
        for c in children:
            c.wait()


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker(int(sys.argv[2]), int(sys.argv[3]))
    else:
        supervise(int(os.environ.get("WORKERS", 2)))
