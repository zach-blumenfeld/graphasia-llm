# GraphSteer

GraphSteer has an interesting potential advantage over conventional retrieval.

- No additional prompt tokens.
- No external embedding model.
- No separate retrieval pipeline.
- No additional training.
- Dynamic concept selection during generation.

These are properties of the proposed generation path. Encoding and storing the graph costs resources, and the model scores concepts at every generation step. Evaluation separately uses an embedding model to measure similarity.

[Potential productization and usage](docs/potential-productization-and-usage/README.md) covers customer workflows, graph loading time, cache reuse and proposed live updates.

[Experiment 2 · Northwind](northwind/README.md) tests whether answers follow changed transaction facts under fixed prompts.

[Northwind results and audit](northwind/RESULTS.md) · [Experiment 3 · AutoFix text-to-SQL](autofix/README.md)

## GraphSteering vs GraphRAG

GraphRAG typically retrieves graph evidence and gives it to a language model as context. GraphSteering uses the model's hidden state to weight cached concepts and adds a direction to that state as it writes. The question is whether this changes terminology and use of relationships while preserving meaning and fluency.

This pilot compares five GraphSteer settings. It has no GraphRAG arm and cannot establish a factual accuracy advantage over retrieval.

## Run on the Euphasia VM

Use the same Linux VM with both L4 GPUs free. From the existing Euphasia checkout at [40e5b26](https://github.com/zach-blumenfeld/euphasia-llm/tree/40e5b26), run the following once. The GitHub URL still uses the original project name.

```bash
export EUPHASIA_DIR="$(git rev-parse --show-toplevel)"
cd ~
git clone https://github.com/zach-blumenfeld/graphasia-llm.git graphsteer
cd graphsteer
bash study.sh prepare
```

This reuses Euphasia's uv environment, data and writing detectors. Missing dependencies or data are downloaded. If your checkout has moved on, use a separate worktree from inside Euphasia with `git worktree add --detach ~/euphasia-pinned 40e5b26` and set `export EUPHASIA_DIR="$HOME/euphasia-pinned"` instead. Leave the existing checkout intact.

Inspect data/inputs.json for all 20 prompts and reference labels. Then start the pilot from the same shell.

```bash
screen -dmS graphsteer bash -c 'bash study.sh pilot >> pilot.log 2>&1'
bash study.sh watch
```

Ctrl+C closes the watcher. Use `tail -f pilot.log` to see startup, activation caching or errors. The display stays at zero until the first generation completes. After reconnecting use `cd ~/graphsteer && bash study.sh watch`. To resume, export the same EUPHASIA_DIR and rerun the screen command after the prior process stops. Completed input/mode blocks are reused. Use a fresh RUN directory for changed code or inputs. WORKERS defaults to 2. Set WORKERS=1 for a single free GPU.

Results are under `runs/pilot/`. Open **report.html** offline to inspect each prompt and response. Keep pilot.ipynb alongside report.html, inputs.json and rows.json for notebook review. summary.json contains all task/mode/strength means. Use `bash study.sh report` to retry scoring after generation.

## Pilot design

| Mode | What changes |
|---|---|
| A | Frozen Qwen3-8B with no intervention |
| B | Dynamic concept weighting with no edge propagation |
| C | Half the concept weight follows uniformly weighted outgoing edges |
| D | Same propagation as C with up to eight labeled relationships added to each cached node description |
| E | Same node text as C with dynamic weights for 18 relation types, normalized over each node's outgoing edges |

The model encodes each node at the last real token after block 24. During greedy decoding, centered cosine similarities at the same block produce a distribution over concepts with temperature 0.04. After optional sparse propagation, the centered weighted concept vector is normalized and added to the current token state. Strength is a fraction of that state's norm. Each input gets one baseline and four strengths (1%, 2.5%, 5%, 10%) per steered mode. Identical prompts across modes give 340 generations.

Compare C with B to isolate graph connectivity, then D and E with C at matching strength. The sample supports debugging and exploratory comparisons only.

### Data and scope

- [STaRK-Prime](https://stark.stanford.edu/dataset_prime.html) from [Stanford's STaRK release](https://huggingface.co/datasets/snap-stanford/stark) (CC BY 4.0). The pilot samples 5,000 connected nodes starting at metformin, seed 521. It limits outgoing edges to 12 per relation plus connectivity edges and retains indication, contraindication and off-label use edges. This sampling changes the graph separately from using sparse arithmetic.
- Five disease explanations, five body passage summaries and five lay rewrites reuse [Euphasia's task templates and BioLaySumm splits](https://github.com/zach-blumenfeld/euphasia-llm/blob/40e5b26/live/tasks.py). Passages and rewrites require a literal graph name match of at least five characters. Scientific abstracts are held back. These selected inputs differ from the original Euphasia benchmark.
- Five three-choice questions test agreement with recorded drug–disease edges. The selected edges occur in D's cached relationship text. These measure access to known associations, not unseen-link prediction, clinical correctness or medical advice. Exact labels are scored ignoring case and trailing periods. Each question moves accuracy by 20 percentage points.

### Reading the dashboard

Domain expression is mean specialist word log odds estimated on independent abstract/lay pairs. Anti-slop counts Slopless flags per 1,000 words. Generation integrity is repeated trigram fraction. Content preservation is MiniLM source cosine for summaries and rewrites. These proxies cannot verify facts. Slopless and cosine appear after generation. Loop flags and token caps (1,024 writing, 32 relationship) are separate. Raw rows include additional detector scores.

KL compares steered and frozen next-token distributions at the same generated prefix using separate KV caches. This extra evaluation pass costs time. Latency sums generation GPU timings through each output's last token, excluding reference scoring. A runs singly and B–E batch four strengths, so these timings do not establish a deployment speedup. With five observations, nearest-rank p95 equals max.

[Separate token cross-attention on AutoFix](autofix/cross/README.md) tests access to graph memory without adding schema positions to the language context.

[AutoFix strength and depth sweep](autofix/sweep/README.md) compares compressed and token-level graph interventions at matched per-block strength.
