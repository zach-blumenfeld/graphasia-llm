# AutoFix · graph-conditioned token cross-attention

This pilot asks whether Qwen can use schema names through a separate attention branch. Run it on the same prepared two-L4 VM with idle GPUs. Existing results are untouched. The launcher checks local inputs, uses the existing Euphasia Python and installs the pinned SQLGlot dependency locally if missing.

```bash
cd ~/graphsteer
git pull --ff-only &&
bash autofix-cross.sh start &&
bash autofix-cross.sh watch
```

Ctrl+C exits the watcher. Use `tail -50 autofix-cross.log` for diagnostics. Restart with the same start command after interruption. The screen session is autofix-cross. Output is in runs/autofix-cross/results.json and report.html. Use `bash autofix-cross.sh test` after check or start for local CPU tests. See [attention.py](attention.py) for the branch and [run.py](run.py) for inference.

## Conditions

All 16 questions run in all three modes, with identical SQL instructions and questions and no supplied schema in the language prompt. These labels are local to this experiment.

| Mode | External memory | One-hop propagation |
|---|---|---|
| A | Off | Off |
| B | Every node token | Off |
| C | Every node token | Half the node attention mass follows edges |

Compare B vs A for access to token memory, C vs B for the incremental effect of graph structure, and C vs A for the combined effect. The textual names already contain table qualifiers. The previous pilot's schema and text controls provide context for interpretation. Use matched wins and losses, two-database execution accuracy, and the [name diagnostics](../nine/README.md). An improvement in name recall alone does not establish relational understanding.

## Implementation

Each GPU encodes the 32 AutoFix nodes independently in a single right-padded batch with the frozen Qwen3-8B tokenizer and model. Each document has type, name and description. Capture the normalized input to block 24 self-attention at every position. Use the existing key and value projections and key normalization, sharing KV heads as in Qwen. Discard graph forward-pass activations after building the memory. No graph positions are appended to the language sequence or language KV cache. Memory and computation still scale with the padded graph size.

For each language position and query head, reuse the normalized query projection. The graph encoder uses native positional encoding within each node. The separate attention read uses pre-rotary queries and keys because language and node positions have independent origins. This is an experimental choice. The native language attention remains unchanged.

For scaled dot products s over nodes i and token positions j, mask padding and use

- p = softmax over nodes of logsumexp over tokens of s
- w = (1 − λ)p + λ pA where A is row-normalized untyped adjacency including inverse edges
- P′[i,j] = w[i] × softmax over tokens of s[i,:] at j

This reproduces flat token softmax at λ = 0 without dividing by tiny node probabilities. Concatenate per-head reads of V and apply the pretrained output projection. Add α times that result in parallel to language attention before the residual addition and MLP. This applies at prefill and every decode step. No model weights are updated. No graph tokens enter the language cache, though downstream language activations reflect the intervention.

The exploratory default α = 0.1 multiplies the raw projected branch output. It is not the earlier norm-controlled ρ. Relative delta reports the mean last-position norm of the actual change divided by the native attention output norm. Graph tokens count nonpadding positions. Times exclude graph preparation and grading. Default λ = 0.5 in C. For a separate run export CROSS_ALPHA and a fresh CROSS_RUN together before starting and watching. Set WORKERS=1 for one GPU.

The CPU tests cover numerical equivalence at λ = 0, padding, propagation, zero-amplitude parity, language cache length, hook cleanup and paired reporting. A small randomly initialized model checks implementation only. Qwen3-8B quality requires a real run.
