# Potential productization and usage

**Can a customer change a graph while people are using the model?** A service could keep serving the last ready version while it builds a new one. Requests could switch versions quickly once the new graph is in GPU memory. The current pilot loads a static snapshot at startup and has no live update API.

## What a customer would experience

1. Connect a read-only source such as Neo4j or upload a snapshot. Map stable node IDs, labels, definitions, edge directions and relationship names. Preview which information the model will encode.
2. Build in the background. Show the current pass, items completed, token throughput, estimated completion time and the version still serving requests.
3. Validate the new version on each serving replica. Mark it ready only after the index is loaded and a test request succeeds. Keep the previous version available for rollback.
4. Pin each request to one authorized snapshot. Return the version and effective strength with the response. A conversation could optionally pin a version across turns.
5. Accept a change feed or a manual refresh. Show the source revision, serving revision and freshness lag separately. On failure, expose the error and keep serving the last valid snapshot. For access revocations, block use of the affected snapshot immediately.

### Proposed interfaces

These examples illustrate a possible SDK and OpenAI-compatible extension. Neither is implemented.

```python
graph = client.graphs.connect(source="neo4j", database="enterprise")
revision = graph.refresh()
revision.wait_until_ready()
answer = client.generate(
    "Explain our customer onboarding process.",
    graphs=[(graph.id, revision.id, 0.05)],
)
```

```json
{
  "model": "Qwen/Qwen3-8B",
  "messages": [{"role": "user", "content": "Explain our customer onboarding process."}],
  "graphsteer": {
    "graphs": [
      {"id": "enterprise", "version": "42", "strength": 0.05},
      {"id": "industry", "version": "17", "strength": 0.03}
    ]
  }
}
```

Start with one graph per request. Before combining company, industry and brand graphs, define how to resolve conflicts and cap the combined perturbation. Isolate caches by tenant and authorization scope. Treat cached activations as sensitive data.

## How long until inference?

| Situation | Work before the next request | Timing expectation |
|---|---|---|
| First pilot load | Build the dataset, load the model, encode both node banks and relation names, save the cache, initialize each replica | Budget minutes for 5,000 nodes. Measure on the target GPU. |
| Restart with the same completed cache | Load model weights, read cached tensors, transfer them to each GPU, center and normalize rows and construct sparse edge indices | Skips transformer encoding. Disk, transfer and startup time remain. |
| Snapshot already resident | Select the version for a new request | No encoding on the request path. A version switch would require a serving API. |
| Edited graph today | Start a fresh run with new inputs and rebuild the cache | Even a one-edge edit invalidates the pilot manifest. No incremental refresh. |

The [pilot loader](../../pilot.py) keys the cache to the run manifest, including graph, inputs, weights file, code and settings. A changed manifest is rejected in the same run directory. The cache is written atomically only after all encoding passes finish. An interrupted first build must repeat the encoding. Do not edit a running pilot's data files.

The [encoder](../../steering.py) runs on worker 0 only. Worker 1 waits for the cache. Each of the 5,000 nodes is encoded once with its ordinary description and again with up to eight labeled relationships. Then 18 relationship names are encoded. At batch size eight this totals 1,253 batches. The longer text pass can take more time. Generation progress stays at zero throughout.

### Measure the current run

From the GraphSteer checkout on the VM, inspect the latest progress and GPU activity without interrupting the run.

```bash
grep -E 'encoding |GPU [0-9]|Traceback|Error:' pilot.log | tail -20
nvidia-smi
```

The first two small test batches show 0 / 2. Each real node pass logs 0 / 5000 after its first batch, then every 400 nodes through 4800. The next 0 / 5000 starts the second pass. The repeating dashboard is a supervisor heartbeat. A new GPU task line marks the start of generation.

For a rough estimate, time two 400-node milestones in the same pass. If 400 nodes take 24 seconds, that pass projects to about five minutes. This is an arithmetic example. Estimate the second pass independently. On the initial uninterrupted run, compare these file timestamps after the cache appears.

```bash
stat -c '%y %n' runs/pilot/manifest.json runs/pilot/activations-*.pt
```

The difference includes model startup and cache writing. It excludes dataset preparation and final replica initialization. A resumed run rewrites the manifest, so this estimate only works on the first build. The generation latency column cannot answer the indexing question.

## Incremental refresh design

Cache raw activations by model and tokenizer revisions, block, formatting rules and document content. Separate them from run-specific metrics and graph topology. Track dependencies by stable ID.

| Change | Minimum work proposed |
|---|---|
| Change steering strength | Update the request scalar. No encoding. |
| Add or remove an edge of a known type | Update adjacency and outgoing counts. Re-encode D documents whose selected relationships change. |
| Edit a definition | Re-encode that node's affected text variants. |
| Rename or delete a node | Update its rows and incident edges. Refresh D documents mentioning its name or changing their neighbor list. |
| Add a node | Encode its documents, attach edges and refresh affected D neighbors. |
| Add a relation type | Encode the new type for E, refresh relation normalization and affected D text. |
| Change model, tokenizer or layer | Rebuild incompatible activation banks. |

Changing even one raw vector can shift the mean used to center every row. Exact refresh may require normalizing the entire affected bank again, even when only one transformer forward pass is needed. Publish graph indices, vectors and normalization statistics together. Test incremental results against a clean rebuild.

## Capacity and validation

At width 4,096, a single BF16 bank needs 8,192 bytes per node. The two pilot node banks need about 82 MB on disk at 5,000 nodes and 16.4 GB at one million. The two normalized FP32 banks alone require about 164 MB and 32.8 GB respectively per GPU. Allow additional memory for edges, model weights, KV cache, temporary buffers and overlapping versions. Two replicated workers each hold a copy.

Benchmark cold import, cached restart, resident switch, one edge edit, one definition edit and a 1% bulk refresh. Measure source commit to first successful request on the new version, p50 and p95, peak memory and impact on concurrent inference. Verify that adding, correcting and removing facts changes answers appropriately, including facts absent from pretraining. Compare with GraphRAG on identical questions and graph versions. A successful cache refresh does not establish factual correctness. Use auditable retrieval or a direct graph query when the answer needs evidence.
