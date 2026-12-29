# Experiment 2 — Does the answer follow the graph?

A frozen model may remember public Northwind. Replace every entity name and ID, then ask exactly the same question on two versions of that blinded graph. Does the answer change correctly when the underlying record changes?

## Run

In the GraphSteer checkout on the two-L4 VM with both GPUs free, reuse the Euphasia Python environment. No Neo4j server or biomedical preparation is needed.

```bash
cd ~/graphsteer
git pull --ff-only
bash northwind.sh prepare && bash northwind.sh test
screen -dmS northwind bash -c 'bash northwind.sh pilot >> northwind.log 2>&1'
bash northwind.sh watch
```

Ctrl+C exits the watcher. Use `tail -f northwind.log` for startup. If the environment is elsewhere set STUDY_PYTHON to its absolute Python path. WORKERS defaults to 2. The two processes split the encoding work and each handles matched sets of prompts on one GPU. Rerun the same pilot command after a stop to reuse finished blocks. Changed inputs or code need a fresh NW_RUN directory. The biomedical checkpoint stays separate.

Open runs/northwind/report.html offline. Questions, SQL answers, evidence, raw model replies, token counts and summaries are also saved as JSON. To share the results run

```bash
tar -czf ~/northwind-final.tar.gz -C runs/northwind questions.json rows.json summary.json manifest.json
```

## Sources and representation

The [Neo4j import script](https://github.com/neo4j-graph-examples/northwind/blob/56ee0507d33eecd8ef2a9c960ec967cd432eb57e/scripts/northwind.cypher) specifies six public CSVs under https://data.neo4j.com/northwind/. Preparation downloads and verifies [these files](sources.sha256). Local SQLite queries compute answers independently of model output. Only node types, names, connectivity and order quantities are projected. No addresses, descriptions, employee IDs or other foreign keys enter plain node text.

- 91 customers PURCHASED 830 orders. Two customers have no orders.
- Orders connect directly to 77 products through 2,155 ORDERS edges with quantities.
- 29 suppliers SUPPLIES products. Products are PART_OF eight categories.

The graph has 1,035 nodes and 3,139 directed facts. Inverse arcs allow message passing in both directions and isolated vertices get self loops. No training, retrieval or extra prompt evidence in A–E.

## Design

Original uses public names. Blind uses seeded opaque identifiers with unchanged topology. Swap keeps all blind identifiers and exchanges endpoints within relation types, preserving degrees. Quantities are swapped separately for the sum task. Changes are simultaneous. This tests sensitivity to graph versions, without isolating the causal effect of a single edge.

There are 16 order-product, 16 order-customer, 8 product-supplier, 12 two-hop order-supplier, 8 two-product basket and 8 two-line quantity sum cases. Another 12 order-customer facts stay fixed. Each question is asked with two candidates and as free recall. The 160 prompts × 3 versions × 6 modes yield 2,880 responses. Both formats probe the same facts and are not independent samples.

A is the frozen Qwen3-8B baseline, B scores nodes without propagation, C propagates uniformly, D adds up to eight labeled neighbors per node, E weights arcs by relation type. Block 24, relative strength 0.05, greedy decoding, batches of eight, thinking off. Only D sees numerical quantities through graph text. The sum task is a negative control for A/B/C/E. F gives the frozen model the necessary records in the prompt. It tests reading and formatting with perfect evidence, not a deployed GraphRAG system.

## Interpretation

Read **Both** on free recall first. This is the fraction of changed questions answered correctly on both blind versions. Blind and Swap accuracy separately can be misleading. An unchanging A/B choice gets exactly one right per changed pair if it gives a valid answer. Flip measures any normalized response change, even a wrong one. Drift measures changes on untouched controls. A and B have identical inputs across blind versions and should show no flips. Check numerical noise or leakage if they do.

Choices are balanced within task with fixed candidate order across blind versions. Public distractors differ, so original accuracy is descriptive. Pair scoring ignores case, repeated whitespace, a trailing period and order of pipe-separated basket elements. Extra explanatory text fails exact scoring. The generation limits are 12 tokens for choices and 40 for recall. Inspect Cap and raw answers. Scores are exploratory. Success on this one fixed graph would warrant replication with independently generated versions.
