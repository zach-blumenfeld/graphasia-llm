# AutoFix · strength and depth sweep

Can either graph representation communicate schema identifiers without schema text in the prompt? This is an exploratory pilot on the same 16 questions. No training, no schema prompt, no added language positions. All conditions use the same frozen Qwen3-8B, greedy decoding, thinking off and 512-token safety cap.

## Existing VM

Keep the AutoFix SQLite and graph files from the last run. With the two L4s idle, run

```bash
cd ~/graphsteer
git pull --ff-only &&
bash autofix-sweep.sh start &&
bash autofix-sweep.sh watch
```

The launcher checks the setup, starts a detached GNU Screen session named autofix-sweep and writes autofix-sweep.log. Ctrl+C exits the watcher. Reconnect with the watch command, or use snapshot for one printout. Check failures with `tail -50 autofix-sweep.log`. A second start after interruption resumes from atomic per-response files. Changed code, data, worker count or library versions require a new SWEEP_RUN folder. CPU tests are available via `bash autofix-sweep.sh test` after check or start.

The live dashboard prints all available settings. Its estimate extrapolates current throughput after eight responses. Longer outputs and more intervened layers may slow later settings. Timing excludes the offline diagnostic, graph bank preparation and SQL grading. The two workers each own eight questions throughout. No other runs are changed.

Open runs/autofix-sweep/report.html to compare two settings side by side, or use metrics.csv. Share runs/autofix-sweep/results.json.gz for analysis. Use the report command to regenerate the files from completed checkpoints.

## Design

|Mode|Representation|Propagation|Paired control|
|---|---|---|---|
|A|Unmodified|Off|A|
|B|One vector per node|Off|A|
|C|One vector per node|Half the mass follows outgoing links|B|
|D|Per-head token attention|Off|A|
|E|Per-head token attention|Half the mass follows outgoing links|D|

A runs once per question. B–E each run at ρ = 0.025, 0.05, 0.10 and 0.20 for five placements (one-based blocks).

|Placement|Blocks|
|---|---|
|Single|24|
|Early|4, 8, 12|
|Middle|14, 18, 22|
|Late|24, 28, 32|
|Distributed|4, 10, 16, 22, 28, 34|

This gives 81 conditions × 16 questions = 1,296 responses. Each run re-encodes frozen graph memories per worker across the 12 distinct blocks. The compressed branch retains the original Concept marker and normalized node scoring. The token branch uses the existing cross-attention memory and the normalized block input as its query. Both inject at the **block output** for the last prompt position and each generated position. The change is ρ times the current residual norm in the direction of the branch output. The measured per-block change is checked after dtype rounding. Earlier cross-attention pilots used raw α inside the block, so they are not directly comparable. Equal per-block strengths do not equalize total intervention across different depths. Comparisons between branches also change the read operation, so they cannot isolate compression alone.

## Reading the results

Both-correct counts a question only when SQL matches on both SQLite instances. Compare C against B and E against D within depth and strength to isolate graph propagation. Counts and averages use matched questions only. Table and column recall and name precision use the [existing lexical diagnostics](../nine/README.md). Check SQL errors, oversized results and caps alongside accuracy.

After the candidate is generated, a separate causal forward pass scores the fixed reference SQL given the same prompt. It supplies preceding reference tokens to measure next-token probabilities, with no reuse of this cache in generation. For each unique table or column name, use its first occurrence outside string literals. Sum log probabilities of all tokenizer tokens overlapping that span, including any merged punctuation. The recorded probability is the exponential of that sum. The dashboard averages log probabilities over names within each question and then across questions before exponentiating. The ratio is the geometric mean probability relative to the indicated control. For example, 1.2x means 20% higher likelihood for those token spans under the supplied SQL prefixes. The JSON also stores the first token log probability. A gain can reflect an easier continuation after earlier identifiers were supplied. It does not demonstrate independent recall or correct joins.

The 16 questions are the independent comparison units. The 80 interventions reuse them. Any best setting should be validated on new questions before drawing conclusions.
