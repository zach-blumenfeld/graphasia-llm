# AutoFix without a schema prompt

Keep the completed AutoFix checkout, environment, SQLite file and runs/autofix/results.json. With both GPUs available run

```bash
cd ~/graphsteer
git pull --ff-only &&
bash autofix-nine.sh start &&
bash autofix-nine.sh watch
```

Start installs hash-pinned SQLGlot in autofix/local, checks the original inputs and starts GNU Screen session autofix9. Ctrl+C leaves the watcher. Use the same start command after an interruption. Read autofix-nine.log for startup or worker failures. The 48 new responses are saved separately under runs/autofix-nine. That folder also gets the combined report.html and results.json. AUTOFIX_RUN selects the original folder, AUTOFIX_NINE selects the new one. Set both consistently for all commands if overriding. Use check then test for CPU checks.

|Prompt metadata|No steering|Node vectors|Node vectors + propagation|
|---|---|---|---|
|None|G|H|I|
|Schema|A|B|C|
|Schema plus join links and descriptions|D|E|F|

G–I use the same generation helper with the schema field empty. The generic instructions including the PK legend and original question remain. Question wording can reveal names. H and I use the same graph-derived node bank and ρ as the first experiment. I vs H isolates propagation. No inference is repeated for A–F. Latencies across sessions may differ for other reasons.

The primary metric requires a correct result on both databases. Oversized results are separate from SQL and other execution errors. The three exploratory name scores average per-question set overlaps using SQLGlot. Recall compares distinct table or bare column names against the reference query. Precision checks names against the schema regardless of column ownership. Empty predictions and parse failures score zero when reference names exist. References with no columns are excluded from column recall. Projection aliases, CTEs, stars and alternative valid joins can distort these diagnostics. They do not establish join correctness. Inspect the actual SQL alongside execution grades.
