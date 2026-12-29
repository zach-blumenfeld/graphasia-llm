# AutoFix · Does graph steering improve text-to-SQL?

Status at publication: CPU checks passed. The 8B GPU experiment is pending. No training. This is a 16-question pilot on six tables. Each question moves accuracy by 6.25 percentage points.

## Existing two-L4 VM

Use the same idle GPUs and Euphasia virtual environment as Northwind. Run from the GraphSteer checkout. Preparation downloads six pinned CSVs, verifies hashes, builds SQLite and runs the tests. Check for OK before launching.

```bash
cd ~/graphsteer
git pull --ff-only
bash autofix.sh prepare
```

```bash
screen -dmS autofix bash -c 'exec bash autofix.sh pilot > autofix.log 2>&1'
bash autofix.sh watch
```

Ctrl+C exits the watcher. Reconnect with `cd ~/graphsteer && bash autofix.sh watch`. Check `tail -50 autofix.log` if startup fails. Restart the same pilot command to resume after interruption. The launcher locks the directory, saves one JSON per generation atomically and rejects changed inputs on resume. For a fresh run export AUTOFIX_RUN=runs/autofix-new before launching and watching. Set WORKERS=1 for one GPU. Leave existing Northwind runs in place.

Open runs/autofix/report.html for the side-by-side SQL, prompts and outcomes. Share runs/autofix/results.json for analysis. A completed run can regenerate the HTML with `bash autofix.sh report`.

## Design

|Mode|Prompt|Steering|
|---|---|---|
|A|Schema|Off|
|B|Schema|Node descriptions only|
|C|Schema|Node descriptions and graph propagation|
|D|Schema and semantic notes with join links|Off|
|E|Same as D|Node descriptions only|
|F|Same as D|Node descriptions and graph propagation|

Qwen3-8B, greedy decoding, thinking off, one query at a time, 512 generated tokens maximum. The two workers split questions. Each question stays on one GPU for all six modes. We reuse the Northwind generation helper and map A–F to hooks A/B/C/A/B/C. Steering uses block 24 at ρ = 0.05, fixed before testing. Each worker encodes 32 node documents once with right padding. Identity and graph share those vectors. Graph adds one step of untyped propagation over 74 directed edges including inverses. No table selection or query examples. The model sees no reference SQL, result rows or variant data.

Compare C against B and F against E to isolate topology. C versus D compares graph steering with putting semantic information in the prompt. F versus D tests whether steering adds value on top of that prompt. Inspect paired wins and losses alongside accuracy. The dashboard includes only questions finished in every mode. Median generation time excludes graph construction, model loading and grading. Inspect caps and execution errors separately. The grader strips one surrounding SQL fence and executes each candidate in a disposable subprocess with CPU, memory and wall-time limits. SQLite functions are allowlisted in bench.py. Unsupported queries can fail even if valid elsewhere.

## Checks and limitations

An independent reviewer checked runner mode routing, graph inputs, hook removal, scoring, pairing and references. Four incorrect SQL variants passed the initial grader. The second database now includes a three-part repair, two superseded parts on one visit, a visit by the excluded VIN and an additional procedure. Regression tests cover all four. The final two databases can still miss errors such as a missing tie-break when outputs happen to match. Tests use a tiny random Qwen model to check mechanics. The report test uses synthetic rows. Neither estimates model performance.

## Source

[AutoFix workshop](https://github.com/zach-blumenfeld/genai-workshop-lakehouse/tree/c738fac77564e248f94e467a002d426a38fd363f/sources/warehouse) · [Warehouse definitions](https://github.com/zach-blumenfeld/genai-workshop-lakehouse/blob/c738fac77564e248f94e467a002d426a38fd363f/bigquery/schema.sql) · [NeoCarta](https://github.com/neo4j-labs/neocarta)

Rebuild with python3 -m autofix.bench prepare or pass the local sources/warehouse directory after prepare. Source CSV hashes are checked. Workshop data is synthetic. Empty cells become NULL, dates ISO text and booleans integers. Only the six CSV tables are included. No document graph or cloud credentials are needed.

local/graph.json is a small NeoCarta-inspired projection built locally. It includes one database, one schema, six tables and 24 columns. It represents the five declared foreign keys plus a separately inferred parts.superseded_by → parts.part_number edge documented by the workshop. Includes inverse edges. Descriptions clarify visit grain, installed units and comeback rate. This is not a live NeoCarta export.

## Primary score

The percentage of prompts for which a single generated SQL query matches the reference on both original and changed instances. The second instance is constructed in memory. It varies quantities, comeback flags and labor hours and adds vehicles with and without visits plus a visit without parts. Duplicates matter, result aliases do not, column positions matter, row ordering matters only when requested, and floats are rounded to six decimals. Matching on two instances does not prove equivalence. Inspect test cases and independently review gold SQL before publication.

Q15 asks for P0301 visits and total units including visits with no parts. On the original, counting part lines and dropping visits without parts both pass. On the changed data the correct result is 212 visits and 1,055 units. Counting lines reports 422 units and dropping the missing parts visit reports 211 visits.

The grader applies query-only mode, an authorizer, statement/result size checks and a SQLite instruction budget. It is intended for local research, not as a security sandbox.
