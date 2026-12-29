# Northwind · Can an answer follow a changed fact?

In this pilot, graph steering failed to track changes to private facts. Providing the relevant records directly worked on most questions. That control measures what Qwen can do given the evidence. No retrieval engine was evaluated.

## Reading the tables

The VM dashboard reported 2,880 generations with Qwen3-8B. Each format had 80 questions, each tested in six modes and three versions. Original uses public data. Blind replaces identifiers with opaque ones. Swap changes the graph while keeping the blind question fixed. **Both** measures accuracy on both blind and swapped versions of the same 68 questions whose answer changed. Flip counts any normalized response change among those 68, even an incorrect one. Drift counts response changes among 12 questions with stable answers. Cap covers all 240 generations per mode and format.

## Two choices (%)

|Mode|Original|Blind|Swap|Both|Flip|Drift|Cap|
|---|---:|---:|---:|---:|---:|---:|---:|
|A Baseline|47.5|45.0|45.0|0|0|0|0|
|B Identity|47.5|45.0|45.0|0|0|0|0|
|C Graph|47.5|45.0|45.0|0|0|0|0|
|D Text + graph|47.5|45.0|45.0|0|0|0|0|
|E Relation heads|46.2|45.0|45.0|0|0|0|0|
|F Given records|90.0|93.8|90.0|88.2|92.6|0|0|

## Free recall (%)

|Mode|Original|Blind|Swap|Both|Flip|Drift|Cap|
|---|---:|---:|---:|---:|---:|---:|---:|
|A Baseline|0|0|0|0|0|0|2.5|
|B Identity|0|0|0|0|0|0|2.9|
|C Graph|0|0|0|0|14.7|8.3|4.2|
|D Text + graph|0|0|0|0|7.4|8.3|2.5|
|E Relation heads|0|0|0|0|10.3|8.3|3.8|
|F Given records|85.0|98.8|97.5|97.1|100|0|0|

## Did the answer probabilities move?

The diagnostic compares first-token log odds for the newly correct letter against the other letter, after versus before the swap. Positive shifts favor the new answer.

|Mode|Mean shift|Median|Toward|Flat|Away|Mean absolute shift|Stable absolute shift|
|---|---:|---:|---:|---:|---:|---:|---:|
|A|0|0|0|68|0|0|0|
|B|0|0|0|68|0|0|0|
|C|0.01838|0|15|43|10|0.09191|0.12500|
|D|0.00735|0|16|39|13|0.11029|0.08333|
|E|0.00368|0|11|47|10|0.07721|0.04167|
|F|36.76287|39|68|0|0|36.76287|0.10417|

Small shifts may be rounded away at BF16 precision. Eight changes involved quantities invisible to C and E. Other graph edits also changed the context for stable controls. These results apply to this intervention at block 24 and ρ = 0.05.

## Evidence and review

Transcribed from the supplied VM dashboard and odds output. An independent code review checked dataset construction, steering, generation, grading and the odds sign. The reviewer recomputed all 480 reference answers from the graph. Local CPU tests covered tiny Qwen and the diagnostic. Raw VM generations were unavailable for independent rescoring. Run `bash northwind.sh report` on the original VM to inspect responses.
