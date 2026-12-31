# Review of job 416 (count: why pathways arrive in pieces)

Brief: C:/t/slimfetch/j416/JOB.md. Record: C:/t/slimfetch/j416/RESULT.md, report.out, pieces.json. Scripts pieces.py, report.py.
Data: the gemma@o1 and gemma@o2 runs named in JOB.md (30 standard rows each, code 123287ad, frozen tree C:/t/frz-e3dc).
Standard: docs/output_quality/evidence/2026-12-31/STANDARD.md (precision first, connectivity, gap measure; coverage reported only).

## Part 1: do the counts hold
- Does the piece definition match the package's own (out/describe.py _Route.pieces) and reproduce job 414 (39/37 pieces)?
- Rerun report.py through C:/t/slimfetch/run1.sh (bounded) and check the totals: 40/38 pieces, 18 extra, 18 of 18 cause d, 451/864 and 453/852 compounds in no solid step, 435 only in dashed steps.
- Is "cause d" fair, or does the a-to-h order hide a cause (for example a or b on the compound that would join, not the piece end)?

## Part 2: are the joining dashed steps right
For every distinct dashed or faded step that RESULT.md says joins two pieces (about 20 over both runs; list them from pieces.json), label it from a record: right (real step of this pathway in this species), real but another pathway, a repeat, wrong, or unclear. Use the run's own records (received.json, pathway.json citations, the KEGG cache the run read) and online references you can read (Rhea, UniProt, MetaCyc pages if readable). If a page cannot be read, say so; never judge from memory. Do not fetch KEGG live.
Also label a random 20 of the 435 compounds that sit only in dashed steps: is the dashed step holding each one right, by the same labels? Fix the sample with a seed you write down before looking.

## Output
C:/t/slimfetch/j416rev/VERDICT.md: Part 1 holds or not, with any count that differs; Part 2 two tables with label counts. Plain short sentences, no quoted paper text. Say how many runs each figure rests on.
Safety: every script through the bounded wrapper, no `python -`, no heredoc into python, no `&`. Write VERDICT.md part by part as you go. Usage may run to 100%.
