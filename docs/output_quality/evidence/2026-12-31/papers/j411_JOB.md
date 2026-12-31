# Job 411: count B again, with charged and neutral forms joined. Written 2026-12-31 before the run
Angad said yes (2026-12-31, by relay): recount B once. **The method changes after the first result was seen**: say so at the top of RESULT.md.
Why: job 410's review (C:/t/slimfetch/j410rev/VERDICT.md, condition 1) found BioREx writes acetyl-CoA as CHEBI:57288 and malonyl-CoA as CHEBI:57384, the charged forms, where row 403's pathway.json has CHEBI:15351 and 15531.
Measure only. No change to any tree, no commit, no model call.

## Do
Start from job 410's B: brief C:/t/slimfetch/j410/JOB.md part B, record C:/t/slimfetch/j410/RESULT.md, the TSV already in C:/t/slimfetch/j410/data/ and its B script. Copy what you reuse into C:/t/slimfetch/j411/; do not change j410's files.
Join forms with ChEBI's own relation only: `is conjugate acid of` and `is conjugate base of` (ChEBI's flat file relation.tsv from https://ftp.ebi.ac.uk/pub/databases/chebi/Flat_file_tab_delimited/ , or ChEBI's own API if the file cannot be had; say which). Follow the relation in both directions and through chains (acid of a base of ...), so each id maps to one group. No other relation (no tautomer, no parent, no is_a), no name matching.
Everything else exactly as job 410's B: same steps, same "new to us", "free full text", species rule, Conversion and Indirect_conversion rows only.

## Counts, old and new side by side
Database steps with a paper (of 570, and of the steps with ChEBI ids on both sides); distinct PMIDs across rows; new to us across rows; new with free full text, distinct across rows and summed per row; of those, naming the row's species. Per row and total.
Also: how many steps the join adds that share one of the 10 most common molecule pairs (hub check), and the share of paper links the top 10 pairs give.
Mark, unchanged from job 410: B passes if at least 20% of all 570 database steps get a paper AND at least 30 new papers with free full text over at least 8 rows.

## Rules
`TMO=570 bash C:/t/slimfetch/run1.sh j411 C:/t/frz-e3dc <label> C:/t/slimfetch/j411/<script>.py`. Free full text lookups through the package's fetcher (cache on); job 410's answers are cached. At most 400 requests.
No `&`, no `python -`, no heredoc into python, never read `.env`, no glob over C:/t/fast or C:/t/slimfetch beyond j410, j411 and C:/t/r4/out/gemma@std1/runs. Weekly usage: stop at 88%.
RESULT.md in C:/t/slimfetch/j411/. Reply in four lines at most.
