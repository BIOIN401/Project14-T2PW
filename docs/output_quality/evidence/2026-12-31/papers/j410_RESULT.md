# Job 410 result: three counts on the 30 standard rows (gemma@std1, tree C:/t/frz-e3dc), nothing changed or merged
Weekly usage read 78% (dispatch), 79% before B, 79% before C, 79% at the end. Money: A $0.1011 (stop was $0.60); B and C no model call.
Folder: C:/t/slimfetch/j410/ (scripts common.py, dbsteps.py, a.py, a_count.py, b.py, ctest.py, c.py, c_count.py; data a.jsonl, flags.jsonl, c.jsonl; outputs a_count.out, b.out, c_count.out).
Commands: `TMO=570 bash C:/t/slimfetch/run1.sh j410 C:/t/frz-e3dc <label> C:/t/slimfetch/j410/<script>.py [args]`. a.py ran as parts 0,1,2 of 3; c.py resumed 4 times.

## Count 0 (from the brief, rechecked)
1,182 candidates were "not judged" in received.json (1,176 have an abstract; 775 have full_text flag 0, 355 flag 3, 52 flag 2). Matches the brief.

## Definitions used
- Database steps: reactions of pathway.json with evidence kind "db" whose db is KEGG or Rhea (PlantCyc/Reactome-only left out, as the brief names KEGG or Rhea), scope not "neighbour". 570 steps over 30 rows. Status not filtered. Main molecules: non-side compounds with a ChEBI id.
- Free full text: Europe PMC isOpenAccess Y or inPMC Y or a PMCID (one `EXT_ID:` OR-joined search per 100 PMIDs, cached in flags.jsonl).
- New to us: PMID not in that row's search.json candidates. Species named: the row's organism (each name of "A|B") as lower-case text in the Europe PMC title or abstract.

## A. Judge everything: mark was 30 pass with free full text over 8 rows or more -> PASS
`search.judge` as it is (one candidate per call, relevance prompt, Gemma 4 31B, temperature 0, the shared Gemma cache folder). 1,182 answered, 0 unreadable.
Pass (states steps and organism score above 0, as `find_papers` decides): 89. Of those with free full text (EPMC lookup): 46, over 17 rows. Also 37 state steps but name another organism.
(The candidate flag in search.json gives only 18, because PubMed-only candidates carry flag 0.)
Per row (judged, pass, pass+free): 403 98 15 10 | 411 16 4 1 | 501 103 9 4 | 502 42 2 2 | 503 27 3 2 | 504 9 1 0 | 505 14 1 0 | 506 27 6 3 | 507 63 4 3 | 508 52 5 2 | 509 48 1 1 | 510 115 5 3 | 511 45 0 0 | 512 42 5 1 | 513 104 3 2 | 514 7 1 1 | 516 36 0 0 | 517 32 4 3 | 518 56 1 0 | 521 26 5 2 | 522 41 6 4 | 523 88 4 2 | 524 69 4 0 | 525 22 0 0. Full table: a_count.out.
Not run: whether these 89 would add steps, only the pass count.

## B. Step index (BioREx_EnzChemRED_PubMed.tsv): mark was 20% of database steps AND 30 new with free full text over 8 rows -> NO (first part fails at 18.9%)
File downloaded from Zenodo 11067998 (CC BY 4.0), md5 e6e7ab9d612527059d8c2d89c2658f62 checked, header row present. Ids are written `CHEBI:57288` (specific charged forms); normalised to `CHEBI:<digits>` and matched exactly, no parent or tautomer mapping. 175,726 Conversion or Indirect_conversion records, 48,874 distinct pairs; a step matches when a left and a right main molecule form a record pair in either order.
- Database steps with at least one paper: 108 of 570 = 18.9% (108 of the 524 steps whose both sides have a ChEBI id = 20.6%). 46 steps have no ChEBI id on one side.
- Distinct PMIDs 1,904 (per row summed); new to us 1,901; new with free full text 615 over 20 rows; of those naming the row's species: 26.
- At score 0.5 or more: 1,900 PMIDs, 1,897 new, 611 new with free full text, 20 rows (the score filter removes almost nothing).
- Rows with no match at all: 411 501 507 508 510 521 522 523. Most new papers come from a few rows with hub-molecule steps (403: 678, 524: 287, 217 and 99 free) and are not relevance-checked.
Per row: b.out.

## C. Europe PMC full-text search by step: mark as B -> PASS on the marks (62% of steps, 5,945 new), with a caution
Query `(BODY:"left" AND BODY:"right") AND OPEN_ACCESS:y`, and `BODY:"enzyme" AND BODY:"right" AND OPEN_ACCESS:y` when the step has an enzyme name; first main left and right name as pathway.json writes them; pageSize 25, lite results, Europe PMC relevance order. Pathway name never used. 815 requests (417 pair, 398 enzyme), no error, limit 1,500 not reached. 417 of 570 steps queried (25 per row cap left 133 steps out; 20 had no main molecule on a side).
- Steps with at least one hit: 354 (62% of 570; 85% of the 417 queried). Queries with zero hits 226; queries with more than 25 hits 301 (only the first 25 read).
- Distinct PMIDs 6,101 (per row summed); new 5,945 over all 30 rows; naming the row's species in title or abstract: 262 (over 21 rows). All are open access by the query.
- Caution: a hit means both names occur in the body, not that the paper states the step. Nothing here checks that; step D would.
Per row: c_count.out.

## Summary of marks
A: pass (46 free over 17 rows). B: no (18.9% of steps, though 615 new free over 20 rows). C: pass on the marks (354 steps, 5,945 new, 30 rows), but unfiltered; species-named subset 262.
Dead ends / problems met: run1.sh arguments are job, tree, label, script (two early calls had the label missing and wrote nothing); b.py first run had a stray line, rerun fixed it. No tree changed, nothing committed.
