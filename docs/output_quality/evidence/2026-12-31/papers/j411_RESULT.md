# Job 411 result: B recounted with charged and neutral forms joined. Nothing changed, no commit, no model call
**The method changed after job 410's first B result was seen** (job 410 review, condition 1: BioREx writes CHEBI:57288, pathway.json has CHEBI:15351). This is a second look, not a blind test.
Weekly usage 79% at dispatch.

## Method
- Join source: ChEBI flat file relation.tsv.gz from https://ftp.ebi.ac.uk/pub/databases/chebi/flat_files/ (the old Flat_file_tab_delimited path is 404; ChEBI's own current flat file, ids are plain CHEBI numbers; checked: 15351 is conjugate acid of 57288). Only relation types 6 (is conjugate acid of) and 7 (is conjugate base of), all statuses: 17,566 edges, 17,106 ids, 8,275 groups. Union-find, so both directions and chains end in one group. No other relation, no name matching.
- Everything else as job 410 B (same TSV, Conversion and Indirect_conversion rows, same 570 database steps, same free-full-text and species rules). A step matches when a left and a right main molecule fall in the group pair of a record. Old exact-id counts rerun in the same script and equal job 410's (108, 615, 26).
- Records 175,726; pairs 48,874 exact, 48,658 after joining. Extra lookups: Europe PMC flags for the new PMIDs, about 35 batch requests (flags.jsonl here is a copy of job 410's plus the new ones).

## Counts (old exact ids | joined)
| | old | joined |
|---|---|---|
| Steps with a paper, of 570 | 108 (18.9%) | 306 (53.7%) |
| of the 524 with ChEBI ids on both sides | 20.6% | 58.4% |
| PMIDs, summed per row | 1,904 | 5,387 |
| new to us, summed per row | 1,901 | 5,365 |
| new with free full text, summed per row | 615 | 1,814 |
| new with free full text, distinct across rows | 340 | 1,173 |
| rows with at least one new free | 20 | 28 |
| of those naming the row's species (title or abstract) | 26 | 109 |
Per row (steps, no-id steps | old matched, pmids, new, new_free, species | joined same | steps added): b2.out.

## Hub check
- Steps the join adds: 198. Sharing one of the 10 most common pairs (by PMIDs in the whole index): 0. So the added steps do not come from the hub pairs.
- Paper links (step, PMID) in the joined count: 8,020; the top 10 pairs give 954 of them (11.9%).
- Caveat: row 403 still gives 1,754 new PMIDs (617 free) for 47 of 58 steps and row 524 895 (341 free): a few rows carry much of the total, as in job 410. Matched means the record pairs the molecules, not that the paper was read for the step.

## Mark (fixed before): at least 20% of the 570 AND at least 30 new free papers over at least 8 rows
Joined: 53.7% and 1,173 distinct (1,814 summed) over 28 rows -> PASS. Species-named subset 109 over rows (still above 30). Job 410's NO came from the id form, not the index.

## Files
b2.py (script), b2.out (output), data/relation.tsv.gz, data/relation_type.tsv.gz, flags.jsonl. Command: `TMO=570 bash C:/t/slimfetch/run1.sh j411 C:/t/frz-e3dc b2 C:/t/slimfetch/j411/b2.py`; ran 77 s, 0 surviving processes.
Not done: relevance check of the new papers, whether they add steps. Group-level join treats acid and base of one molecule as the same molecule, so a protonation-type step could match a record between them (not counted separately).

## Correction by the review (j411_VERDICT.md, condition 1)
The hub sentence above is nearly empty: only 1 of the whole-index top 10 pairs touches any step in these rows. Of the 198 added steps, 176 match on the main pair, 3 mostly through a cofactor pair, 7 through a cofactor pair alone (wrong basis: PAPS/PAP for 5 steps of row 412, THF forms for 2 of row 524), 12 repeat another step of the row. Row 403 carries 41% of the links, row 524 15%. The mark passes as written without those two rows too.
