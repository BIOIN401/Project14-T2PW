# Review of job 411 (measurement: BioREx B recount with ChEBI conjugate acid/base join). 2026-12-31

**Verdict: APPROVE WITH CONDITIONS.** The counts are right and the method matches the brief. The hub sentence in RESULT.md
overstates what the check shows, and the report leaves out the cofactor-pair matches. Neither changes the pass.

## Expected before reading RESULT.md
Union-find over ChEBI relation types 6 and 7 only; old numbers must come back unchanged; a join can only merge keys, so no
step can be lost; risks: another relation type let in, submitted (unchecked) edges, groups that chain two molecules, records
that pair two forms of one molecule (self-pairs), hubs and cofactor pairs matching many steps, a few rows carrying the total.

## Own numbers (C:/t/slimfetch/j411rev/chk.py, stdlib only, own step reader, own BFS groups, no network)
Run: `TMO=570 bash C:/t/slimfetch/run1.sh j411rev C:/t/frz-e3dc chk C:/t/slimfetch/j411rev/chk.py`, 3.4 s, 0 surviving.
Same relation.tsv.gz downloaded fresh from https://ftp.ebi.ac.uk/pub/databases/chebi/flat_files/ (byte-identical, `cmp`).
Also compounds.tsv.gz (names, id equals accession for all 218,958) and status.tsv.gz (1 CHECKED, 3 OK, 9 SUBMITTED).

| | old (join off) | joined | coder |
|---|---|---|---|
| steps with a paper of 570 | 108 | 306 | same |
| PMIDs summed per row | 1,904 | 5,387 | same |
| new free summed / distinct | 615 / 340 | 1,814 / 1,173 | same |
| naming species | 26 | 109 | same |
| rows with new free | 20 | 28 | same |
| conjugate edges / ids / groups | | 17,566 / 17,106 / 8,275 | same |
Job 410 b.out gives 108, 615, 26: matches. Missing Europe PMC flags among new PMIDs: 0.

## Check 1: the join
- b2.py line 21 keeps only relation_type_id 6 and 7 (relation_type.tsv: 6 is_conjugate_acid_of, 7 is_conjugate_base_of).
  No tautomer (11), is_a (5), parent (1, 2) or name match. Union-find, both ways, chains: confirmed by my BFS giving the same groups.
- Group sizes: 7,812 of 2, 398 of 3, max 8 (hydrazine charge forms). Largest five are all charge forms of one species.
- Spot check of groups used by added steps (196 multi-member groups listed in show.out), 12 read: acetyl-CoA, malonyl-CoA,
  oxaloacetate, PEP, L-glutamate, carbonate/bicarbonate/carbonic acid, sulfide/hydrosulfide/H2S/sulfonium, L-ornithine,
  L-cysteine, 6-aminopenicillanate (with zwitterion), nucleoside 5'-diphosphate (class), cyanide. All charge forms of one
  molecule or class. One edge case: the cyanide group holds hydrogen isocyanide, a tautomer of HCN, because ChEBI states
  both as conjugate acids of cyanide. It only touches row 507 r5, which also matches by ACC/ethylene.
- Submitted edges (status 9): 875 of 17,566. Without them 304 steps match, not 306; the 2 that depend on them (412 r5, r23)
  are kaempferol 3-O-glucoside and its anion: right.
- Self-pairs: 11 BioREx records join two forms of one group; no step matched through one.

## Check 3: everything else as job 410 B
b2.py imports j410 common.py and dbsteps.py unchanged; same norm, same Conversion/Indirect_conversion filter, same
candidate set, same free and species rules. flags.jsonl is j410's 6,573 records plus 2,428 new (about 25 batch calls).

## Losses
None. A join only merges keys, so every old match stays; per row, joined matched >= old matched in all 30 rows.

## Gains: the 198 added steps, labelled from the matching pair and the step record (pathway.json, ChEBI names), not papers
| label | n | cases |
|---|---|---|
| right basis (step's main conversion pair) | 176 | most rows |
| right, but the PMID set mostly from a cofactor pair | 3 | 403 r25 (ITP/IDP), 403 r31 (NDP/NTP), 507 r5 (ascorbate/dehydroascorbate) |
| wrong basis: matched only by a cofactor pair | 7 | 412 r8 r9 r10 r11 r28 (PAPS/PAP, the same 28 PMIDs each); 524 r20 r53 (THF/methylene-THF) |
| repeat of another step in the same row | 12 | 403 r49 r57 r58 r63; 502 r25; 505 r12; 508 r23; 513 r20; 514 r7; 519 r10 r12; 524 r16 |
Repeats do not raise the PMID counts (sets per row) but do raise the step share. Whether each step belongs to its pathway
is the pipeline's choice, not this job's, and was not judged.

## Check 5: hubs and concentration
- Coder: 0 of 198 added steps share one of the 10 pairs with most PMIDs in the whole index. Reproduced. But only one of those
  10 pairs (pyruvate / acetyl-CoA) touches any step in the 30 rows, so the test is close to empty for these rows.
- Top 10 pairs by paper links among the rows' own matched steps: 10 added steps share one (OAA/PEP x3, pyruvate/PEP x3,
  acetyl-CoA/malonyl-CoA x2, glyoxylate/glycolate x2). All are real core steps.
- Row 403 carries 41.2% of the 8,020 step-PMID links and 617 of 1,814 new free (34%); row 524 14.9% and 341 (19%).
  Without both rows: 856 new free summed over 26 rows. The mark still passes.

## Check 4: mark
Read as written: 20% of 570 (114) and 30 new free over 8 rows. 306 and 1,173 over 28 rows: PASS. RESULT.md says at the top
that the method changed after the first result. Correct.

## Conditions
1. RESULT.md "the added steps do not come from the hub pairs": restate as above (index top 10 barely touches these rows;
   by the rows' own top 10, 10 of 198, all real).
2. Before BioREx enters the checker: a match through a cofactor pair alone (PAPS/PAP, THF forms, ITP/IDP, NDP/NTP,
   ascorbate/dehydroascorbate) must not count as a paper for a step, and one pair must not vouch for several steps
   (PAPS/PAP vouches 5 steps of row 412 with one PMID set). Use the step's side flags or the existing currency list, not names.

## What the report left out
Cofactor-pair matches (7 steps wrong basis, 3 mixed); repeats among added steps; the near-empty top-10 definition; row shares;
submitted-edge count and its effect (2 steps); the HNC tautomer member; species count 0 on all human rows because the rule
matches the literal "Homo sapiens" (inherited from job 410).

## Not checked
No paper read: matched means a BioREx sentence pairs the molecules. ChEBI secondary ids are not mapped (can only undercount).
Rows 401 to 412 and the hold set not separated beyond totals. Lines: no repo change; b2.py 80 lines (scratch).
Weekly usage 80% at the end.
