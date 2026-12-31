# Job 416 RESULT: why the pathway is in pieces (count only; no tree changed, no commit, no model call)
Rests on 2 runs (gemma@o1, gemma@o2, code 123287ad), 30 standard rows each. Row 401 has no pathway data in either run (counted as 1 piece, no figures). Key (f, g) only on the 25 KEGG rows.
Scripts: pieces.py -> pieces.json; report.py -> report.out (all tables, per-row table, examples). Run via run1.sh j416 C:/t/frz-e3dc.

## Definition (the package's own, out/describe.py _Route.pieces, from describe())
Steps = shown steps that are solid (status not possible, scope not neighbour); if none, all shown. Two steps are one piece when they share a link molecule (_Text.link: main molecules, no carriers, no currency). Currency-only steps are in no piece. Reproduces job 414: 40 and 38 pieces (39 and 37 there, plus row 401 as 1).
Main piece = the piece with a step that makes a title molecule (_Text.targets), the largest if several; none made: the largest piece.
Cause order a to h as in the brief. a compared link molecules of the two pieces by ChEBI, KEGG, InChIKey, job 411 conjugate group, normalised name. b: a piece end (made and never used inside, or the reverse) with no ChEBI and no KEGG id. c: received.json "model step" rows. d: a possible or faded (neighbour) step whose link molecules touch both pieces (direct), or a chain of such steps joins them (chain). e: a side-marked compound is in steps of both pieces. f: smallest key distance (kgold.json, either direction). g: no compound of the piece in the key.

## Totals (2 runs)
| | o1 | o2 |
|---|---|---|
| pieces, 30 rows | 40 | 38 |
| extra (non-main) pieces | 10 | 8 |
| rows with more than one piece | 7 | 6 |
| rows where a step makes the title molecule | 17 | 18 |
| main compounds in no solid step (of all non-side compounds) | 451 of 864 | 453 of 852 |
| of those, in a dashed step | 435 | 435 |
| main compounds outside the main piece | 41 | 38 |
| model steps dropped (received.json) | 8 | 4 |
Solid steps per piece: main pieces 4 to 44 steps; the 18 extra pieces hold 59 solid steps in all (5 are single steps). Per row table: report.out.

## Cause of the 18 extra pieces (first that applies)
- **d, dashed or faded step joins them: 18 of 18** (14 direct, 4 by a chain of dashed steps). Rows: 501 (13 and 12 steps), 503, 504, 512, 515, 518 (3 pieces), 412.
- a (one molecule, two entries): 0. b (no id): 0. c (dropped step): 0, the 12 dropped steps name no compound ("reaction without an input or an output"). e: 12 also applicable, 34 of 38 shared side compounds are carrier or currency (ATP-like), so not a break. f: applies to 10 (key distance 1: 7, 2: 1, 3 or more: 2); g: 4; h: 0.
- Reasons the joining dashed steps were not solid (steps touching the pieces, 2 runs): "shares a compound with a step" 4; "a paper states it, not another pathway" 4; "not judged: no compound of the pathway is its subject" 4; "the KEGG record of this pathway lists it" 10 (R07887, R07902, R11665, R11670, R11672, 2 each); "it has the pathway's subject" 3; neighbour-pathway steps 4; other 2. All are status possible (no confirmation of a gene or record for the species), faded steps included.

## Five biggest examples, cause d
1. 501 o1: 13-step piece (OPC8-CoA, 3-Hydroxy-OPC8-CoA, OPC6-CoA ...) joined by dashed r13 and r23 (KEGG record lists R07887, R07902), r47.
2. 501 o2: 12-step piece, same compounds, dashed r5 and r15 (same two reactions).
3. 512 o2: 5 steps (GTP side to 6-Pyruvoyltetrahydropterin) joined by dashed r1, r14 ("has BH(4), the pathway's subject").
4. 512 o1: 4 steps, chain: dashed r1 (paper states it) and r10 (joins through 6-pyruvoyl-tetrahydropterin, found by code).
5. 515 o1: 3 steps (dihydrosterigmatocystin side) joined by dashed r27 ("not judged: no compound of the pathway is its subject").
Top-two causes: only d has any piece; no example exists for the second.

## Beyond the pieces (read from the same files, no judgement)
The larger break is not pieces: 435 of about 860 non-side compounds per run sit only in dashed steps. Pieces count only solid steps, so a pathway that is one piece can still hold many compounds that no solid step touches. Title molecule made in 17 and 18 rows of 30.

## Limits
- b and a hold on the rule as written; b counts piece ends, not "the compound that would join". Zero in both anyway.
- c cannot name compounds (received.json rows carry no compound), so it could not apply by the rule.
- Rows 401 to 412 have no key, so f and g were not measured there (g needs the KEGG map; not read). Pieces in those rows: 412 (2 pieces) only; its cause is d.
- 2 runs; row figures are exactly equal in only part of the rows (o1 and o2 differ by 2 pieces).
- Usage: stop lifted by main session.
