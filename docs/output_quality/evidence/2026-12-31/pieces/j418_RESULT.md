# Job 418 RESULT: why the title molecule is not made solid (count only; no tree changed, no commit, no model call, no network)
Rests on 2 runs (gemma@o1, gemma@o2, code 123287ad), 30 standard rows each. Scripts: causes.py -> causes.json; report.py -> report.out (per-row table, examples); extra.py -> extra.out. All run via run1.sh j418 C:/t/frz-e3dc.
Title molecule = _Text.targets (same as job 416). Solid = out/describe_terms._solid. Cause = first of a to e (JOB.md).
Reproduces job 416: title molecule made solid in 17 (o1) and 18 (o2) of 30 rows.

## Part 1: totals by cause (rows with no solid title molecule: o1 13, o2 12)
| cause | o1 | o2 | both |
|---|---|---|---|
| a made by a dashed step | 4 | 1 | 5 |
| b different form made solid | 1 | 0 | 1 |
| c target names the wrong compound (see note) | 6 | 9 | 15 |
| d making step missing | 2 | 2 | 4 |
| e not known | 0 | 0 | 0 |
Title molecule made solid, but not in the largest piece: 512 and 518 in both runs (2 rows a run; 4 run-rows).

Cause c, exactly as the rule fired: in all 15 runs the package resolved NO title molecule (targets empty), so no resolved compound could be compared to the key. The rule's first half (resolved compound not the key end) fired 0 times. In all 15 the key's end product (kgold.json last step) IS made by a solid step (extra.out lists compound and step ids). Rows: 502 505 515 519 523 525 (o1 and o2), 501 504 506 (o2 only; in o1 the title is resolved). Title names the package kept (run["title_names"]) match no compound in the run, e.g. 502 "monolignol", 505 "c4-dicarboxylic acid", 515 "aflatoxin" (run has Aflatoxin B1), 519/523/525 a process name. 501 o2: names list holds jasmonic acid, run holds 7-isojasmonic acid only.
Cause d: rows 401 and 412 only, both runs. No key exists for them (no kgold entry), no title molecule resolved, so "key's last reaction" and received record are not available: none stated. No step of either run outputs a title molecule (none exists).

## Part 2: per-row table (30 rows): report.out top block
(id, name, ChEBI/KEGG of title molecule, made solid in o1, o2, cause). Made solid in both runs: 507 508 510 511 512* 513 514 516 517 518* 520 521 522 524 403 408 411 (* not in largest piece). Made in o2 only: 509 (o1 cause a). Not made in either: 501 (a/c), 502 505 515 519 523 525 (c), 503 (a, a), 504 (a/c), 506 (b/c), 401 412 (d).
Row 411 note: title molecules phosphatidylcholine and 1,2-diacyl-sn-glycero-3-phosphocholine have no ChEBI or KEGG id; made solid.

## Part 3: three examples per cause
a (a possible step outputs the title molecule; its stated reason is the same each time, "it has X, the pathway's subject", status possible, scope core):
- 501 o1: Jasmonic acid (CHEBI:18292) made by dashed r6.
- 503 o1: tocopherol (CHEBI:27013) made by dashed r1, r14, r28. 503 o2: tocopherols, dashed r1, r16, r26.
- 504 o1: phylloquinone (CHEBI:18067), dashed r18 (its text: "converts the product of r15 into"). 509 o1: CBD, dashed r10, r13.
b: only one case, 506 o1: title molecule benzoxazinoid (CHEBI:46969); solid steps make HBOA (CHEBI:63559, r15), DIBOA (CHEBI:63558, r16), DIMBOA-glucoside (CHEBI:16603, r19, r24); all by ChEBI parent/child. Fewer than three exist.
c: 502 o1 (title names monolignol(s); key end sinapyl alcohol made solid r24, r30); 515 o1 (aflatoxin; Aflatoxin B1 made solid r16); 525 o1 (entner-doudoroff; pyruvate made solid r4).
d: 401 o1 and o2, 412 o1 and o2 (no key, no title molecule). Only these four exist.

## Part 4: marks
Mark: the cause with the most rows over both runs is the next build candidate if it covers at least 5 rows a run. Most rows: c, 6 (o1) and 9 (o2). Both at or above 5, so by the fixed mark c is the candidate. What c is, by the rule's own firing: no title molecule resolved, while the key end product is made solid. a: 4 and 1 (under 5). 
Not measured: whether those titles are correctly "no single compound" (class or process names), no judgement made here.

## Limits
- b uses direct ChEBI is_a edges between conjugate groups (one step, not the full tree). Wider tree could move a few rows from c or d into b only if a compound were resolved; c rows resolved none, so no change expected.
- c is only measurable by key on the 25 KEGG rows; 401 403 408 411 412 are not keyed. Of those, 403 408 411 made solid; 401 and 412 are d.
- "Largest piece" follows job 416's definition (steps joined by shared link molecules).
- o1 and o2 differ in title resolution on 501, 504, 506 (o2 none resolved; o1 resolved).
