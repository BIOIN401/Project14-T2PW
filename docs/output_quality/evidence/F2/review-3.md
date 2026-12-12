VERDICT: CHANGES
Reviewed: oq/F2-source-count 119e7c83..360cdd5c (code 0588775d, integration 45356f7a merged at 4e5ab0fc), round 3

All five review 2 items are fixed and every claimed total reproduces. The fix for the first one brought in a new fault: a drawn molecule without an id is put
on another molecule's row, is reported as "not drawn", and its missing mark no longer fails A3. The fix is the order of two loops.

Findings (most severe first):

  [blocking] src/t2pw/vision/checks/source_count.py:511 `drawn_name`: for a compound, the line still ends in `[compound]`, so `n["raw"]` never matches as a whole. The loop then tries
  every cut of `raw` at " (" before it tries `n["bare"]` (the line without the kind). A compound whose own name ends in "(...)" is cut to the shorter name, and if another row has that shorter
  name, the node goes there.
  Real case, pathway lipid-a, all four styles, in r4-four, oq50-head9f, int3-lipid-a, r3-lipid-a and r5-lipid-a: the node `Kdo-lipid A (LpxL product) [Compound]` (compounds/27) is counted as
  `Kdo-lipid A` (compounds/3). The element compounds/27 is then seen only in the SBML, `flagged_drawing` None, "not_drawn 1". The node is in the drawing. The round 2 code (b591f6a8) has it right:
  seen in all four SVGs, unflagged. So this is a regression of this round.
  Failure scenario (run by me): payload `Kdo-lipid A` with a ChEBI id and `Kdo-lipid A (LpxL product)` without one, both in the SBML (the second flagged there), both drawn, no mark in the drawing.
  Counter: unflagged_in_drawing 0, A3 pass True. The same drawing without the `[compound]` text: unflagged 1, A3 pass False. This is the error A3 exists to catch.
  Fix: look up `raw` and `bare` as a whole first, then the cuts: candidates = [raw, bare] + cuts(raw) + cuts(bare). I ran [raw, bare] + cuts(bare) beside the code over 12560 drawn nodes
  (all runs named here plus r3-* and r5-*): only the lipid-a node changes row.
  Add a test with both molecules, titles ending in `[compound]`. Regenerate `r4-four.md`. Expected: totals stay 237 / 26 / 36; drawing unflagged 36, not drawn 0 (now 35 and 1).

  [should-fix] source_count.py:471 `see`: the mark of a drawn element is overwritten by each later node of the same style, so the last node decides. One molecule without an id drawn twice, first node
  unmarked, second marked: "flagged"; the other order: "unflagged" (run by me). Today all nodes of one title carry the same mark (12 drawn pathways, 4 styles each, checked), so no number is wrong.
  It also made the fault above harder to see, because the wrong node writes its mark on the other molecule.
  Fix: `e["flags"][where] = e["flags"].get(where, True) and flagged`.

  [should-fix] docs/output_quality/results/F2.md, table in "Review 2 fixes": r4-four "flagged drawing / SBML 1 / 0" is wrong. No item is flagged; the 1 is the "not drawn" item, the node above. Correct
  it after the fix. In "Merge": "no phantom nodes in any int3-* run (9 pathways)" is true (10 pathways today), but "every drawn species finds its payload row" is not: lipid-a finds the wrong one.

  [nit] A drawn name that is not in the payload but has a known name before " (" counts as that known molecule ("NAD (form x)" goes to NAD). Review 2 asked for this and no real node does it; a comment would help.
  [nit] `_node_name`: the argument `classes` is unused, and its "ponytail" comment still says the element set must stay the same, which the RESULT now calls wrong.

State of the review 2 items:
  1. OQ-50 notes (blocking): fixed. No phantom species in r4-four, oq50-head9f, oq-70b2 or any int3-* run. The new order caused the blocking finding above.
  2. empty / broken SBML, drawing without nodes: fixed. A real biotin folder with `served.sbml` at 0 bytes, blank, and cut in half: each is listed as missing, A2 and A3 fail, the good folder is still counted.
  3. bracketed protein names: fixed (code and test).
  4. complexes counted twice: fixed. 205 is right, see below.
  5. rejected ids: fixed. `eNOS` P29474 is "unverified". All 901 real `rejected_mapped_ids` records are dicts of strings, the shape the code reads.

Checked and found sound:
  - Re-runs through bounded_run, one at a time, 0 survivors each: oq-wA2 205 / 36 / 6 / 17, JSON equal to the committed baseline; oq-F5-after and oq-F5-after3 205 / 36, 23 of 23 flagged in both, A3 PASS;
    oq-F5-after4 (complete now) 36 unsourced, 25 no-id items, all flagged, A3 PASS; r4-four 237 / 26 / 36; oq50-head9f 443 / 91 / 95; oq-70b2 205 / 36 / 25; oq-train1 3 incomplete.
    The four committed `.md` files equal mine.
  - int3-*: 10 pathways counted, 0 phantoms. int3-artemisinin failed when it was made ("No space left on device") and int3-biotin has no pathway folder; the counter fails both, as it should.
  - 205, not 217: my own XML count (SBML names, data-ent, steps, places; no counter code) gives artemisinin 41, biotin 35, irinotecan 38, urea_cycle 91 = 205. The 12 are 7 complexes of irinotecan and
    5 of urea_cycle. No name is counted twice. Biotin's SBML has two molecules under two spellings each (`dethibiotin` / `dethiobiotin`, `7-keto-8-aminopelar(o)gonic acid`); one element each is right.
    urea_cycle `CPS1` and its complex stay two elements there because the old drawing shows two nodes; in r4-four it is one.
  - Hand check against raw rows and paper text (own letters-and-digits search), verdicts right: `Cocaine esterase` (complex 817, its quotes do not name it, tier 2), `eNOS` (rejected P29474 only, unverified),
    `Pi` (629, refused, unsourced), `BioD` (component "Unknown"; a quote names it; no UniProt), `dimethylallyl pyrophosphate` (rejected KEGG only in lineage), `KAPA to DAPA (BioA)` (quote not in the paper),
    `mitochondrial matrix` and all three `ARG1 reaction` rows (quote in the paper; RHEA:20569), `irinotecan (CPT-11)` (CHEBI:105985), `CPS1` (P31327), `SN-38` in oq-wA2 (has ChEBI) and oq-70b2 (none).
    Wrong: `Kdo-lipid A (LpxL product)`, drawing part only (blocking finding).
  - F1: I ran its current gate (7f38154f) on the six real payloads of oq-F5-after3 and r4-four (irinotecan, urea_cycle). The counter reads all dropped records (79 and 42); no verdict changes: what F1 marks unsourced
    was already unsourced here, now with the gate's reason (9 and 2 elements).
  - OQ-50: on r4-four and oq50-head9f the steps with `placeBasis` not_stated equal my own XML count in all 13 pathways; "location not stated" is tier 6, never sourced, listed apart.
  - F5: marks and `t2pw:noDatabaseId` equal my own reading in oq-F5-after, oq-F5-after3 and oq-70b2. The one difference is biotin's second spellings, flagged in the SBML while their molecule has its id.
  - Tests: called directly, 24 of 24 pass; with the round 2 source 5 of the 6 new ones fail, so they test the change (the sixth covers the guard, which did not change). Log OQ-F2-fx3: 24 passed, 0 survivors.
    The new title test has no pair of names where one is the start of the other, so it misses the blocking case.
  - Boundary: 14 new files, no existing source or test changed, no golden-seam file, secret, cache or quarantine report. Fatal lint clean, worktree clean.

Not checked:
  - The pytest run was not repeated through the queue (another job held the lock; functions called directly).
  - Tier 4 and `not_checked` on real data: no such row exists. A final render with F1, F5 and OQ-50 together does not exist yet.

Beside the task (not F2): urea_cycle `Water` and biotin `dethiobiotin` have their right ids (CHEBI:15377, CHEBI:42280) in `rejected_mapped_ids` and still on the row, so right ids land in the "unverified" column.
oq-70b2 `SN-38` has lost CHEBI:161315 (now in `rejected_mapped_ids`); oq-wA2 had it. Both belong to the mapping / OQ-18 owner. Drive C: has 6 GB free.
