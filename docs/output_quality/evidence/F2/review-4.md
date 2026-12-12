VERDICT: CHANGES
Reviewed: oq/F2-source-count 360cdd5c..8e13e27a (code 45b9d39e), and its merge with oq/train-1 075a7cd6, round 4

All review 3 findings are closed and the baseline reproduces exactly: 205 elements, 36 unsourced. Two wrong counts remain, both too high. Both were in the code before this
round; review 4 is the first to look at merged steps and regulators. They matter now: with them A2 cannot reach 0 even when every element has a source. Each fix is a few lines.

Findings (most severe first):

  [blocking] source_count.py, `count_pathway`, the reaction branch, and `_step_quotes`: the quotes of a step merged by OQ-41 are not read. The consolidation keeps the quotes of all copies in
  `evidence_quotes` ([{"reaction" or "transport", "quote"}]); the counter reads only `evidence`, the kept copy's own quote.
  Real case, oqkit-oq41-r4on (and oqkit-oq42-r4on), biotin `KAPA to DAPA (BioA)`: its own quote is not in the paper, the quote of the merged copy `BioA reaction` is. Counter: unsourced, tier 6.
  Without the merge that copy is sourced, tier 1, so merging two steps loses a source in the count. The total is 32 and should be 31.
  The same gap gives a wrong tier where the step has a Rhea id: urea_cycle `CPS1 reaction` is tier 3 and has a verified quote from its copy (tier 1).
  The stage is off in code today, but the plan switches it on for Monday (PO plan, F3 line). No other row reads `evidence_quotes` for a source (F1, F3 core-A and core-B checked by grep).
  Fix: take every `evidence_quotes[].quote` of the row as "own evidence" (reactions and transports), and in `_step_quotes` with the step's participant names; the F1 gate applies as for any quote.
  I ran the first part in memory: 32 -> 31, only that step changes verdict.

  [blocking] source_count.py `PayloadIndex._step_quotes`: for an interaction the names are read from `inputs`, `outputs`, `cargo` and `elements_with_states`. A link has none of these, it has `entity_1` and
  `entity_2`. So the quote of a regulation link never counts for the regulator or its target. Both are counted as elements, but as unsourced.
  Real cases, quote verbatim in the paper and naming the item, 8 elements in 4 pathways (r7-* and oq50-head9j): chlorophyll `ALAD1/HEMB1`, `CHLH promoter`, `PhANGs`, `miR171c`, `LHCB1.1` (29 -> 24),
  enterobactin `ent gene clusters` (6 -> 5), ent-item6 `promoters of three ent gene clusters` (6 -> 5), lipid-a `GcvB` (14 -> 13). Example: "FHY3 and FAR1 induce the expression of ALAD1/HEMB1".
  The four study pathways do not change (their regulators have database ids).
  Fix: add `entity_1` and `entity_2` to the names for interactions. `_mentions` still asks that the quote names the item. Numbers above are from that change, run in memory.
  Tests for both: one merged step whose only good quote is the copy's, and one regulator without an id whose link quote names it.

  [should-fix] `drawn_name` and `FOLD_NOTE` still depend on the wording of the note, against what the docstring and the RESULT say. The OQ-50 branch head (494b85d4) writes "ADH1 - known place: cytosol (from database)" on
  line 1. In oq50-head13 that makes 14 molecules count twice (232 elements, should be 218; 41 unsourced, should be 27). Not blocking: the merge branch that will land (oq/OQ-50-merged2, 519cac49) puts the note
  on its own line, and runs of that code (oq76-a1, oq76-a2) have no false molecule. Add " - known place: " to the notes, or list a drawn name with no payload row in `findings`, so the next wording is seen.
  Run the count once on the first kit of the OQ-50 merge.

  [should-fix] the good direction, one element: artemisinin compartment `cell` is "sourced" by "A. annua cell line was established". The quote says "cell line", which is the other compartment, itself unsourced.
  Read strictly the baseline is 37. One line for the next round or for the RESULT; OQ-12 / OQ-50 decide whether that compartment exists at all.

  [should-fix] regulation links are drawn and written in the SBML, and no number says whether they have a source. The PO's A2 text names species, reactions and compartments, so the 36 is right without them.
  Three links of irinotecan (`Sorafenib inhibits UGT1A1`, `CYP3A4`, `CYP3A5`) have a quote that is not in the paper (the paper says the same in other words). chlorophyll has 9 such links, enterobactin 5,
  coenzyme-a 1, lipid-a 1. Add a line "links without a verified quote: N" beside A2, outside the total.

  [nit] RESULT: "205, 36" is correct; the first tables (217 / 34) are history and should say so at the top, because the F3 brief still cites 217 / 34.

State of the review 3 findings:
  1. Shorter name wins (blocking): closed. `Kdo-lipid A (LpxL product)` is its own element in r4-four, drawing unflagged 36, not drawn 0, total 237 / 26 / 36 as stated. The new test covers the pair.
  2. Last node decides the mark (should-fix): closed; a name is flagged only if every node is. It already caught a case, see "Beside the task".
  3. r4-four row and merge sentence (should-fix): corrected; the `.md` equals my run.
  4. Nits: closed (comment on `NAD (form x)`, the "must stay the same" comment is gone). The unused argument `classes` is still there.

Merge with oq/train-1 (075a7cd6):
  - No conflict (git merge-tree). F2 adds files only. The counter from the merged code gives the same numbers: oq-wA2 equal to the committed JSON element by element; r4-four 237 / 26 / 36;
    oq-F5-after3 205 / 36, 23 of 23 flagged, A3 PASS; TR1-kit (train batch 1 output), oq-72m and oq-F5-after4 205 / 36, 25 of 25 flagged in drawing and SBML, A3 PASS. The 36 are the same 36 in TR1-kit.
  - OQ-41: 14 merged steps on the four pathways. Rhea ids and the kept quote are counted, the copies' quotes are not (first finding). Nothing is sourced that was not before.
  - OQ-71: no saved run has a `t2pw:regulatedBy`. With a hand-made payload through the train's exporter and renderer, two regulators of a transporter are drawn, counted and, without an id, flagged in the drawing.
    In the SBML they are an annotation only, not a species, so they are "seen in drawing only". Their link quote is ignored (second finding).
  - Links of the four study pathways (10): every regulator and target is an element of the count.

Drawing and SBML: species and steps agree on TR1-kit except one: urea_cycle `CPS1` (protein) is only in the drawing, the SBML has the complex. 19 compartments are only in the SBML: the drawing groups by fewer places.
15 of these 19 are unsourced, so 15 of the 36 are not visible in the drawing. The counter lists each with `seen_in`.

The 36 unsourced elements (oq-wA2 = TR1-kit: 20 compartments, 12 steps, 4 molecules), and who can close them:
  A. Compartments that OQ-50 already removes or renames (10; checked on oq50-head13): `unspecified location` (artemisinin, irinotecan; becomes "location not stated", a labelled gap); `cell` (biotin, irinotecan);
     `cell membrane` (biotin); `intestine` (irinotecan); `hepatocyte`, `hepatic stellate cell`, `liver`, `mitochondrial matrix (hepatic stellate cell)` (urea_cycle).
  B. Compartments nobody owns (10). The F3 brief (4.7) says it cannot source them:
     made from two parts, no row in the data (4): urea_cycle `cytosol (hepatocyte)`, `cytosol (macrophage)`, `cytosol (hepatic stellate cell)`, `mitochondrial matrix (hepatocyte)`;
     an experiment, not a place, no row (1): artemisinin `cell line`;
     a row with no usable quote (5): urea_cycle `macrophage`, `cell`; irinotecan `liver`, `gut lumen`; biotin `cytoplasm` (its quote is the one word "cytoplasm").
     Needs an owner and a ruling, for example: a place made of two parts is sourced when both parts are; `cell` is OQ-12 (no default place).
  C. Duplicate steps that OQ-41 merges away (5; needs T2PW_CONSOLIDATION on): biotin `BioD reaction`, `BioB reaction`, `BioY-mediated biotin transport`; artemisinin `AaDHAADH-catalyzed conversion of DHAA
     to AA` (merged, but into the unsourced step in D); biotin `KAPA to DAPA (BioA)` (stays, and is sourced only after the first finding is fixed).
  D. Steps whose quote is not in the paper as written (7): artemisinin `AaDHAADH(P26L)-catalyzed conversion of AA to DHAA`, `ADH1 reaction`, `AO oxidation to AA`, `FPP synthase reaction`; irinotecan `biliary excretion
     of SN-38`, `biliary excretion of SN-38G` (copies of sourced steps with a capital B; OQ-41 does not merge them); urea_cycle `eNOS reaction (hepatocyte cytosol)`.
     F3 core-B (same step in Reactome or PathBank) may close some, it promises no number; the rest need the paper's own words from extraction (OQ-30).
  E. Molecules (4): `Pi` (urea_cycle, PathBank id refused by the guard) and `dimethylallyl pyrophosphate` (artemisinin, KEGG id rejected): id mapping, OQ-18b; `AaDHAADH` and `AaDHAADH(P26L)` (artemisinin): F3 only lists
     them, they need one verified quote that names them, the same quote as their step in D.
  So with OQ-50, OQ-41 and these fixes about 21 stay open: 10 compartments, 7 steps, 4 molecules. A2 = 0 by Monday is not covered by any row today for group B.
  Quality of the sourced side (RESULT finding 4, not a count error): six steps rest only on a quote that names the enzyme and not the reaction: `CYP71AV1 reaction`, `BioF reaction`, `BioA reaction`, one `OTC`, one `ASS1` and
  one `ASL reaction`.

Beside the task (not F2): render.py:1145 builds the transporter pill of a transport without copying `noid`, so a transporter without an id that is drawn as a pill has no "!" mark (hand-made payload: node marked, pill not).
F5's owner. No study run has such a transporter.

How it was checked: scripts and outputs in C:/t/vis-runs/scratch/oq/F2/rv4/ (counts.py, merge_meaning.py, fix_probe.py, fix_probe2.py, link_scan.py, regulators.py, remain.py); count runs through bounded_run, 0 survivors. Fatal lint
clean. Focused tests: I read the implementer's log OQ-F2-fx4 (26 passed, 0 survivors, tree C:/t/oq/F2). My own run OQ-F2-rv4 waited
about 25 minutes behind priority jobs and I cancelled it before it started, so the tests were not repeated by me.

Not checked: tier 4, `not_checked` quotes and the F3 hook (`sources_of`) on real data, no such output exists; the RULE_NAMES list is empty until F3 outer lands; a kit of the train with consolidation on at its present code
(round 7 of OQ-41): the merged payloads used here are from 7a6e2111.
