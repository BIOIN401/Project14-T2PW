VERDICT: APPROVE
Reviewed: oq/OQ-71-regulator-annotation 7333dfc6..ea1b7fea (code e668fcdb)

No blocking finding.

Findings (most severe first):

1. [should-fix, pre-existing, outside the brief's "allosteric spellings" scope] src/t2pw/clean_model/vocab.py:36-39: plain role words the
   drawing signs are still unsigned in the SBML. It bites on real data: `C:/t/vis-pw12-work/item6/d1203/ent-item6` has
   "2,3-dihydroxybenzoic acid" -> "EntB", relationship `inhibitor`. `render.icls` reads it as an inhibition, the SBML writes
   `kind="other_unsigned" sign="unsigned"`. The table holds "inhibitor of" and now "allosteric inhibitor", but not "inhibitor",
   "activator" or "activator of". `drawing_vs_sbml` does not report it, because its `eff()` falls back to the relationship text.
   The other direction also exists: promotes, enhances, blocks, prevents, antagonizes, up-regulates and down-regulates are signed in the
   vocabulary and read as `assoc` by `icls`. Follow-up: one shared rule. Never add passive forms ("inhibited by") without
   swapping the ends.

2. [should-fix, docs] docs/output_quality/results/OQ-71.md, STATUS line and sections 3, 4 and 5: they still say the focused run and the suite
   were NOT run and are "still to run". Section 6 gives the results, and the logs confirm section 6. Fix the header before merge.

3. [known limit, product question, no change asked here] A regulator whose only link is onto a transporter is a drawn node but still has no
   SBML species (synthetic A_pure: `drawing_vs_sbml` error "molecule Inh1 drawn in 'cytoplasm' but has no SBML species"). The name, sign and
   provenance are in the file, but only in annotations and `t2pw:unusedEntities`. The cause predates this branch: the species rule (VIS-30)
   and PO choice 2 (annotation, not modifier). See "SBO modifier" below.

4. [nit] sbml.py:1014: `regulatorEntity` is written even when the regulator has no species. `interaction_el` and `member_els` leave the id out
   in that case ("named only"). It does not dangle: the id resolves to the regulator's row in `t2pw:unusedEntities`.

5. [nit] sbml.py:1042-1049: when one transport lists the same transporter twice, the first row's role label decides `label`. On a reaction
   the stronger label wins (`_stronger`). Worst case is an understated label, never an overstated one. Found by reading; no transport
   in lipid-a or ent-item6 lists a transporter twice.

6. [nit] vision/checks/output_checks.py, `eff()` docstring: "the exporter writes 'other_unsigned' for 'allosteric activation'" is now out of date.

Should it also be an SBO modifier? (reasoning asked for)
- The SBML specification allows it. A modifierSpeciesReference is a species that influences a reaction without being consumed, and SBO:0000020 /
  SBO:0000459 on a transport reaction is valid. It is also the only form other SBML tools read; they ignore `t2pw:regulatedBy`. It would give
  the regulator a species, which closes finding 3.
- Against it: PO choice 2 is "Written in an SBML annotation", and our SBGN export has no regulatory arc on a transport, so the cross-format check
  would report `sbgn_regulatory_arc_missing`. That is a limit of our exporter, not of SBML.
- The note's other reason ("the drawing draws the link entity to entity") is weak: that is equally true of enzyme regulators, which OQ-70 does
  write as modifiers.
- Conclusion: the annotation is right for this task. A modifier is the better long-term form, together with an SBGN arc on transports. PO question.

Checked and found sound:
- Boundary: two source files, one new test file, docs. No existing test or golden file edited, no cache, secret or quarantine report. The diff
  contains no LLM or network call and no new dependency.
- Merge c5c218f8: the `src` trees of 7333dfc6 and the head differ only in `sbml.py` and `vocab.py`.
- Real payloads, base (C:/t/oq/train at 7333dfc6) against head, server route: the SBML of 12 of 13 is byte-identical (biotin, irinotecan, artemisinin,
  the nine showcase pathways). urea_cycle differs in one element: NAG -> CPS1 "allosteric activation", other_unsigned/unsigned to
  activation/positive, SBO:0000342 to SBO:0000170. That is the right sign.
- libsbml: 0 errors on all 13, on 13 hand-made cases and on 3 showcase payloads given a regulated real transporter. Warnings are 80501 and 80601 only.
- Sign census: 208 saved payloads, 61 relationship words. One word changes: `allosteric activation`. Nothing moves to a wrong sign.
- Callers of `classify` and `is_mapped`: only `clean_model/builder.py:201-202`. Readers of kind and sign: `sbml.py`, `kgml.py:131`, `report.py:44`. The SBGN
  export reads the raw word and already called it a stimulation, so this change moves the SBML closer to it.
- Target both enzyme and transporter: modifiers on the reaction (0000020 and 0000459), `regulatedBy` on the transport, and both `modifierOn` and
  `regulatesTransporterOn`. Nothing dropped or attached to the wrong step.
- Also right: two transports, opposite signs, transporter listed twice, complex as transporter, regulator that is the cargo, and XML special
  characters in a name.
- Correctly not written as `regulatedBy`: unsigned link, self link, undeclared end, link onto one subunit of a transporter complex. Each keeps its
  `t2pw:interaction` with a reason. The subunit rule matches the one OQ-70 uses for enzymes.
- Drawing against SBML: `drawing_vs_sbml` error counts are the same on base and head for all 13. Adding a regulated real transporter to coenzyme-a,
  lipid-a and ent-item6 adds no error, and the cross-format reader (`consistency.parse_sbml`) finds no new regulatory arc.
- Provenance: `label` is the weaker of link and role. On the showcase payloads a paper link onto an unlabelled transporter gives `unknown`, not `paper`.
- Tests: the main assertions fail without the fix. The base has no `regulatedBy` and returns other_unsigned for `allosteric activation`.
- Runner report agrees with the logs: focused 615 passed, 1 skipped; SMOKE 511; golden 2/8/4/24; equivalence 8/14/6; vision 461 and 1 skipped; web 85.

Not checked:
- pytest not rerun, as instructed.
- The full cross-format `consistency` comparison on a regulated transporter: I ran only its SBML reader.
- KGML output not generated; its reader of kind and sign was read, not run.
- No saved payload among the 13 has a signed link onto a real transporter, so the annotation was exercised only with added links.
- The `drawing_vs_sbml` errors that exist on both base and head were not investigated. My script passes the saved payload through without the kit's
  stages or reference, so its counts are only good for base against head.

Scripts and outputs: C:/t/vis-runs/scratch/oq/OQ-71-review/
