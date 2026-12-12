VERDICT: CHANGES
Reviewed: oq/OQ-70-sbml c48ff178..973dcff6 (code head 7c3eb348; src identical from 5b779333)
Reviewer: independent (Opus), read-only. My own data run: `C:/t/vis-runs/scratch/oq/review-OQ-70/rv_export.py` through the queue
(`C:/t/vis-runs/logs/oq/OQ70-rv1.log`, BW_EXIT=0, 0 survivors), SBML written to `C:/t/vis-runs/scratch/oq/review-OQ-70/head/`.

Findings (most severe first):

1. [blocking] src/t2pw/clean_model/export/sbml.py:930-939 (and the transport copy at 998-1007): a regulator modifier written from a
   link takes its `t2pw:provenance` only from the link row (`label=self._row_prov(ix)`). It ignores that the catalyst (or transporter)
   role it is hung on may itself be inferred. The regulator-on-this-step fact needs both premises, so it is only as strong as the weaker one.
   Failure scenario: urea_cycle, OQ-40 replay_r6 payload. Payload reactions[12] "OTC reaction" has CPS1 as an `inferred` enzyme. The link
   "N-acetylglutamate activates CPS1" is therefore written on r_13 "OTC reaction" as SBO:0000459 with
   `<t2pw:provenance label="paper">`, in `head/urea_cycle.sbml`. The file then says the paper states that NAG stimulates the OTC step.
   The paper says no such thing, and it is biologically wrong. The same happens wherever an inferred catalyst comes first: the dedup is
   first-come per (species, term), so a paper-backed copy reached through a later catalyst would be dropped. On irinotecan r_4 it happens
   to come out right only because CYP3A5 (paper) is listed before CYP3A4 (inferred).
   Fix: the label is `paper` only when the link row and the catalyst/transporter reference (`ref.entity.prov.label` of the catalyst ref)
   are both `paper`, else `inferred`. Name the catalyst's label in `t2pw:regulation` (for example `targetRoleLabel`). When one regulator
   reaches a step through several catalysts, keep the strongest label. Add one test: a link onto an enzyme that is an inferred catalyst
   of one step and a paper catalyst of another gives `inferred` on the first and `paper` on the second.

2. [should-fix, outside this boundary, must land before OQ-20 merges] src/t2pw/vision/checks/consistency.py:200-202 counts only
   SBO:0000013 as a catalyst. Every other term goes to `derived` / `regs`. The kit does the same
   (`C:/t/oq/OQ-00a/src/t2pw/vision/checks/output_checks.py:501`, where anything that is not 0000013 is a "regulator").
   With SBO:0000284 transporters, `cross_format` reports false `catalyst_mismatch:pwml_vs_sbml` and `sbgn_regulatory_arc_missing`. The
   worker reproduced this with a synthetic transporter (`cross_format_with_synthetic_transporter_after.json`), and I confirmed it from
   the code. The kit also reads each link-written regulator modifier as a step regulator the drawing lacks: irinotecan goes from 36 to 47
   raw findings, urea from 1 to 5 (`kit_drawing_vs_sbml_after.json`, my recount).
   Why this does not block this diff: it is outside the boundary; `cross_format` is called only by the `run_checks` CLI
   (run_checks.py:58), not on the serving path; no study payload has a transporter today. It must be routed (OQ-00c, or a vision/checks
   grant) before OQ-20 brings transporters back.

3. [should-fix, product decision] src/t2pw/clean_model/export/sbo.py:13,46 and sbml.py:993: SBO:0000284 is not a participant-role term.
   OLS4 (checked today) gives its ancestors as SBO:0000241 functional entity, then SBO:0000236 physical entity representation, then
   SBO:0000000. It is a kind of entity, so putting it on a `modifierSpeciesReference` is a category error. That, and not "libsbml's list
   is incomplete" (RESULT section 3 item 5), is the real cause of warning 10708.
   Failure scenario: every transport with a transporter (OQ-20 brings them back) gets one 10708 warning, which breaks item 10's "0
   warnings except 80501/80601", and the reference carries an entity term in a role slot.
   Options for the PO:
   (a) SBO:0000019 on the reference, with `t2pw:role transporter` (already written). No warning, valid role.
   (b) SBO:0000284 as the transporter *species'* own `sboTerm`, with (a) on the reference.
   (c) Keep it as is and accept the warning.
   RESULT open question 2 should be rewritten with the correct reason.

4. [should-fix, report] sbml.py:484-492 `_reg_place`: on irinotecan, the four new regulator species (ketoconazole, lopinavir, ritonavir,
   sorafenib) take their only data placement, "blood state". That is a `gap_resolution` row whose origin is `inferred` and whose
   subcellular location is "cell", so the species land in compartment 'cell'. The drawing shows them in 'liver'. The kit now reports
   "the drawing shows it in 'liver'; the SBML has 1 species of it, in 'cell'" four times, where before it reported "drawn ... but has no
   SBML species" four times.
   The count is unchanged, but item 8 (same place as the drawing) is not met for these four species. The RESULT says "no new difference"
   and "each is the one species of its drug" and does not mention the mismatch. Put the mismatch in the RESULT and route it to the
   orchestrator for OQ-50/OQ-60: which of the two places is right is a place-model question, not this task's.

5. [nit] sbml.py:435-437: `annotationOnlyBecause` for a self-link (`es is et`, skipped at 323) gives the reason "the target is the catalyst
   or transporter of no written reaction". That reason is wrong for a self-link.

6. [nit] sbo.py:57: `clean_model.export` now imports `vision.diagram.render.icls`, which reverses the layering. The import is lazy and
   runs only for role words outside `ROLE_SBO`, so there is no runtime risk today.

7. [nit, provisional] sbml.py:1010-1015: the inferred-transport trigger (`provenance` label inferred, and `inferred_basis` / `basis`) is
   the worker's guess. OQ-42 has no branch yet. It must be aligned when OQ-42 names its field, as the RESULT says. On the study pathways
   it fires 0 times.

Checked and found sound:
- Boundary: the only source files changed are sbml.py, sbo.py and model.py. Tests: one new file and four existing files. No golden-seam
  file is touched. No cache, secret or `*quarantine_report.json` is in the diff, and there is no new dependency, network call or LLM call.
- Edited existing tests, each checked against its fixture:
  - test_clean_model_sbml: the fixture link "A inhibits EntX" now becomes a modifier (the old regulation rule).
  - test_vis30: `IdleProt inhibits EnzV` (fixture line 61) makes IdleProt a used species (the old regulation rule).
  - test_vis31: the counts gain `stoichiometryFromDatabase`, which brief item 1 requires.
  - test_vision_checks: string-match updates only. The modifier tag now has a child annotation, and the inserted regulator moved before
    the catalyst, which has the same meaning.
  None of these weakens an assertion.
- Stoichiometry comes only from the paper (needs a quote, otherwise `inferred`; model.py:401-413) or from the Rhea completion, joined by
  (side, slot) and guarded by `name_at_anchoring`. Every written coefficient names its source and accession. An unstated coefficient is
  omitted, never written as a default 1. Count on the 4 pathways: Rhea 11/0/76/8, paper 0, and each `stoichiometry` attribute matches
  its annotation state. The tests for this would fail at the base, because `_spref` there writes only paper-labelled refs and
  Ref.from_raw never gives that label.
- D-OQ1 label is not lost: every reference to a db-added species has `participantLabel="db"` on all four pathways (6/0/12/4 species),
  and each such species has `t2pw:dbAdded` with its accession. The `_confirmed` extension (bqbiol:is only when the record's ChEBI digits
  equal the row's `chebi_id`) is narrow and is backed by the record.
- Modifier roles: dedup is keyed on (species, term), so a catalyst that is also an activator gives two references; libsbml is silent on
  that. `role_sbo` reads role words the way the drawing's `icls` does. No duplicate (species, term) pairs appear on the 4 pathways. Every
  modifier carries `t2pw:provenance` and `t2pw:role`. The inferred BioX actor is labelled `inferred` (tested on a hand-made payload).
- The `[:1]` slices in sbml_layout.py at lines 204, 219 and 227 drop only a duplicate edge for one stated reference. On the 4 pathways
  `species_without_glyph` and `reactions_without_glyph` are both empty.
- libsbml (with units checks), my run: 0 errors on all four. The only warnings are 80501 (4/7/12/6) and 80601 (22/27/97/23). Output is
  byte-deterministic between two exports. This reproduces the worker's numbers exactly.
- Placement and identity logic for existing participants is unchanged: species counts are the same for biotin, urea and artemisinin,
  and irinotecan gains only the 4 regulators.
- KGML goes through `_Exporter._direction`, so it picks up the stated `reversible` consistently.
- ChEBI ids, checked in OLS4 today:
  - CHEBI:17242 is "dehydroascorbic acid", so it is not wrong for DHAA.
  - CHEBI:105985 is an aryl-piperazinyl urea, so it is wrong for irinotecan.
  - CHEBI:161315 is Cys-Glu-Gly, so it is wrong for SN-38.
  The worker's claim holds.

Focused tests:
- The haiku runner's job OQ70-r1 did not run. `C:/t/vis-runs/logs/oq/OQ70-r1.log` has been 0 bytes since 21:26 local. No process has
  OQ70-r1 on its command line, and the lock has passed to OQ-17-f1/f2, OQ-00c-f1, oq-kit and OQ-17-s1 without ever going to it. As of
  04:03 UTC, after about 40 minutes of waiting, `OQ70-r1.report.md` does not exist.
- Instead I read the worker's own logs on the code head 7c3eb348 (`--expect-tree C:/t/oq/OQ-70`), and the counts below are taken from
  them:
  - OQ70-f2, the 21 focused files: 380 passed, 1 skipped, BW_EXIT=0, 0 survivors.
  - OQ70-s1, suite2: SMOKE 511 passed; golden-seam 2/8/4/24; equivalence 8/14/6; vision 456 passed, 1 skipped; web 85 passed.
- These are not independent runs. A runner re-run is still owed before the merge.

Not checked:
- No paper stoichiometry or stated direction on real data: OQ-30 is not merged, so those paths are covered by hand-made tests only.
- No OQ-20 actor or transporter and no OQ-42 inferred transport on real data, for the same reason.
- The kit's other checks: `oq.sh` cannot run on this tree.
- Whether 'liver' or 'cell' is the right place for the irinotecan drugs.
