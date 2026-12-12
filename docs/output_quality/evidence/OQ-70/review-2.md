VERDICT: APPROVE
Reviewed: oq/OQ-70-sbml c48ff178..3bc8228f (code head 25fd3ed5; 3bc8228f is docs only)
Reviewer: fresh independent (Opus), read-only; review 1 read only after forming this view. My own scripts and outputs:
`C:/t/vis-runs/scratch/oq/review-OQ-70/rv_export.py`, `rv_consist.py`, `rv_probe.py`, `rv_glyph.py`, `rv_compare.py` (bounded_run, exit 0,
0 survivors each); base tree for comparison = `git archive c48ff178` of src/ and reference/ under the same scratch dir.

Findings (most severe first):
1. [should-fix] src/t2pw/clean_model/export/sbml.py:1152-1153, 1174 (also comment 1074-1075, docstring 859): the model notes and the
   `t2pw:interactions` note tell the reader "a signed link whose target catalyses or transports in a written reaction is also a modifier on
   each". Since round 2 no regulator is written on a transport (transport_el 1035-1037). Failure scenario: irinotecan replay payload with a
   transporter on each transport plus "X inhibits <transporter>" (my `headT/irinotecan/rv.sbml`): the model notes promise an inhibitor
   modifier on the transport, the transport has none, only `annotationOnlyBecause` on the link says otherwise. Fix: drop "or transports"
   from the three texts (and "(or transporters)" in the docstring).
2. [should-fix, product decision; not blocking] sbml.py:1035-1037, 1076-1080, the round-2 side effect. A regulator of a transporter is now
   written nowhere in SBML core; an SBML-only reader again sees no inhibitor of a transporter (the brief's Defect, bullet 4), which will
   matter once OQ-20 brings transporters back (drug pathways: inhibitors of ABC/SLC transporters). Versus base nothing is lost (base wrote no
   link regulator at all) and every such link stays in `t2pw:interactions` with `annotationOnlyBecause`, so it is not lost silently. But the
   stated reason is half right: the drawing also draws enzyme-target links entity to entity, yet those ARE written on reactions; the real
   reason is the SBGN exporter's missing transport arc (cross_format `sbgn_regulatory_arc_missing`). Also, when the target catalyses a
   reaction AND transports, `modifierOn` lists the reactions and nothing says the transports were skipped. RESULT 11.5 Q8 states the gap
   honestly; the PO should choose (a) keep as is, or (b) write it and have consistency.py (now in boundary) treat a missing SBGN arc on a
   transport as a known class-b difference.
3. [nit] tests/test_vision_checks.py: the three PO-requested transporter tests went into an existing file outside `tests/test_oq_70_*.py`.
   Reasonable (they reuse its fixture) and inside the spirit of ruling (2); recorded for the boundary gate.
4. [nit] sbo.py:58 still imports `vision.diagram.render.icls` (layering reversal, round-1 nit 6, recorded not fixed in RESULT 11.4).
5. [nit] sbml.py:42 `_RANK` ranks `db` with `unknown` (0): a paper link onto a db-labelled catalyst would give a regulator
   `t2pw:provenance label="db"` with no accession. Unreachable from payloads today (entity_label yields paper/inferred/unknown only).
6. [nit] RESULT section 3 intro (line 28) still describes SBO:0000284 and a `TRANSPORTER` constant; the supersede note at line 3 does not
   cover that paragraph.
7. [pre-existing, outside boundary, report] clean_model/vocab.py reads "allosteric activation" as `other_unsigned` while render.icls draws
   it as an activation: urea i_2 (NAG -> "CPS1") is drawn as activation, annotation-only "no sign" in SBML. Harmless on urea (i_1 carries the
   same NAG -> CPS1 activation) but a drawing/SBML sign disagreement on other papers. Route to the orchestrator.

Round-1 findings re-checked on the code and on data:
- R1-1 (blocking) FIXED: `_regulator_mods` labels weaker(link, catalyst role), strongest over routes. urea r_13 NAG modifier now
  `inferred` with targetRoleLabel="inferred"; three CPS1 steps `paper`. Test fails on old logic (paper everywhere).
- R1-2 FIXED under PO ruling 2: consistency.parse_sbml `is_cat` = SBO:0000013 or `t2pw:transporter`. My cross_format on the 4 pathways,
  plain and with a synthetic transporter on every transport: head class sets == base class sets on all 7 runs (no new class; the remaining
  catalyst_mismatch:*_vs_sbgn with a transporter is on base too). Kit output_checks.py still reads it as a regulator (OQ-00c, not in scope).
- R1-3 FIXED under PO ruling 1: transporter = SBO:0000019 + `t2pw:transporter`. My probe, libsbml 5.21.1: SBO:0000284 as species sboTerm
  -> 10713 (on 3 different species terms), as modifier sboTerm -> 10708; so the annotation route is what the ruling requires.
- R1-4 reported, not changed (RESULT 11.3, Q9): irinotecan's 4 drug regulators in `cell`, drawing in `liver`; still true in my run.
- R1-5 FIXED (self-link reason + test). R1-6 open (nit 4). R1-7 provisional OQ-42 trigger, unchanged.

Checked and found sound:
- Boundary: sbml.py, sbo.py, model.py, consistency.py (PO-widened), tests/test_oq_70_sbml_completeness.py + 4 existing test files. No
  golden-seam file, cache, secret, *quarantine_report.json, new dependency, network or LLM call.
- Edited existing tests: test_clean_model_sbml (fixture link now an inhibitor modifier), test_vis30 (IdleProt now a used species),
  test_vis31 (count dict + notes gain stoichiometryFromDatabase), test_vision_checks (tag no longer self-closing; regulator inserted before
  the catalyst). All old-rule or mechanical; none weakened.
- Stoichiometry only from paper (stated_stoichiometry with a quote, else `inferred`, model.py:401-413) or the Rhea completion slot guarded
  by name_at_anchoring; never a default 1. My run: rhea 11/0/76/8, paper 0, every written attribute has source paper|rhea (0 bad).
- Identity/place logic for existing participants unchanged: species (name, compartment) sets and every reaction's participant refs are
  identical to base on all 4 pathways; only irinotecan gains its 4 regulator species. `_confirmed` extension is narrow (record ChEBI digits).
- libsbml on the 4 replay payloads (OQ-40 replay_r6), my export through G.generate: 0 errors; warnings only 80501 (4/7/12/6) and 80601
  (22/27/97/23); 10708 = 0 and 10713 = 0 on all four, with and without output stages, and with synthetic transporters (irinotecan: 6
  SBO:0000019 transporter modifiers, 0 10708). Caveat: the study payloads carry no transporter, so 10708 = 0 is vacuous without the synthetic.
- Every modifier carries t2pw:provenance (0 missing on all runs). Glyphs: 0 species / 0 reactions without a glyph on all four (head, synth).
- RESULT doc matches the diff and states what failed and what is unverified (except nit 6).

Tests: the haiku runner's job OQ70-r2 never ran. `C:/t/vis-runs/logs/oq/OQ70-r2.log` has been 0 bytes since 22:25 and no process carries
OQ70-r2 on its command line. `OQ70-r2.report.md` still did not exist after I waited from 22:32 to 23:33 local. The lock went to other jobs
(oq41-s1, oq-kit, rev17) during that time. NOT INDEPENDENT, taken from the worker's own logs on 25fd3ed5: OQ70-f3, the 21 focused files:
386 passed, 1 skipped, BW_EXIT=0, 0 survivors. OQ70-s2 (suite2): SMOKE 511 passed; golden-seam 2/8/4/24; equivalence 8/14/6; vision 459
passed, 1 skipped; web 85 passed. A runner re-run is still owed before the merge. (This is the same failure mode as OQ70-r1 in round 1.)

Not checked: OQ-30 paper stoichiometry/direction and OQ-42 inferred transports on real data (not merged; hand-made tests only); OQ-20
actors on real data; whether 'liver' or 'cell' is right for the irinotecan drugs.
