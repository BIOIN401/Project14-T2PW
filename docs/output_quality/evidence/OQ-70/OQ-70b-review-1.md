VERDICT: CHANGES

Review 1 of OQ-70b, diff `7333dfc6..c4bd604f`, branch `oq/OQ-70b-agree`. Read-only review; no source or test edited.
Counts: 1 blocking, 5 should-fix, 5 nits.

The SBML the branch writes for the kit pathways is right: every link modifier agrees with a drawn link in sign, target, place and step. What is not
right is the checker. It now accepts a link modifier without reading the modifier itself, so it no longer guards the thing this task is about.

Proof on real data (`review/strip.py`, real `served.sbml` of `oq-70b`, `drawing_vs_sbml` errors):

| pathway | link modifiers | as served | all link modifiers REMOVED | all SIGNS FLIPPED (inhibitor <-> stimulator) |
|---|---|---|---|---|
| irinotecan | 14 | 32 | 32 | 32 |
| urea cycle | 3 | 1 | 1 | 1 |

## Blocking

**B1. `src/t2pw/vision/checks/output_checks.py:570-584`: a link-written modifier is accepted on its label alone.** `ok` (line 580) compares the
`t2pw:interaction` annotation row with the drawn link. It never compares the modifier's own `sboTerm`, or its own place, with the drawn link. Line 581 then
discards (molecule, place) from the step's regulators, which also discards any other reference of that molecule there. The regulation-links check
at the end reads the annotation rows only, so nothing else catches these. Cases that should fail and pass (`review/probes.py`, output `probes.txt`;
all four gave an error at 7333dfc6, though only because that checker rejected every link modifier):

- 2a, wrong sign: drawing `Drug -| EnzX`, SBML modifier of Drug on r_1 is SBO:0000459 (stimulator) instead of SBO:0000020. 0 errors.
  A model reader uses the sboTerm, not our annotation, so this is an inhibitor served as an activator.
- 5b, wrong place: Drug is a participant in cytoplasm and in periplasm, the link is drawn in cytoplasm, the modifier points at the periplasm species.
  0 errors. (A link-only regulator in the wrong place is caught, by the "molecules" check: case 5a.)
- 6a, unlabelled extra: r_1 carries the link modifier plus a second, unlabelled stimulator reference of Drug that the drawing does not have. 0 errors.
- 7, two links between one pair (`Drug -| EnzX` and `Drug -> EnzX`), one of the two modifiers missing. 0 errors.

Fix, small: in the loop, compare the effect of the reference's `sboTerm` with the drawn link's effect, compare its place with the place of the drawn link
end (edges `act` / `inh` of the geometry, and of `geometry["full"]` when the links are hidden), and take out only the references that carry
`t2pw:regulation`, not the (molecule, place) pair. Case 7 needs S1. One test per case. The RESULT's "Nothing was silenced" (section 14) is then true; today it is not.

Cases that do fail correctly: link in the SBML but not drawn (1), wrong sign everywhere (2b), written with the catalyst term (2c), wrong target step (3),
link-only regulator in the wrong place (5a), another molecule's reference carrying the link label (6b).

## Should fix

**S1. The stated gap (an omitted link modifier is not detected) is not acceptable; it needs a check.** Same file, same block. Our rule is agreement on every
regulator, and the table above shows all 14 irinotecan modifiers can vanish with no finding. The RESULT's reason, "the drawing cannot tell paper from
inferred roles", is wrong: the drawing model carries it (`drawing_model.py`, `x["provenance"] = _prov(actor)`; urea dm reaction 13 reads CPS1 `inferred`, OTC none).
Check: for each drawn activation / inhibition link whose target is a drawn, not inferred, catalyst of a step, the SBML step has that regulator with that
effect, unless the link's row says why not (`annotationOnlyBecause`, or S3's list). My independent version of it (`review/real.py`) finds exactly one
absence on the two pathways, urea r_13, which is the intended omission.

**S2. New false alarm on correct output.** `output_checks.py:581`. A molecule stated on the step as activator (drawn onto the step) that also inhibits the step's enzyme
through a link: the SBML correctly has two references (0000459 and 0000020), the discard removes both, and the checker says "regulator 'Drug' is a regulator
in the drawing but absent in the SBML (r_1)". 0 errors at 7333dfc6, 1 now (case 8b). The B1 fix (remove only tagged references) cures it. Not seen in the kit data.

**S3. The omission is not recorded when the link is written on any other step.** `sbml.py:1086` (`why = None if rxs else ...`). The change says it records why; it does so only
when the link is written nowhere. On real data the partial case is the only one that occurs: urea r_13 (the case this task was opened for) has
`modifierOn="r_2 r_8 r_12"` and no word about r_13. The same silence: irinotecan (ketoconazole, sorafenib, ritonavir to CYP3A4), enterobactin (2,3-DHB to
isochorismatase), lipid-a ((p)ppGpp to LpxA). Keep the skipped reaction ids, not only the link index, and write them (for example `notOn="r_13"` plus the reason).
Also now untrue, and shipped in every file: the model note at `sbml.py:1185` and the `t2pw:interactions` note at `:1163-1164` still say the link is written on
"each such reaction". Comment at `:1084`, same.

**S4. Wrong reason for a target that is both a transporter and an inferred catalyst.** `sbml.py:1089-1091`: the transporter reason is tested first and says "the target is the transporter of a
transport and of no reaction". Before this diff that was true, because any catalyst gave a modifier. Now it is false when the enzyme is an inferred catalyst of a
reaction (case 11). Test `j in self.ix_inferred` first.

**S5. A link whose target is only ever an inferred catalyst leaves its regulator with no species, while the drawing still draws it.** `sbml.py:873-875`. Case 9: the
checker then reports "molecule Drug | drawn in 'cytoplasm' but has no SBML species"; at 7333dfc6 the species existed. The file is valid (libSBML 0 errors), no orphan species is left, and
the regulator is listed under `t2pw:unusedEntities`. So omission is consistent inside the SBML but breaks agreement with the drawing on a participant. It does not occur in
the 18 payload files I swept (`review/sweep.txt`), so it is not blocking, but the RESULT must state it and the product owner should rule: write the modifier labelled `inferred`
(OQ-70 round 2), or omit it. I found no such ruling in PO-CHOICES.md.

## Nits

- N1. `tests/test_oq_70_sbml_completeness.py:254`: the name still says "a regulator the data places once keeps its place", the assertion now says the opposite. Rename. The old rule it
  covered (`_reg_place` with no default place, `sbml.py:511-515`) now has no test; my case 13a-placed shows it still works.
- N2. `tests/test_vision_checks.py:177` and `:194` still say heme is the inhibitor of "both ALAS2 steps".
- N3. A link, or a first state, whose state names no place: the drawing shows the regulator in a box named after the state ("nowhere"), the SBML in another compartment (cases 13a, 13b). Not
  new in this diff, but the new docstring of `_reg_place` promises the drawing's place. OQ-50 territory.
- N4. `sbml.py:13-18` and the `_regulator_mods` docstring still describe the "weaker of the two" label; a role can no longer contribute `inferred`, only `paper` or `unknown`. An actor labelled
  `database` with a non-paper lineage origin reads as `inferred` and is dropped, and without a lineage it reads `unknown` and is written (cases 12, 12b): by D-OQ1 a database-given catalyst is allowed, so it
  should not depend on that.
- N5. The SBGN consistency check cannot show an SBGN arc on a step the SBML now skips: `consistency.py` excuses an extra arc when any link explains it. Known by design, worth a line in the RESULT.

## Answers to the six questions

1. Yes, it hides real disagreements: B1 (wrong sign, wrong place when the molecule has two places, unlabelled extra, one of two links). The omission gap needs a check: S1.
2. Consistent in the SBML body: no modifier, no orphan species, no layout reference without a species, libSBML 0 errors in all probe cases, one caller only (`reaction_el`); the KGML export builds an `_Exporter` but uses none of the changed functions. Not consistent
   in the annotation (S3, S4) nor with the drawing when the link has no other step (S5). Layout: a link modifier never had a species reference glyph, so nothing changes there.
3. Legitimate, none is a weakening. (a) Act1 now in cytoplasm: that is where the drawing draws the link end (checked with the same setup, case 13c-placed, 0 errors). (b) no modifier on `rInf`: follows
   from the new rule, and the paper and mixed steps keep their assertions; it depends on the S5 ruling. (c) 2 to 1: in the run39 fixture ALAS2 is `extracted` on step 1 and `inferred` on step 2; still an exact count.
4. Yes. I called the six test functions directly on `C:/t/oq/train` (7333dfc6): 6 fail, each at its own assertion; on this branch 6 pass (`review/calltests.py`). Matches `B70-old2.log` (6 failed) and `B70-f2.log` (518 passed).
   The two negative tests fail on the old tree only because the message text is new; the old checker did report an error there.
5. Boundary clean: two source files, three test files, the RESULT. Nothing under `pwml/`, `pipeline/`, the renderer or the SBGN export; no golden-seam file. I did not compare PWML bytes.
6. Real output, `oq-int0` against `oq-70b`: all four SVG styles and `final_payload.json` are byte-identical on all four pathways; participants of every reaction are equal. Irinotecan gains 14 inhibitor references
   (r_2, r_3, r_4, r_6, r_7) and 4 drug species, all in 'liver' as drawn. Urea gains N-acetylglutamate as stimulator on r_2, r_8, r_12, in the drawn place. Biotin and artemisinin: no change in
   species or modifiers. Regenerated SBML equals `served.sbml` for both pathways. 36 to 32 (irinotecan) and 1 to 1 (urea) confirmed.

## What I ran, and what I did not

Scripts and output in `C:/t/vis-runs/scratch/oq/OQ-70b/review/`: `real.py`, `wire.py`, `strip.py`, `probes.py` (both trees), `sweep.py`, `calltests.py`, `fix39.py`.
No pytest run of my own: `OQ50-WANTS-LOCK` was present, which forbids queueing; I read the existing logs and called the six tests directly. SMOKE and the golden-seam suite have not been run on this branch by anyone (the RESULT says so); they are owed on the merge result.

Rule slip of mine: one command ended in `python -I -` (forbidden form). It hung on stdin. I found the pair by command line and start time (55212 and its child 54984), stopped 54984, the parent then exited by itself, and I checked that none is left. It touched no file and did not hold the lock.
