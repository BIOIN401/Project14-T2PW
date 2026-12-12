VERDICT: APPROVE

Review 2 of OQ-70b, round diff `f5edab07..d5a992b4`, branch `oq/OQ-70b-agree`. Read-only: no source or test edited, nothing committed.
Counts: 0 blocking, 3 should-fix, 7 nits. The approval is for the code. The focused run, SMOKE and the kit on this head were still queued when I
finished (`B70-f3.log` empty, no `oq-70b2`), and I ran no pytest; the merge still needs them.

The delivered SBML is right, and the checker now guards it. The should-fix items are about the checker and one claim in the RESULT; none changes a
served file and none fires on a saved real payload. S1 is two lines and I would take it before the merge.

## Blocking

None.

## Should fix

**S1. New false alarm, introduced by this round, on correct output.** `src/t2pw/vision/checks/output_checks.py:611-634`. A molecule stated on the step as inhibitor that
also inhibits the step's enzyme through a link (same sign). The exporter writes one reference for (species, term) (`_modifier`, the `seen` test), and it is the
step's own, without `t2pw:regulation`. The omission check accepts only tagged references, so it says "regulation link 'Drug' (inhibition) is drawn onto a
catalyst of this step in 'cytoplasm'; the SBML (r_1) has no such modifier", while the SBML has Drug as SBO:0000020 on r_1 and the link row says
`modifierOn="r_1"`. This is case 8 of review 1's own `probes.py`: 0 errors in round 1, 1 error now. Same for activator + activates (`probes2.txt`, case F).
The new S2 test covers only opposite signs. Not seen on real data: 28 saved payloads have a step activator or inhibitor, none raises it (`kreg.txt`).
Fix: an untagged, non-catalyst reference whose own (molecule, effect, place) is in `want` also counts as `got`. One test.

**S2. The omission check believes any reason the SBML gives.** `output_checks.py:629-631`. Any non-empty `annotationOnlyBecause` excuses the missing modifier, also a reason the drawing contradicts.
Real irinotecan (`hole.txt`): untouched 32 errors; 14 link modifiers removed 46; the same 14 removed and each row marked "only an inferred catalyst" **32**.
So if the inferred rule of this branch ever misfires, the checker is silent. `want` already leaves out inferred catalysts, so the only reason that can be true
there is "the link has no sign" (urea's "allosteric activation" link). Fix: excuse only a row whose `sign` is `unsigned`. Review 1 asked for the wider
excuse, so this is not the author's miss. `notOn` is parsed (`not_on`, line 541) and never read; either compare it or drop it.

**S3. RESULT section 15, row S5, claims more than the code does.** It says "a drawn regulator is never missing from the SBML". True when the target is an inferred catalyst (the
case of the ruling). Not true for a link with no sign, a target that is only a transporter, or a target that catalyses nothing (`probes2.txt`, cases C, D, E): no species, and the kit reports
"drawn in ... but has no SBML species". Real regulators affected today: lipid-a (palmitoyl-CoA, fatty acyl-CoA synthetase), coenzyme-a (CymR, CysK), enterobactin (Fur, EntC),
ent-item6 (Fur), ifn_lambda (one complex), chlorophyll (19). In the four study pathways none (urea's CPS1 is a link target). It is old behaviour,
asserted by `test_a_link_with_no_sign_or_with_a_target_in_no_reaction_stays_an_annotation_only`, and section 13 hands it to OQ-50 ("draws every link end"). If the ruling means
*every* drawn regulator, it is not met until OQ-50 merges; the RESULT must say so.

## Nits

- N1. Two readings of "inferred". `sbml.py:986` compares the raw word (`== "inferred"`) and needs *every* statement of the enzyme on the step to be inferred; `drawing_model.py:92, 470-478` folds case and keeps the *first* statement.
  They differ for "Inferred" (case B) and for two entries with different words, inferred first (case A): modifier written, checker says not drawn. Real payloads
  do state almost every enzyme twice (`enzymes` and `modifiers`), but in all saved payloads I swept the two words are equal (`prov2.txt`, 0 differences).
- N2. Shipped text "where the paper states that catalyst" (`sbml.py:1172, 1193`; also 15, 990) is untrue for a catalyst a database gave, which is written too (N4 of review 1). "where the catalyst is not only inferred" is right.
- N3. `_regulator_mods` (`sbml.py:866`): annotation still says 2-tuples, the code takes 3.
- N4. Review 1's N3 (a state that names no place) now gives 3 errors instead of 1 for one real disagreement (cases 13a, 13b). Noise only; OQ-50.
- N5. Older gap beside the task: the sign of a regulator stated on the step itself is still not compared. A stated activator written as SBO:0000020 gives 0 errors (`hole.txt`, case 2), because `_sbml_steps` keeps only the role "regulator". Worth a row for the kit owner.
- N6. A link modifier reached through two targets on one step names only one of them in `t2pw:regulation`; the checker matches by (source, effect, place), so a wrong or lost second target shows only in the link row. Old behaviour.
- N7. Section 15 gives no test run for this head; add the log names when they exist. The two code commits have the same title.

## Answers

1. **Review 1 closed: yes.** B1: rerun on the real outputs, errors as served / removed / flipped: irinotecan 32 / 46 / 60, urea 1 / 4 / 7 (RESULT numbers confirmed).
   I also changed one modifier at a time on real data (removed, flipped, moved to a species in another place, unlabelled extra of the other sign): 56 of 56 on irinotecan, 12 of 12 on urea raise the count
   (`real2-*.txt`). Two places, two links of a pair, wrong step, another molecule's reference: all raise an error (`probes.txt`). S1 closed (hole: S2 above). S2 closed for the case it named (mirror case: S1 above).
   S3: urea `notOn="r_13"`, irinotecan `notOn="r_4"` for ketoconazole, sorafenib and ritonavir. S4 closed (case 11). N1, N2, N4 closed.
2. **S5 ruling met for its case, checked on real data.** Irinotecan with every enzyme marked inferred, in memory, full route (`s5real2-irinotecan.txt`): 0 link modifiers, the 4 drugs keep their species in the drawn place, `notOn` and the reason on all 8 links,
   libSBML 0 errors (34 warnings, same as untouched), drawing_vs_sbml unchanged at 32.
3. **Broken by round 2: only S1 above.** Biotin 2, artemisinin 65, irinotecan 32, urea 1: old and new checker give the same findings on the new SBML; the same on 9 showcase pathways, 5 `final_mapped.json` runs and the 28 payloads with step regulators.
   Layout for a species with no reaction: each of the 4 has a species glyph, the role "compound" and a render style; no dangling reference, no double id, no strip. cross_format gives the same failures before and after.
   Callers: `_regulator_mods` one caller, `_link_modifiers` and `_drawn_links` only `drawing_vs_sbml`, `rxrec` read by `sbml_layout.py` only (tuple shape unchanged), no reader of the old `ix_inferred` left.
4. **Tests legitimate.** Round 2 edits in older tests are one rename and two comments; no assertion is weaker. In `test_oq_70b_agree.py` one old assertion changed "no such link onto a catalyst of this step" to "no such link", following the new message. The 11 new tests all fail with the two
   source files of f5edab07 and pass on the head (`callt-old.txt`, `callt-new.txt`; called as plain functions).
5. **Boundary clean.** Round: 2 source files, 3 test files, the RESULT. Whole branch against `oq/integration`: 5 source files in `clean_model/` and `vision/checks/`, 6 test files; nothing under `pwml/` or `pipeline/`, no golden-seam file, no cache, no quarantine report. I did not compare PWML bytes.

Scripts and output: `C:/t/vis-runs/scratch/oq/OQ-70b/review2/` (`probes`, `probes2`, `strip-*`, `real2-*`, `sweep2-*`, `s5real2-*`, `kreg`, `hole`, `prov2`, `callt-*`). `s5full.txt` is a failed attempt (the gate refuses a toy payload);
`s5real-*.txt` is a first version that changed only the `enzymes` list and shows N1, not S5. Every run went through the bounded wrapper, 0 surviving processes.
