VERDICT: CHANGES
Reviewed: oq/OQ-41-consolidation, 5d797fbe..21776fb5. Own code of the round: 3dd1269b and 6bf6bb10 (`final_payload_reactions.py`, +30 / -5, one new test file). The rest of the range is the already approved oq/integration (793e0e3c).
Reviewer: independent delta review 6 (Opus), 2026-12-12. R = src/t2pw/service/final_payload_reactions.py.
Scripts and output: C:/t/vis-runs/scratch/oq/OQ-41/rv6/ (find, scan, syn, words, art, real2, rule, rev; folds_plain.json and folds_anchor.json hold every fold with both quotes).

The case that asked for the round is solved, and every fold on real data is right. The guard for "a separate route" is too narrow: it lets the exact cases through that the ruling forbids.

Findings

  [BLOCKING] 1. R:1289 `_SEPARATE_ROUTE`, used at R:1514: a step whose own quote says it is uncatalysed, or done by an unknown or another enzyme, is folded into the named enzyme's step.
    I ran 27 such sentences beside a CYP3A4 row (`syn.py`): 4 stay apart, 23 fold. Among the 23:
      - American spelling: "an uncatalyzed reaction", "a non-catalyzed reaction". The expression knows only "-ys-". Also "non-enzymatic" written with the typographic hyphen or dash.
      - "by auto-oxidation", "without any enzyme", "in the absence of enzymes", "does not require an enzyme", "by chemical hydrolysis".
      - Nothing at all looks for an unknown or second enzyme: "by an unknown enzyme", "by an as yet unidentified oxidase", "by another enzyme", "CES1 converts irinotecan to M4", "by a CYP3A4-independent pathway".
    Two cases with sentences from papers we have (`real2.py`; the combination of rows is mine, no saved run contains it):
      - Artemisinin, PMC12022088, abstract: "DHAA converts into antimalarial drug artemisinin (ART) by auto-oxidation". The saved run art-h1 has an enzyme row "AaDHAADH reaction (DHAA to ART)"; other saved runs name the
        enzyme-less row "DHAA auto-oxidation to ART". Put together, one row is left, and drawing and SBML both show AaDHAADH as the catalyst of the auto-oxidation. The only true row is gone.
        Today's rows are saved only because they happen to quote another sentence of the paper ("can spontaneously oxidize").
      - PMC10055903: phosphorylation of external ManNAc "is not conducted by MNK but by a yet unknown sugar kinase". Beside "MNK phosphorylates ManNAc" it is folded: drawing and SBML say MNK does it.
    The old code kept all of these apart, so the round brings the error in. The enzyme-less row's quote survives in `evidence_quotes`, but it then contradicts the step it is attached to.
    How to close it. More words alone will not do: my own wider expression (`rule.py`) still missed "autoxidation", "CES1 converts ..." and "FMO3 also converts ...", and it wrongly stopped two correct
    lipid A folds (the caption says "committed enzyme" and "other enzymes"). A closed rule works on the data: fold only when the quote of the enzyme-less row is the same sentence as a quote of the enzyme row
    (one contains the other). Otherwise keep both and flag. All 12 real folds below pass that rule. Keep the word guard on top, with both spellings, the typographic hyphens, auto-oxidation and "unknown / unidentified", for
    a single sentence that states both routes.
    Cost: a plain other sentence ("M4 is formed from irinotecan") then stays as a flagged duplicate, and the worker's fold test has to use the real quotes. If the orchestrator wants that fold kept, the minimum is the word guard
    above plus "the quote names a protein of the payload that is not an enzyme of the kept row and does not name one that is".

  [should-fix] 2. R:1431-1445 `compat`: cofactors are not compared. "irinotecan + NADH -> M4" without an enzyme folds into "CYP3A4: irinotecan + NADPH -> M4", and the step then consumes NADPH and NADH. The ruling says the participants are the
    same. `merge_duplicates` has the same looseness, but there both rows have an enzyme or neither has. No real case: in the two real folds with unequal cofactors (LpxH, LpxK) one side only lacks them, which is right to fold.
  [should-fix] 3. R:1520: `no_enzyme_could_fold_into_several` is written on the row but not in the stage report (`self.flagged` is not touched), unlike every other flag of the stage. 0 real cases.
  [nit] 4. A stated `reversible: false` on the enzyme-less row does not reach the kept row (it stays in the quarantine record). The SBML is the same with and without it. Not new: the older merges do this too.
  [nit] 5. R `pending()` still compares the "has an enzyme" field, so a pair that only waits for the state merge (OQ-50) is not listed when one side has no enzyme.
  [nit] 6. test_oq_41_fold_enzymeless.py: the "place" and "state" cases of the parametrised test are the same case.

Every fold the round adds. 1,185 different saved payloads (18,681 files, 8,638 reactions, 377 enzyme-less rows in the count), stage on, with the fold and with the fold disabled.
16 folds in 8 payloads, 12 different ones. The same 16 with Rhea anchoring on. No `several` flag, no error.
  1, 2    irino-h1 (two copies): M4, NPC into CYP3A4/5. Paper: "CPT-11 undergoes CYP3A4/5-mediated oxidation to APC ... This oxidative route yields additional minor metabolites, including M4 and NPC". Both rows quote the
          same sentence. Right.
  3 to 6  irino-f1, two versions of the file: "Oxidation of irinotecan to M4 / NPC". Same sentence. Right.
  7, 8    irino-d1: "CPT-11 to M4 / NPC". Same sentence, CPT-11 is irinotecan. Right.
  9       lipid A, PMC12444477: "lipid IV A -> Kdo-lipid IV A" into WaaA. "WaaA adds a number of Kdo residues". Right.
  10      same paper: "Kdo-lipid IV A -> Kdo-lipid A" into LpxM + LpxL. "sequentially acylated by LpxL and LpxM to finally form Kdo-lipid A". Right.
  11      same paper, another run: LpxH, "removal of UMP by LpxH, LpxI, or LpxG depending on the organism". The state is E. coli, where it is LpxH. Right; UMP is added to the kept step.
  12      same run: LpxK, "phosphorylated by LpxK to produce lipid IV_A". Right; ATP and ADP are added.
  In 9 and 10 the enzyme-less row has no state and the enzyme row has "E. coli cytoplasm". The stage reads a missing state as the payload's first one, as before this round.

The other questions
  Lost in the 16 folds: no participant, enzyme, quote, place or direction (checked in the script for each fold). No fold had a reversible flag on either side. Regulators are references by name and were not changed by the round.
  Twice: the second run changes nothing in all 1,185 payloads, with anchoring off and on, and in all hand-made cases.
  Switch off: 0 of 1,185 payloads change.
  Drawing and SBML: checked on irino-h1 and the lipid A run. The folded rows disappear from both, the kept rows have the same enzymes in both, and the kit's `duplicate_step` errors on M4 and NPC are gone. The two agree in every case I ran,
    also in finding 1, where both are wrong.
  Remaining M4 / NPC pair in irino-h1.stage1 without the kit's cache ("irinotecan" beside "irinotecan (CPT-11)", both with enzymes): name matching, not this round. With the cache the worker's 12 -> 6 stands.

Tests: my queue job OQ-41-rv6, pinned, on 21776fb5: fold_enzymeless, consolidation and alternatives = 100 passed, 0 surviving processes. None of them covers finding 1.
  `git merge-tree --write-tree HEAD` with oq/integration (793e0e3c) and oq/train-1: no conflict. No golden-seam file, cache, secret or quarantine report in the two commits.
  RESULT section 18 matches the code and says itself that "no separate route" is only approximated; finding 1 is the size of that gap.

Not checked: SMOKE, golden, vision and web suites, the kit, a rendered picture (I read the drawing model), live runs. About a third of the payloads have no source text beside them; for those I judged the folds on the quotes in the rows.
