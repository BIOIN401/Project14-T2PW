# Job 72 review (869ce7a9 on 5cdac216): APPROVE WITH CONDITIONS. Do not merge before 1 to 4 are fixed. Rechecked at b5623a64: see the end.
Rerun by me: `tests/unit` 364 passed, 0 surviving. 79-row frame replay gives the coder's numbers: solid +9 found, +0 extra, 5 rows.
With split, promote, hold and orient added after the frame (5 rows): the same +9, so the found count holds.
My labels: dev124 5 right; pb4, pb7, pb11 (R00177) turned right; pb11 R00367 WRONG as written; pb18 net loss (below).
## High
1. `kegg.py:287-291`, reached through `kegg.py:143`. pb18: 7 enoyl reductions lose NADPH and NADP+ and keep a lone H+.
   Not a wrong merge and not KEGG: R04429 and R04430 both carry a cofactor. The old "keep what alternatives share" rule strips it,
   the module now writes the step first, and the map step then only joins as evidence (line 324). The saved ck69 run
   already has all 14 steps in the right direction with NADPH (orient turned them), so on pb18 this job only takes away.
   Rhea does not repair it: several ACP compounds lack ChEBI ids, and saved pb2, pb6, pb14 still end with the same lone H+.
   Fix: when alternatives differ only in currency, keep one whole equation, one with an organism gene first, and cite that reaction.
2. `kegg.py:271-273` (`dup`). An alternative route ends in a product the first module already makes, so its joining step is dropped
   with no note, even when the first module's step is only dashed. dev124 loses R04293 (PathBank has it), so the 5 new steps dead-end.
   Yeast lysine loses R00715, human heme R00830 (glycine to ALA), E. coli MEP R05884, Arabidopsis Phe R00691.
   Fix: for a module of the name, only a `stated` step counts as the duplicate.
3. `kegg_cpd.py:62` (`whole`). It judges only the steps `parse_module` could read. M00129's last line ("R03184+R00647,R10053") is not
   read, so human passes "Ascorbate biosynthesis, animals" without L-gulonolactone oxidase: 6 solid steps of a route human lacks.
   M00866 has no REACTION line and passes on nothing (E. coli, Arabidopsis); `_frame` then searches other names (line 199).
   Fix: need one judged step, and a gene for every ortholog-listed reaction that is on no route line.
## Medium
4. pb11 R00367 is solid as SAM -> SAH with no methyl acceptor (R00367 and R04858 share none). It must stay possible when the
   alternatives disagree on a non-currency molecule and only currency is left. Not built or measured by me.
5. RESULT.md: "14 turned, right" on pb18 is no gain (see 1). "None is a fault on our side" is wrong for 124-3: our step is
   NaAD -> NAD+ with no ATP and no nitrogen donor. 110-1, 111-3 and 123-3 are scorer cases, as said.
## Checked, no fault
Gate: 583 KEGG modules, 5 organisms, 127 admitted pairs read by title only: besides 3, just the C4 cycles for Arabidopsis (C3) are doubtful.
run["kegg"] is restored; its readers (run.py, backbone.py, kegg_papers.py) cope. Between check not reached. Job 71 names never get
extra modules. off_route demotes only paper-only steps. Orient keeps the new directions. Dropping b and c is right by their logs.
## Fixes 1 to 3 tried in a scratch copy (`fix/`, `patch*.py`), all 79 rows
Against base: +13 found, 0 extra (job alone +9). Cofactors back on pb1, 2, 4, 6, 10, 13, 14, 18 and caffeine. All 5 joining steps return,
human ascorbate and M00866 are rejected, 364 unit tests pass. Watch: pb4 R01056 and R01529 turn (same found);
pb7 gains R00734 tyrosine -> HPP with no acceptor (same fault as 4). Add a unit test for 3.
Lines: `t2pw_slim/` +40 -10, `tests/` +14. kegg.py 382. Rules kept, no names or ids added. `given and not given[2]` is used twice: name it once.
Live after the fixes: dev 124, pb36 4, 6, 7, 11, 14, 18; controls pb32, s_urea. PO decision: none.
## Recheck (b5623a64): APPROVE WITH CONDITIONS, one condition (A)
Rerun by me: `tests/unit` 369 passed, 0 surviving. Empty frame +13 found, -1 extra, 12 rows. Saved replay +6, 0 extra. Cofactor count 11, 18, 0: same.
1. Lone H+ is gone, and KEGG's enzyme genes choose right where they differ (G6PD, GAPDH, FASN, DPYD).
   A. **Must fix, `kegg_look.py` one_equation:** where the organism has a gene for both, the first listed wins, mostly NADH. pb13: KEGG's enzyme
      entry (EC 1.3.1.21) lists R01456 (NADPH) as its own reaction and R01451 (NADH) as "(other)". Worse than none here: with no cofactor
      Rhea adds NADPH (correct); with NADH written, Rhea adds NADPH as well and the step carries both pairs (`double.py`, saved pb13 step).
      A step the paper states keeps its own sides, so this bites when the frame writes the step. "Tetrahydrofolate biosynthesis", human,
      also gets NADH (DHFR). The reaction entry in hand cannot decide: same EC, same orthologs.
      Small general fix tried (`patch5.py`): on a gene tie, prefer reactions the enzyme entry does not list under "(other)". One cached
      request. 79 rows: only pb13 moves, to NADPH; folate gets NADPH; found and extra unchanged; 369 tests pass.
      Do not use "a reduction takes NADPH, an oxidation NAD+": tried, it turns G6PD and 6PGD on pb4 to NAD+.
      pb14 stays NADH: PathBank writes NADP(H) there, but KEGG lists both as the enzyme's own and Rhea adds nothing. Real and better than a lone H+.
2. Fixed. All five joining steps are back on my names. 3. Fixed: human ascorbate and M00866 are rejected. Leucine M00432 is now
   rejected too (unread lines); no loss against base.
4. Fixed and sound: over all 583 modules it cuts exactly one line, M00035 (SAM to SAH), and no good step. It is narrow: other
   half steps (M00027 GABA, M00017 methionine synthase) stay solid without their partner, as before this job.
pb4 R01529: neither right nor wrong. A reversible epimerase, in M00007's direction, against PathBank's; pb4 is still +2.
pb7 R00734: right direction, incomplete (no 2-oxoglutarate, glutamate), no gold step gained. Not blocking.
Lines against base: `t2pw_slim/` +89 -20, `tests/` +67. kegg.py 387, all files under 400. No names or ids added.

Note by the main session: condition A applied as db6ac6cc (the reviewer's `patch5.py`, plus a unit test). 370 unit tests pass on the merge.
