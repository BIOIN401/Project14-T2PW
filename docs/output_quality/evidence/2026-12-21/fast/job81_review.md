# Job 81 review: APPROVE WITH CONDITIONS

Commits 9d2b1a4c and 7559ff4c, base d28f029f. Merges into dfbec760 with no conflict and no shared file (merged tree not unit tested).
Lines: `t2pw_slim/` +22 -2, `tests/` +19 -2. Unit tests 374 passed, 0 survivors. No file over 400 lines, no `t2pw` import, no mocks, no names added.
My recount of the saved replays: solid found 863 to 866, solid extra 1022 to 1019, dashed extra 1505 to 1509. No solid step added or lost. Same as the report.

## Conditions (all small)
C1 MEDIUM `lookup/pathbank_local.py:105`. The one-letter rule fixes "e-" and misses its siblings. Two general rules cover them, both tried on all 98 rows (`rule2.py`), no score moves:
  a. A short symbol (key under 4 characters and `compounds.guarded(name)`) decides only when a longer name of the same compound hits the same PathBank row, or the row holds that exact L-/D- form.
     It corrects or removes 12 wrong ids: tetrahydrofolate and THF had tetrahydrofuran, enterobactin had norethindrone, sphingomyelin had streptomycin, dehydroascorbate had docosahexaenoate,
     D-arabinose had arachidonate, creatine "Cr" had chromium. It loses 3 right ones (Kdn, N2 and NH3 with subscripts; calling guarded on the NFKC name should save the last two, not tried).
  b. A stated L-/D- or (R)/(S) refuses a row whose names carry only the opposite form. It changes 4: d-aspartate and D-Asp lose the L row, D-Ser and D-Proline get their own D row. All right.
  Keep the one-letter line ("e-" is not guarded). Import `guarded` inside the function if there is a cycle. Lost charge signs are no wider fault: H+, K+, O2- and Co2+ hit several rows, so they get no id by name.
C2 LOW `llm/agent_tools.py:189`. `cids.update` lets the last reaction read win. In 8711 cached KEGG reactions 9 names have two C numbers (Phenol, Hydroquinone, D-Fructose and others).
  Fix: on a conflict store "" so no id is set. One line. No replayed id was wrong because of this.
C3 LOW `lookup/compounds.py:306`. `remerge_same_ids` joins evidence but drops the KEGG id, so 5 records (dev102 UDP-Gal, s_aba, s_ketone, s_thiamine twice) cite a C number and have no `kegg`.
  Fix: `keep.kegg = keep.kegg or c.kegg`. This can open KEGG gates, so replay those 4 rows. If a step goes wrong there, leave C3 out.

## Answers
1. Ids: sound. 251 is dev24 plus fresh24; all four sets have 510. Against KEGG's full compound list, not only 25: no id sits on a wrong compound.
   Where ChEBI lists a KEGG id, 448 agree and 2 differ. The 2 are "Alcohol" and "Ubiquinone": KEGG now says the class, but the same records still carry ethanol and Q10 in ChEBI and PathBank.
   So "both to the right one" in the report is half true. Both are only on dashed steps. Not blocking.
   DEFINITION and EQUATION line up in all 8711 reactions; the only odd names are amounts ("n H2O") and "Sodium cation(side 1)", with the right id. Glycans get nothing.
   An existing id is never overwritten. Shared ids on two records are old duplicates, not new wrong joins.
2. "e-": a true general fault, but fixed only for one letter. See C1.
3. Dashed steps: all four are real and match their KEGG entries (R01013, R02053, R01309, R01054). R01309 is a two-step sum in KEGG. Fine as dashed.
   The three newly found gold steps (R05074, R05146, R01321) are right.
4. Audit of the 23, 11 steps checked (fresh214, 217, 219 twice, dev111.14, 118, 119, 120 three times, 124): 9 labels hold, 2 are wrong.
   - dev124 step 3 is not "scorer only". Our solid step is bare (deamido-NAD to NAD+), with no ATP, glutamine or glutamate. It belongs with fresh214, "carriers missing".
   - dev118 step 9 is not "other numbering". KEGG has two compounds with a reaction each (C00679 in R02752, C03921 in R08056). Our step is a real one. A scorer alias would join two different molecules.
   So at most 10 steps are scorer only, not 12, and two of those (222: 4 5) also carry our generic polyprenyl name. Correct the A62 text.
5. Class names: no job of its own. Over 98 rows it touches 3 names and 5 records (diacylglycerol, triacylglycerol), all on solid steps in 3 rows, all now a wrong species. It finds no gold step.
   It is right and tiny, so add it to the next change of `compounds.py` once the PO agrees to change "else the first hit". It must also skip PubChem, which runs when ChEBI gives no id.
   All 5 hit the 50-row search cap.

## For the product owner
- The rule in 5. The chain length for quinones (row 222): agree with not building it, one row gains.

Not checked: the scorer simulations and the count of 44 shared PathBank ids. No hold row or `.env` opened, no model call, 5 KEGG requests, no 403.
