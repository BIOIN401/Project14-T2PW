# Job 94 review: APPROVE WITH CONDITIONS (head d42358f6, base 53459393)
The core change is right and general. C1 is a fault this job adds to the drawing. C2 is my answer to the open point.

## Conditions
- **C1, MEDIUM, vendor/diagram/render.py:455-456 with :3395.** Every hover with a place source now says two things: "place from UniProt O95864 | place: taken from the pathway".
  Counted in the coder's replays: 16 hovers in s_omega3, 24 in s_choline, 5 in s_kdo. The second half is old and untrue for UniProt.
  Fix: delete lines 455-456. On 3395 replace `"taken from the pathway")` with `"from " + (n.merged[0].get("place_from") or "the pathway"))`.
  Run on a scratch copy: 0 contradictions, sources still shown, 2 rows with transports draw, no new test failure. drawing.py stays as it is.
- **C2, checks/off_route.py:75. Recommended, see 3.** `if r.evidence and all(e.kind == "paper" or e.db == "Rhea" for e in r.evidence):`
  Also correct docstring line 6 ("paper only") and add one Rhea case to test_off_route.py. The present tests pass with it: their database case is KEGG.

## Answers
1. **Place source: visible and true in the SBML** ("Place from UniProt <id>"). In the drawing it is visible, and true after C1. The edit is noted in vendor/__init__.py.
   LOW: RESULT.md says the drawing never named the source. The flag text already did, unless it was cut at 200 letters.
   LOW, old: the badge text (render.py:673) says "place: from the pathway" for UniProt places too. "place: inferred" would be true. Not asked here.
   **Job 92 merges cleanly** (tree c1a30061); both drawing.py edits survive. Merged copy: 420 pass, 1 fails (test_lookups), the failure job 92's review traced to the copy lacking data/.
2. **quote_confirm: safe to delete.** Only db_place wrote a UniProt line on a step. The search loop accepts KEGG, Rhea and Reactome ids only; proteins.py writes on the protein.
   110 saved rows: 0 other UniProt lines on steps, 0 steps left without evidence. My rerun of the coder's count agrees: 106 rows, 72 steps with the line, 1 status change
   (s_omega3 r1, found 5 to 5, extra 9 to 8), 4 quote steps still confirmed. s_omega3 r1: real chemistry, not the omega-3 route. Right to dash.
3. **Make the one-line change.** All 5 are neighbours; none is part of its pathway.
   | step | online | verdict |
   |---|---|---|
   | 222 r5 cardiolipin to monolysocardiolipin (ubiquinone) | RHEA:32935 exists; UniProt P53264: cardiolipin remodeling; KEGG ubiquinone modules lack it | neighbour |
   | 223 r12 pyruvate to acetate + CO2 (cardiolipin) | RHEA:27405 needs ubiquinone (EC 1.2.5.1), which the step lacks, so the record fits badly; KEGG R03145 (same reaction) and acetate are not on lipid map 00564 | neighbour |
   | s_heme r10 succinate to succinyl-CoA | KEGG R00405: TCA and propanoate, not map 00860; UniProt and Reactome: TCA; Reactome heme biosynthesis and KEGG M00868 lack it | neighbour (feeder) |
   | s_shikimate r16 chorismate to isochorismate | KEGG R01717: map 00130 and quinone modules, not map 00400; M00022 ends at chorismate | neighbour |
   | s_shikimate r22 chorismate to aminodeoxychorismate | KEGG R01716: folate map 00790, not map 00400 | neighbour |
   Score on those 4 rows: found unchanged, extra 15 to 14, 15 to 14, 11 to 10, 5 to 3. None of the 5 is in the gold.
   Sets the coder did not name (384 files, many repeat a pathway): 5 more distinct steps, all plants. g_27 r8 and r9 (alanine transaminases) and g_60 r4 (triose phosphate isomerase)
   are off their pathway's KEGG map. g_77 r1 and g_95 r11 (nitrate to nitrite, in allantoin and allantoate) are nitrogen metabolism (KEGG R00794, map 00910). So 10 distinct steps, 0 that belong.
   Job 46 (ERRORS D10) left a step with a database record "to the database gates". Rhea has no pathway, so no gate follows: any quoted step that Rhea balances escapes. Keep the exemption for KEGG and Reactome.
   The scope rule (job 88) misses these 5 because a compound has no KEGG id or the name has no subject compound. It already dashes s_shikimate r23, the step after r22.
   Risk: r16 and r22 fall only because chorismate has 5 uses and counts as a hub. With 4 uses they stay solid. Job 46's review saw this too. Right here, but not stable.
   Limit: this is a recompute on saved files, not a full run().
4. **Lines:** t2pw_slim +13 -12, tests +12 -1. C1 makes t2pw_slim +12 -13. C2 adds about 1 line changed and a short test. Nothing else to delete.
   Unit: 413 passed, 0 surviving. No names or ids, no `t2pw` import, no environment read, no mocks, no file over 400 lines outside vendor.
   Three files are outside the brief (quote_confirm, drawing, render). The coder said so for the two drawing files; all are needed.

No model calls, no hold rows opened. Scripts: var.py, five.py, census.py, fix.py, drawcheck.py, trdraw.py. merged/ is a scratch copy, not a worktree.
