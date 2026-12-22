# Job 85 review: APPROVE WITH CONDITIONS (head 40dab8d5, base dfbec760)

Keep the EC places as built. Keep the spread, with C1 and C2. Apply C3 in the same merge.
A wrong place is worse than "not stated": the SBML puts the species in that compartment and the drawing puts the step in that box. A label softens this, it does not cure it.

## Conditions (C1 and C2 are 3 edited lines; I ran them on a scratch copy: 390 unit tests pass)
- **C1, HIGH, build/place_infer.py `_fits`.** Outside cytosol and plastid the spread agrees with PathBank on 27 and disagrees on 14. With no UniProt data the check passes everything.
  Cases: SAT1 in the peroxisome (s_spermidine r8, r9), serine racemase in the peroxisome (pb36 12 r1, r3), glutamine synthetase in the mitochondrion (fresh24 205 r4).
  Fix: `return (not seen and place in ("cytosol", "plastid", "chloroplast_stroma")) or any(... for k in seen or ())`. Any other organelle then needs UniProt to list it for the step's enzyme.
- **C2, MEDIUM, place_infer.py `spread`, the `placed =` line.** A route-end guess spreads on. dev24 106: guess r27 puts r36, r26 and r35 in the mitochondrion, PathBank says cytosol for all three.
  Fix: add `and not (s.place_from or "").startswith("the one step")`.
- **C3, MEDIUM, run.py `uniprot_place`.** One failed UniProt request ends the stage: no route-end guess, no spread, no transport sides. I made the third request fail on pb36 17: 3 places, 0 spread.
  The structure is old, but there are now up to 80 more requests per run. Fix: put `infer(pw, guess=True)` in its own `_soft` call (about 2 lines). Not tested by me.

| Spread form | placed | PathBank agree/disagree | linked pairs sharing a species (of 1366) |
|---|---|---|---|
| as built | 335 | 137/25 (85%) | 1033 |
| C1 + C2 | 303 | 134/15 (90%) | 1011 |

## Answers
1. **EC places: keep.** Rerun: 405 placed, 178/27. Fresh sample of 22 (seed 2026): 22 right; QuickGO supports all 21 accessions I looked up, some of them only by prediction. In 22 of the 27 disagreements PathBank says only cytosol or cytoplasm for an enzyme UniProt puts in an organelle or membrane.
   **Spread: keep with C1, C2.** Fresh sample of 22: 13 right, 3 doubtful, 1 wrong (dev24 106 r35). 5 I could not confirm: UniProt gives no location (PGAM1, bioF, pabB) or the step has no enzyme (s_choline r11, dev24 106 r8).
2. **EC level: sound.** Partial ECs are ignored, a full 500-row page decides nothing, every entry must have a location. One entry 136/13, 2 to 3 entries 35/14, 4 to 9 entries 7/0.
   Taxa in the saved rows are species level, strains included. Arabidopsis 42/0, human 134/23, E. coli 2/0 (19 without reference), yeast 0/4 (25 without reference). So PathBank hardly tests yeast and E. coli.
   LOW: the note names every EC of the step, also one with no entry in the organism.
3. **Spread mechanics: sound.** Two shuffles of all rows: 0 places differ. It ends, since each round places a step. 0 stated places changed. Transport cargo and currency link nothing.
   Hubs do link (glutamate, pyruvate): links only through the existing GUARD list give 5/3. After C1 and C2, excluding GUARD would remove 4 right and 1 wrong, so I do not ask for it.
   Marked as inferred in all three outputs. pathway.json and the SBML name the neighbours. LOW: the drawing says "place: from the pathway" for EC and spread places alike.
   The SBML commit is right: 0 validity errors on all rows, no spread step still says "annotated in".
4. **Side effects: none on the steps.** The rejoin runs before places are set. Mirrored steps joined: 18 with the old places, 18 with EC, 18 with the spread. The off-route check changes nothing. Found and extra: the coder's counts (unchanged), not rerun by me.
   LOW: `one_way` could one day keep a mirror pair apart on two inferred places; no saved row does it.
   **Off-route claim confirmed** for the accession path, 1 step in all rows (s_omega3 r1). Fix: delete the `if accs:` evidence line in db_place.py (2 lines). Separate job: 4 quoted steps were confirmed in their organism by a UniProt line on a step that has this one, so it needs a replay.
   Drawings: in 6 of 8 replayed rows the area grows, 1.3 to 2 times (pb36 14 from 3205x2684 to 4701x3680); in 2 it shrinks. No drawing warnings. I did not look at the pictures. 5 of the 8 are from before the spread.
5. **UniProt load:** EC requests per row median 5, max 80, one per EC, cached on disk, at most 3 a second. A failure is not cached. See C3.
6. **Size.** t2pw_slim +138 -16 (place_infer +56 -1, db_place +79 -15, sbml +3 -0); tests +48 -3. Longest touched file 289 lines. No names, ids or row rules, no `t2pw` import, no environment read, no mocks.
   Can go: the `pl.name if pl else place` fallback in `spread` (a neighbour already has the place), and the evidence line above. Correct the module text "an inferred place never spreads further".

Unit tests: 390 passed, 0 surviving. Do not commit the untracked `after.jsonl` and `before.jsonl` in wt85.
The C1 and C2 figures come from the same tuning rows, so read 90% as an upper estimate. They are general rules, no names.

**Product owner:** the larger drawings are the price of more places. Look at pb36 14 before and after (`C:/t/j85/full/base` and `new`).
Scripts: `C:/t/slimfetch/j85rev/` (chk.py, var.py, var2.py, fix.py, last.py, uni.py, uni2.py, run.sh). `copy/` is the patched scratch copy.
