# Job 74 review: APPROVE
Diff bcd98865..527fddaf. `t2pw_slim/` +16 -2, `tests/` +13 -1, `ERRORS.md` +1. No name or id list, no prompt change.
`tests/unit`: 371 passed, 0 survivors. Files under 400 lines. I sent no request; all checks ran from the cache.

## Measured (coder's replay rerun, 82 tuning rows, 14 change)
| set | solid found/extra | dashed found/extra |
|---|---|---|
| pb36 | 443/324, same | 155/498, same |
| set32 | 211/234, same | 59/426, same |
| dev24 | 110/260 -> 110/259 | 29/350, same |

New solid steps: 0, so none right, none wrong. No found step lost. The one extra less is a copy (dev24/110 r22).

## The six questions
1. **Can it strip a real number?** Not in KEGG: 8,604 cached reactions hold 437 amount terms and I read what is left of
   each; all are amounts. Cached Rhea answers: the same. PubMed text and map lists never enter `seen.lines`. All 113 terms
   split in the saved loops stand in the line of the reaction the step cites. One open path: finding 1.
2. **Coefficient.** It reaches the SBML (2 or more: omega3 0 -> 16, dev24/110 1 -> 6, pb36/30 5 -> 10; no libsbml errors).
   Two terms of one molecule on one side do not add up: finding 2.
3. **Grounding.** 53 logged steps hold an amount. All cite an id. The id check gives the same answer before and after on
   all 53 (31 pass, 22 fail for the organism's gene). None has a quote as its source, so the quote check is not exercised.
4. **Joined steps.** All 4 are true copies: same KEGG or Rhea id, same main compounds. No source is lost.
5. **Later stages.** I ran KEGG connect, split, promote, hold, rejoin and Rhea on the 14 rows, before and after. No status
   changes, scores as above. pb36/30 r17 also gains RHEA:30571 and H+. Not covered: 17 KEGG asks were not in the cache, and
   Rhea fill stopped at its model call on pb36 34, carnitine, cysteine, gibberellin and sulfate, on both sides.
6. **Part C.** Worth one small job, see below.

## Findings (none blocks the merge)
1. LOW, `llm/agent.py:173`. Reactome lines are printed with no amounts, so a split there can only be wrong. On a literal
   line, "11 cis-retinal" becomes "cis-retinal" with coef 11. No such name in the cached Reactome answers, but 18 Reactome
   calls could not be rebuilt. Fix, one condition: leave out lines whose id starts with "R-".
2. LOW, `build/merge.py:202-205` (older code, now reachable). A molecule named twice on one side keeps one coef. "H+" and
   "2 H+" give 2, not 3. One of 8,604 KEGG reactions has this shape (R11945). The same code turns the papers' "MIT + MIT"
   and "raffinose + raffinose" into one with no coef. `compounds._rewrite_refs` adds them. Own small job.
3. LOW, `llm/agent.py` `_apply`. When the loop's step joins a step that was already there, the amount is not passed on.
   This is by design, but such a step keeps 1 in the SBML unless Rhea fills it. The join can also add KEGG's systematic
   reaction name as a second enzyme (gibberellin r4, r7).
4. NOTE. The proposed step's text goes into the next loop prompt. Without the amount the prompt differs, so later turns
   miss the LLM cache. A live rerun of these rows is not a code-only comparison; rerun before calling a change a regression.
5. NOTE, `RESULT.md` part C. "155 uses" counts 2 whose records give several ids. "Exactly one" is 153.
Part B: not building is right. I get the same 18 names, and the two eicosatetraenoic names do resolve to one entry.

## Part C proposal
Of the 153 uses, 112 are main compounds (50 compounds, 22 rows); the rest are currency, where little depends on the id.
I read the 50: 49 right, 1 wrong. Sulfite would get C11481, KEGG's hydrogensulfite; its own entry is C00094.
Main risk: a missing KEGG id blocks some gates today (`kegg_solid.unresolved`), so new ids let connect and promote add solid
steps, right or extra. No cached KEGG entry links any of the 153 back, so that cannot serve as the check. In 14 uses the
row already has the id on another compound. Score it with connect and promote, not on ids. `compounds.py` is at 400 lines.

Live rows: pb36 34 (farnesyl diphosphate gets an id, Rhea not replayed), set32 sulfate and gibberellin, dev24 110 and 117, pb36 30. Nothing needs the product owner.
