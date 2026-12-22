**Job 66. Commit A (69b393a4): APPROVE WITH CONDITIONS (finding 1). Commit B (7b80e48b): REQUEST CHANGES (findings 2 to 4).** Correct A48 and RESULT.md (finding 6).

**Measured** (found / extra; my rerun matches the coder; the merged tree gives the same)
| | tuning (672) | 32 rows (289) | hold (135) | older pb36 runs, tuning / hold |
|---|---|---|---|---|
| job 60 | 424 / 301 | 211 / 232 | 50 / 77 | not run |
| + A | 426 / 301 | 211 / 232 | 50 / 77 | 448 / 391, 65 / 106 |
| + A and B | 432 / 304 | 213 / 234 | 51 / 77 | 450 / 392, 69 / 110 |
| + A and short B (mine) | **432 / 303** | 213 / 234 | 51 / 77 | 450 / 391, 69 / 110 |

**Lines:** code +65/-9 (A +4/-1, B +61/-8), tests +40/-1. Short B is +38/-7.
**Merge:** only ERRORS.md conflicts. Unit tests: 357 pass on the branch, 353 merged, 0 surviving. Rules are met.

**High**
1. **A removes a veto that still stands** (reactome.py:136). If the paper states the reverse step, KEGG dashes its copy and A makes it solid. Shown on the real frames: paper F1,6BP -> F6P (Glycolysis) turns R00756 solid; paper Glc -> G6P (Gluconeogenesis) turns R01788 solid. "No gene" and enzyme-class notes are open the same way. R00220 and R02287 are safe, because `hold` runs later. Fix: also require `"only possible" not in (e.note or "")` for every evidence item. That closes both cases; none of the 18 saved cases has a veto, so no gain is lost.
2. **R00200 needs no new rule.** `promote` already lists it in `run["kegg_promote"]["wrong_direction"]` in the saved run, and B ignores that. B then notes "in KEGG's written direction" on a step `orient` had turned. Respecting the list also removes R07393 in an older run, with no found step lost.
3. **B is too long and repeats tests.** `promote` already holds the gene, direction, enzyme-class, R00220 and evidence tests, and `reverse_of` is covered by `copy_of`. Moving B there needs only `wider`, a 10-line `between_solid` and an 8-line loop, with no run.py change, and it gets recorded in `run["kegg_promote"]`. `_reach`, `kegg_split` and `off_route` do not fit (no hop limit, KEGG-only graph, no direction). Working prototype: `j66rev/proto`, 352 tests pass.

**Medium**
4. **Copies.** `copy_of` needs identical main compounds on both sides, so one extra co-substrate hides a copy. R00946 goes solid beside stated r3, which already cites R00946: drawn and exported twice. The existing `agent_ground.copy_of_solid` (same accession) stops it at no cost. R00756 is also solid twice (r21, r62), but r62 came later from the search loop, so a live run may avoid it; check p_1.
5. **"Lies between solid steps" is not always true.** Links may run through steps that stay dashed, even the step's own reverse (R01286 via R01290, R01786 via R01788, R00648 via R07396). Allowing only links that go solid, and neither of an opposing pair, cuts B's gain to +3/+2 tuning and 0 elsewhere. Keep the rule, but make the note say "within two dashed steps".
6. **The "8 real duplicates" label is wrong.** It means the score does not change when the step is removed. R02821 and R01920 are PathBank steps of their own.

**My labels (21):** 9 right and in PathBank (R01068, R01788, R01602, R01662, R00648, R00895, R01786, R01920, R02821); 3 real but matched by name only (R01516 twice, R03105: other co-substrate than PathBank); 4 real, not in PathBank (R09532 twice, R02869, R11063); 3 the same reaction again (R00756, R00946, R00726 = PEPCK with ITP); 2 wrong (R00200, R01286). PathBank itself draws cystathionine -> homocysteine, so R01286 scores as found.

**Order in `copy_of`:** the pathway's step order decides 4 opposing pairs in the 4 rows where B fires; one is decided wrongly (R01286 over R01290). KEGG lists a human gene for R01286 (K00816), so no gene test catches it. Order-free choices, no new rule: neither goes solid 430/303, 32 rows 212/232, hold 50/77; both go solid 434/305, 213/235, 52/77. "Neither" loses three right steps (R00648, R00895, R01786) to remove one wrong. I advise keeping the order and listing R01286 as a known error.

**Is B worth it?** Not at +61. In the short form, just: it fires in 4 tuning and scored rows, no plants, and on older runs adds only +2 tuning. If it is not shortened, ship A alone.
**Live rows after the fixes:** pb36 rows 1, 2, 11, s_cysteine, plant row 2. **Limits:** replays only; B was applied to finished runs.
**Product owner:** (a) keep B in the short form, or drop it? (b) opposing pairs: first, neither or both?
