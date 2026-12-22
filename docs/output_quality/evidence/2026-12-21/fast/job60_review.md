**Job 60 (f6ec9a9b, 6400a59c on 1134335a): REQUEST CHANGES.** The rule is worth having. As written, a live folate run puts MTHFR into the SBML backwards. One line in `orient.py` fixes that.

Measured: 352 unit tests pass, 0 survivors. The coder's `final.py` reproduces exactly. Below, "live order" is my simulation on the live m58 base: new steps enter solid as the frame writes them, then the real `orient` and `hold` run. No live rows run.
| row | base found/extra | coder's replay | live order | live order + fix 1 |
|---|---|---|---|---|
| s_folate (24 new solid) | 1 / 12 | 7 / 28 | 8 / 28 | 7 / 28 |
| pb36 row 14 (17 new solid) | 19 / 5 | 32 / 9 | 32 / 9 | 32 / 9 |

**High**
1. **The replay hides backwards steps.** In the saved runs `orient` had already turned r17 (R00937), r23 (R01224, MTHFR) and r28 (R02300), because they were possible. Now the frame makes them solid first (kegg.py:238), and `orient._keep` turns a solid step only when a stated step asks. So a live run draws 5-methyl-THF -> 5,10-methylene-THF and THF -> folate, both solid. The first contradicts the paper's own step r12.
   Fix, general, no names: in `build/orient.py` call `_keep("possible" if r.id in weak else r.status, ...)`. A `weak` step is one whose direction nobody decided. Tested by rerunning `orient` on the finished m58 tuning runs without job 60: 14 steps turned, all biologically right, found 367 -> 372, extra 203 -> 198. Purine alone loses (63 -> 61), because PathBank draws R01072 and R02142 the other way. `orient.py` is outside the brief, so the main session must allow it.

**Medium**
2. **General, but broad names now own a sub-class map.** I ran all 588 KEGG titles through the rule and the frame's own map choice (`gen.out`). Good: TCA cycle, and carotenoid, steroid, arginine and phenylpropanoid metabolism. Too narrow a map: Lipid metabolism -> Ether lipid metabolism (18 human steps go solid), Amino acid metabolism -> D-Amino acid (9), Fatty acids metabolism -> unsaturated fatty acids (35), Alkaloid biosynthesis -> Indole diterpene alkaloid, Hormone biosynthesis -> Steroid hormone. Plainly wrong: Phosphate metabolism -> Pentose phosphate pathway. It is not shaped to folate. I found no general test that refuses these and keeps bile acid. Record it in A43.
3. **The frame ignores an exact title.** "Folate biosynthesis" gets One carbon pool by folate, and "Fatty acid metabolism" now owns Fatty acid biosynthesis, though KEGG has both exact titles. In `_frame`, take an exact title first, then the first that contains the target (one line, inside the brief).
4. **The coder's "before" is not the job 58 base.** `final.py` applies job 58's promotions but not its demotions. Live pb36 rows 1 to 9: 232 found, 118 extra; the coder's "before" gives 245 and 146. With the demotions: 32 rows 205 -> 209 found, 228 -> 244 extra; pb36 tuning 411 -> 424, 336 -> 340. The m58 fast totals (115 -> 121, 89 -> 105) do start from the live base. This undersold row 14: 17 new steps and +13 found, not 9 and +5. Correct A43 and RESULT.md. Hold totals, replay as the coder ran it: unchanged, 65/135 found, 106 extra, 5/10 pass.

**My labels** (KEGG equations and KGML arrows, Reactome R-HSA-196757, PathBank gold), live order without fix 1:
- Folate, right 7: R00941 R00943 R02300 R02302 R03189 R04325 R04560. Real, not PathBank 7: R00611 R00945 R01218 R01565 R01655 R02287 R04125.
- Folate, real human steps of the betaine and methionine side 5: R00367 R01025 R02565 R02821 R11063. The coder called these wrong; they are off topic, not false.
- Folate, wrong 5: R00177, R00937, R01224, R02235 (all backwards) and R04326 (outdated substrate, doubles R04325). R02235 scores as found only because PathBank draws it backwards too.
- Row 14: 13 right, 4 real (R02794 R07204 R08721 R08723), 0 wrong.
- **With fix 1, both rows: 19 right, 14 real, 5 off topic, 3 wrong** (R00177, R02235, R04326). R00177 reverses stated step r1, but SAM counts as a side compound, so neither `reverse_of` nor the arrow test sees it. That meets the owner's test in my view; without fix 1 it does not.

**Glycolysis:** the claim holds on the old runs (+7 found, +20 extra, 13 wrong by the coder's list). On the live base it is +11 found, +26 extra, about 21 wrong (acetate, ethanol and pyruvate dehydrogenase steps, and steps of the opposite pathway). Leaving "/" titles out is right.

**Small and rules:** `t2pw_slim/` +14/-7, `tests/` +15/-0, ERRORS +1. Nothing worth deleting. No name or id in the code, no mocks, no `t2pw` import, no environment read; files 318 and 77 lines; only the brief's files. ruff is not installed in the slim venv, so not run.

**To merge:** fix 1 with a unit test (a weak solid step against an irreversible arrow turns, a stated one does not), fix 3, corrected A43 numbers with finding 2 listed. Then live s_folate, p_9, and pb36 rows 5, 8 and 14. Any live rows already run on 6400a59c should show R01224 backwards; check that first.
**Product owner:** accept that a broad name such as "Lipid metabolism" draws one sub-class map solid? Those steps are real but only part of the pathway.

**Second pass, 6400a59c..2fb9338f: APPROVE, with two text corrections to A43.** 354 unit tests pass, 0 survivors. `t2pw_slim/` +10/-3, `tests/` +33/-0. No live rows run.
- **79d5b373 (orient): APPROVE.** Exactly the line I gave, plus its docstring and a test that covers both cases. The three turns that cost a PathBank step are right, on sources other than the map arrow:
  R01072: KEGG module M00048 runs PRPP + glutamine -> phosphoribosylamine. R02978: modules M00094 and M00099 run 3-dehydrosphinganine -> sphinganine.
  R02142: no KEGG module. UniProt gives XMP formation as the physiological direction (Rhea 10802; P0A9M5 and Q26997, from experiments). The direction is right; those enzymes are microbial, so the step itself is weakly supported in human, with or without this commit.
- **fb8b5991 (map choice): APPROVE.** Still the right general rule: a lysine degradation run was reading the lysine biosynthesis map. The 13 extras are real KEGG steps, none backwards. I count 5 protein modifications, not 6: R03378 is the kinase of free hydroxylysine, whose product R10270 breaks down.
  **No condition in the code holds the protein steps back.** `off_route` skips database steps. I tried its graph on the undecided-direction steps: lysine goes from 16 to 8 extras, but it also holds 3 carnitine steps, and over the m58 tuning and scored rows found drops 463 -> 356 for extra 341 -> 270. Do not add it. Dashing them would need a new rule about protein-bound substrates; not worth one row.
  New cost, from the order I asked for: "Carbon metabolism", "Fatty acid metabolism" and "Nucleotide metabolism" now own KEGG's overview maps (210, 111 and 134 reactions), so every gene-backed step there goes solid. No batch row has these names.
- **2fb9338f (A43): fix two things.** (a) "found +11, extra -10" for orient counts pb36 row 9 twice (it is also p_9 in the fast set). Without the repeat it is **+6 found, -6 extra**. (b) Add the overview maps to the known costs. The rest matches my numbers.
- **Run live before merge:** s_folate, pb36 rows 5, 8, 9, 10, 14, 16, 17. In s_folate, R01224 must read 5,10-methylene-THF -> 5-methyl-THF. Row 10 is only simulated so far.
