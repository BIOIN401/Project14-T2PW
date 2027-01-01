CONFIRM NO. The EC route backs 504 r4 with a ubiquinone reaction (wrong by record). The code does what the brief asked: the wrong back comes from the brief's route (EC alone when the compounds have no KEGG ids), copied from job 421, where the same hit was removed by hand.

Verdict on the code: REQUEST CHANGES (not to merge; nothing is to be merged). Weekly usage 5% at review.

## What I expected before reading RESULT.md
The change adds db evidence to a paper-only step by EC when `one_reaction` finds nothing. Risks: (a) EC alone when no compound has an id, so any single gene-bearing reaction of the EC backs the step, with no substrate check; (b) `one_reaction` refuses reactions that are backwards, held or with other cofactor pairs, and the EC branch does not repeat those checks; (c) a new KEGG call outside the FetchError handler.

## Q1. 504 r4 and R09737
- Step (replay 504 r4, same as saved gemma@o1 504 r3 / sample step 8): demethylnaphthoquinols to methylated naphthoquinols, Arabidopsis, r.ec 2.1.1.201 and 2.1.1.163. Neither compound has a KEGG id, so `ids` is empty and the compound check (quote_confirm.py:208-209) is skipped.
- Cached KEGG, read by me: link/enzyme/reaction gives 2.1.1.163 to R09736 and 2.1.1.201 to R09737. link/ath/ko: K03183 (R09736, R09737) has no ath gene; K06127 (R09737 only) has AT5G57300. So `single_hit` returns R09737 alone.
- R09737 record: S-adenosyl-L-methionine:2-methoxy-6-all-trans-polyprenyl-1,4-benzoquinol 5-C-methyltransferase, C00019 + C19858 to C00021 + C19859, modules M00117, M00128, M00989 (all ubiquinone). A benzoquinol, not a naphthoquinol. Wrong by record.
- The right Arabidopsis reaction is R04994 (EC 2.1.1.329, ath AT1G23360, link/enzyme/reaction and link/ath/enzyme, cached). The step does not carry that EC, so no EC route can reach it.
- Brief or code: the brief. JOB.md line 5 describes route 1 as EC, and the compound set only where every main compound has an id. Job 421's route1.py line 32 takes `by_ec` alone when there is no compound hit, and its route1.json lists R09737 with ath gene for step 8. Job 421 RESULT.md line 20 then marked step 8 "does not: another pathway" by hand. So route 1's "0 wrong" held only with a hand reading the code cannot repeat. The code is a faithful build of the brief; it is not a bug.
- The same step is not blocked by the repeat guard on the saved run either: saved gemma@o1 504 holds no R09737 (grep count 0). So the wrong back is not a drift artefact.

## Q2. Was mark 1 read as written
- Mark 1 says saved runs, replayed through the real code. The coder reran run() on a copy of o1's model cache (arm gemma@o1d429): 87 of 558 model calls were live (DONE lines, 0 to 23 per row), so the rows drifted. That is not the saved steps. It is a looser reading than written.
- It does not change the verdict. The "No" rule (a wrong step backed in the replay) is met, and by trace it would be met on the saved run too (same compounds, same ECs, cached KEGG answers, no R09737 elsewhere in saved 504).
- "0 of 4 right steps backed" is a true count of the rerun but not a fault of the route: in the rerun the right reactions are already on database steps (R11013 on 520 r13, R02110 on 513 r13, R08973 on 506 r19, R01169 on 520 r1), so the guard refuses the paper copies. Those are repeats the brief asked to refuse. Sample step 1 in the rerun is 520 r8 (histidine to trimethylhistidine, no EC, dashed), not r10 as RESULT.md says; either way R01169 is already on r1.

## Step table (rerun gemma@o1d429, 12 rows; no base run exists, so no solid-set diff)
New db backs by the EC branch (3):
| Row step | Step | KEGG | Record | Label |
|---|---|---|---|---|
| 504 r4 | demethylnaphthoquinols to methylated naphthoquinols | R09737, K06127, AT5G57300 | benzoquinol C-methylation, ubiquinone modules | wrong |
| 503 r1 | HGA + PDP to tocopherols (EC from the enzyme) | R07500, K09833, AT2G18950 | homogentisate phytyltransferase, product 2-methyl-6-phytylquinol, M00112 | unclear (lumped step; the record is its first reaction) |
| 513 r5 | glucose units to short primer, EC 2.4.1.186 | R03681, K00750, 2992 8908 | UDP-glucose:glycogenin glucosyltransferase | right |
Refused as repeats (17 notes): 503 r13; 506 r4, r5; 509 r1, r2, r3, r4; 513 r2, r6, r7; 514 r1, r2, r16, r17; 520 r3, r4, r5. All name a step that already holds the reaction.
Lost: 0 by trace. The branch runs only when `one_reaction` gave no reaction; it either adds evidence or does what the old code did (nothing). No `joined_into` entry came from an EC-backed step in the 12 rows. Downstream effects of a newly solid step on other stages were not measured (no base run).

## Findings
1. Blocking (brief level). quote_confirm.py:206-210: with no compound ids the step is decided by which single reaction of its ECs has an organism gene. Case: 504 r4 to R09737. Smallest fix: require at least one main compound id on each side before the EC branch backs a step (this also drops 513 r5, a right back; the trade is the product owner's). Better: the next brief states the substrate check, not the coder.
2. Note, a check escapes. quote_org.py:132 runs `ec_reaction` after `one_reaction` refused. When every main compound has an id, a reaction `one_reaction` refused as backwards (`_backwards`) or with other cofactor pairs (`_contradicts`), quote_confirm.py:190, passes the EC branch (quote_confirm.py:208-209 checks links only). Not seen in the 12 rows (all 3 backs had a compound with no id). Fix: skip the EC branch when `_reactions` returned any reaction.
3. Note, failure path. quote_org.py:132 is outside the `try` at lines 125-131. A FetchError in `links` or `ko_genes` ends `kegg_lines`: `run["kegg_lines"]` is never written and the later steps go neither to a check nor to `kegg_unchecked`; only the generic stage warning from run.py `_soft` remains. Fix: move the call inside the `try`.
4. Note. RESULT.md line counts: t2pw_slim is +29 -4 (numstat: quote_confirm +18, quote_org +11 -4), not +33 -4. Tests +19 -0.

## Q3. Diff against the brief and the rules
- Reuse: `links`, `ko_genes`, `_ecs`, `_kegg_ids`, `NEVER_SOLID`, `MAX_GENES`; KEGG only through the existing fetcher. No second solid rule: the step gets db evidence and the existing rules decide. Complete EC only (`FULL_EC`). Repeat guard present (line 133, any step holding the reaction). Note names reaction, KO and genes.
- No pathway, compound, reaction, EC, gene id or PMID in code or tests. quote_confirm.py 261 lines, quote_org.py 243. No t2pw import, no environment read. Test is pure, literal inputs, no mocks; `ec_reaction` itself has no unit test (it needs the fetcher), which is how the links bug of 55ddad0e got past.
- Unit tests on a24c9b33 (wt403, PYTHONPATH and --cwd both wt403/slim, basetemp C:/t/j429rev/pt2): 809 passed, exit 0, FINAL SURVIVING COUNT 0. RESULT.md said they were not rerun on a24c9b33.
- Could be deleted: nothing large. The `against is None` text branch in quote_org.py:147 could be a plain separate string.

## Q4. What the report left out
- That the wrong back comes from the brief's route, and that job 421's own route1.json already held R09737 for step 8, rejected by hand.
- Findings 2 and 3.
- The rerun is not a replay of saved runs; live calls were 0 to 23 per row (87 of 558), cost 0.040 for the 12 rows (RESULT.md says 0 to 26 and about 0.07, likely counting the invalid o1c429 run).
- Sample step 1 maps to 520 r8 in the rerun, not r10.

## Not checked
- A pure replay of `kegg_lines` on the saved o1 pathway.json files (would need a script run; the verdict does not depend on it).
- Marks 2 to 4 pair runs (not run by the coder, correctly, under the "No" rule). No live KEGG request made; all records above are from the shared cache.
- Hold rows: not touched.

## For the product owner
- Is an EC-only back ever acceptable when no main compound has a KEGG id? Refusing it removes the wrong 504 r4 and also the right 513 r5.
- Whether a lumped step backed by its first reaction (503 r1) counts as backed.
