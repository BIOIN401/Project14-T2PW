# Job 61: why right steps stay possible (report only, no code change, nothing committed)

Base code 1134335a, live baselines `C:/t/fast/m58/{pb36,set32}/runs` (23 pb36 tuning rows with a PathBank pathway, all 32
scored rows). Old code ce01af6b, `C:/t/vis-runs/pb36/runs/1..9`. Matching: `tests/set/score.py`. Hold rows never loaded.
"Dashed gold step" = found when every possible step is made solid, not found as the run is.

## Headline
1. The premise is from old code. Rows 1-9: ce01af6b 76 found, **183** dashed; 1134335a **232** found, **21** dashed (of 297).
2. 196 does not rebuild with score.py. It is the hand count of the comparison (pb01.md: 4+6+0+4+59+36+26+22+39 = 196 of
   297, main compounds, duplicates once). score.py on the same runs gives 2,7,0,5,56,32,24,22,35 = 183.
3. The bar is no longer the biggest lever. pb tuning: found 405 of 672, dashed 88, **absent from the output 179**.
   32 rows: 204 of 289, dashed 29, absent 56.

## Step 5: what the bar tests
Meant: is this step real, in this organism, in this pathway. Actual: which code path created it.
| source | solid when | code | solid on base, right / not in gold / dup: pb, 32 rows |
|---|---|---|---|
| KEGG map step | map title equals the pathway name AND a gene for the EC (EC only, no KO) | kegg.py:238, :279 | 220/153/48, 71/47/19 |
| KEGG module step | organism gene | kegg.py:238 | 49/21/12, 7/14/13 |
| Reactome step | always, no gene, no map test | reactome.py:134 | 20/30/14, 1/5/14 |
| PlantCyc step | always | plantcyc.py:108 | none, 14/5/12 |
| search loop id | organism gene, no map test | agent_ground.py:134-149 | 15/28/16, 15/15/10 |
| paper step | the model did not mark it unsure, organism quote check; no pathway test unless labelled neighbour | merge.py:147 | 13/68/14, 41/128/36 |
So the same KEGG reaction is dashed from the frame and solid from the search loop or Reactome. "In this pathway" is
tested by an exact title string for KEGG and not at all for paper, Reactome, PlantCyc and loop steps. Paper steps are the
largest source of extra solid steps on the 32 rows. By first evidence of the step.

## Steps 3 and 4: causes on 1134335a
"gold" = dashed gold steps; "right" = possible steps that alone would find a new gold step; "dup" = repeats a found one.
| cause (first blocker) | line | pb gold / right / not in gold / dup | 32 rows |
|---|---|---|---|
| map title is not the pathway name, has gene | kegg.py:238 | 45/45/86/15 | 10/15/67/2 |
| own map, no EC (no gene can be tested) | kegg.py:238 | 16/13/13/0 | 7/7/24/0 |
| loop id held by organism or currency gate | agent_ground.py:148 | 7/4/18/2 | 3/3/31/3 |
| own map, no organism gene | kegg.py:238 | 5/5/132/14 | 3/3/132/13 |
| KEGG connect (joins two compounds) | kegg_link.py:205 | 5/5/53/4 | 1/1/35/3 |
| map title differs, no gene | kegg.py:238 | 3/6/94/6 | 0/1/57/2 |
| module step, no gene | kegg.py:238 | 2/2/9/0 | 2/2/7/2 |
| map title differs, no EC | kegg.py:238 | 2/2/3/0 | - |
| loop, no tool result backs it | agent_ground.py:148 | 1/1/11/16 | 2/2/5/11 |
| off_route neighbour | off_route.py:81 | 1/1/25/0 | 0/0/14/0 |
| R00220 ruling | kegg_hold.py:40 | 1/1/0/0 | - |
| loop, listed and never proposed | agent_pick.py:58 | 0/0/9/0 | 1/1/4/3 |
| quote about another organism | quote_org.py:119 | 0/0/25/1 | 0/0/44/0 |
| paper step marked unsure | merge.py:147 | 0/0/4/0 | 0/0/18/2 |
| unchemical / split part no gene / reverse of paper | kegg.py:251 / kegg_split.py:278 / kegg.py:253 | 0/0/10/0 | 0/0/3/0 |
"Joined to a possible step" never was the first blocker. CSV of all 300 dashed gold steps (with our step id, source, line;
ce01 rows 1-9 included): `dashed_gold_steps.csv`.

Title-mismatch gold steps come from: Primary bile acid biosynthesis (15, pb14), Amino sugar and nucleotide sugar
metabolism (12, pb21), Glycolysis / Gluconeogenesis (14, pb1-2), One carbon pool by folate (6), Cysteine and methionine
metabolism (8, pb11 and cysteine), Biotin metabolism (4).

Bars that earn their keep: no organism gene (right:wrong about 1:30), quote organism (0 right of 70), off_route (1 of 40),
unsure paper step (0 of 22), unchemical, connect (6 of 94).

### Sample of held-back not-in-gold steps (seed 61, 20 per cause, pb rows 1-15, the rows finished when drawn)
P = real reaction of the pathway in human, N = real human reaction of a neighbour, W = wrong here. My judgement from the
KEGG reaction id and its maps; human genes were not looked up again. Full list: `sample_judged.csv`.
| cause | P | N | W |
|---|---|---|---|
| own map, no gene | 1 | 0 | 19 |
| map title differs, no gene | 0 | 0 | 20 |
| map title differs, gene | 4 | 15 | 1 |
| KEGG connect | 5 | 13 | 2 |
So the title bar holds back mostly real neighbour steps (other branches of a wider map), not wrong chemistry.

## Step 6: signals (gain / not in gold / dup, pb | 32 rows)
| group | signal | pb | 32 |
|---|---|---|---|
| title differs, gene | none | 29/58/13 (.33) | |
| | touches solid at one end | 19/16/9 (.54) | .05 |
| | between solid steps | 11/6/5 (.65) | 1 gain of 17 before the word test |
| own map, no EC | between solid | small: 4 gains, 0 new extras | 5 gains, 6 extras |
| all possible | gene | .26 | .14 |
| | gene + between solid | .50 | .21 |
| | two databases | 2/2 | 0/1 |
| | shares a KEGG module with a solid step + between | .53 | .11 |
Both ends solid, two databases, paper citation, compound names in the text and loop confirmation do not separate.
"Between solid" = from the step's main inputs back to a compound a solid step makes, plus from its outputs on to a
compound a solid step uses, at most 2 possible hops in total; hubs (4+ solid steps), side and currency compounds out.

## Proposals, ranked (replayed with the real scorer on saved runs; not live reruns)
Base: pb 405/672 extra 303; rows 1-9 232/297 extra 118; 32 rows 204/289 extra 217.

**1. Wider-title map step goes solid when every word of the pathway name is in the map title, it has a gene, and it is
between solid steps.** (`kegg_solid.own_map` plus one graph pass after all statuses are set.)
pb 419 extra 309 (+14 / +6); rows 1-9 239 extra 121; 32 rows 206 extra 221 (+2 / +4).
New extras: 6 real (MINPP1 R09532 twice, R07396 twice, R02794, R07204), 2 wrong (PFK R00756 in gluconeogenesis, R01286).
Without the graph test it fails (pb +42/+76, 32 rows +3/+33). Without the word test it fails on the 32 rows (+2/+21).

**2. A paper-only solid step that shares no main compound with any database-backed solid step becomes possible.**
pb 404 extra 275 (-1 / -28); 32 rows 203 extra 193 (-1 / -24). Demoted, not dropped. Removed from solid: 2 right
(R: SAM to dcSAM; neoxanthin isomerase), 10 real not in PathBank, 22 neighbour, 20 wrong or not a metabolic step
(lumped classes, ATP to ADP, NADH to NAD+). Judged from the step text, no database source per step.
Corrected after review (finding 2): of its 54 steps 22 are right for the pathway (not 2; they include aldolase, GlcNAc
kinase, the last CMP-Kdo step and BioC), 22 real neighbours, 10 not a real step. The reviewer advises against building it.
Needs a product owner ruling: it dashes steps a paper states. When no database step exists it does nothing.

**3. Own-map step with no EC goes solid when it is between solid steps** (no gene test is possible for it).
pb 409 extra 303 (+4 / 0); 32 rows 209 extra 223 (+5 / +6: 1 real, 3 neighbour, 2 wrong). Small gain.
Corrected after review (finding 1): this reopens a product owner ruling. ERRORS A22 (job 36, ruling 1) allows a step with no
EC and no KO only on the organism's own map, or spontaneous between confirmed steps; a looser version was withdrawn then.
Of the 14 steps: 10 right, 1 disputed (R02434), 2 on an unproven route (R06955, R06956), 1 from another organism (R08358).

All three: pb 422 extra 281 (+17 / -22); rows 1-9 239 extra 117; 32 rows 210 extra 203 (+6 / -14).
Corrected after review (finding 3): those are on the base before job 60, which already takes the bile acid gain. All three
on top of job 60: tuning +16 / -23, 32 rows +6 / -15.

## Tried and rejected (found / extra changes, pb ; 32 rows)
- Loop confirmation makes an existing possible step solid (agent.py:232): +8/+23 ; +1/+8.
- Any gene-backed step between solid steps: +16/+18 ; +2/+25.
- Any title part equal to the name, gene: +12/+27 ; 0/0.
- No-EC own-map step touching one solid step: +12/+8 ; +6/+10.
- Demote every paper step with no database: -4/-59 ; -8/-85. Demote loop-only id steps: -5/-18 ; -3/-5.
- Held loop id with both ends solid: +1/+2 ; 0/+12.

## "No organism gene" (review finding 4)
In the cause tables "no gene" means no organism gene by EC number: the frame never tries KEGG orthologs. The project's own
`gene_test` finds a gene for 12 of these steps (R03383, R07038, R01221 among them): +2 / +7 tuning, 0 / +3 on the 32 rows.

## Limits
- About 15 variants were tried on the tuning rows. Proposal 1 gets its pb gain from rows 1, 2, 11 and 14, and the 32-row
  check reaches it only through cysteine. Treat its size as an upper bound until a live batch.
- "Not in gold" is not "wrong"; only the sampled and listed steps were judged.
- The replay changes statuses only; the live pipeline's later passes (summaries, drawing, SBML) were not rerun.
- Unit tests not run: no code changed, worktree clean.

## Files and how to rerun (all in C:/t/slimfetch/j61/)
`bash run.sh <label> <script> [args]` (bounded wrapper). audit.py (`base C:/t/fast/m58/pb36/runs --set32
C:/t/fast/m58/set32/runs`; `ce01 C:/t/vis-runs/pb36/runs --set32 C:/t/vis-runs/final55/final55.out`), signals.py base,
rules.py (every variant), changes.py, sample.py, judge.py, csvout.py. link.tsv is KEGG `link/module/reaction`.
sample.py now redraws from all 23 rows; `sample_base.tsv` is the draw that was judged.

## Open questions for the product owner
1. Proposal 2: may a paper-stated step be dashed when no database step touches it?
2. Reactome frame steps are solid with no gene or pathway test beyond Reactome's own name match. Intended?
3. Next lever is absent steps (179 pb, 56 on the 32 rows), not the bar. Job for that?

## ERRORS.md row A44 (text only, not committed)
| A44 | Right steps stay possible | Job 61 audit on 1134335a: pb tuning rows 88 gold steps dashed (rows 1-9: 21, was 183 on ce01af6b), 179 absent | 45 of 88: the frame's map is wider than the pathway's name and `own_map` wants the exact title; 16: the map reaction has no EC so the gene test cannot run; solid steps are decided by source (reactome.py:134, plantcyc.py:108, agent_ground.py:149 need no map test) | none yet; three replayed proposals in C:/t/slimfetch/j61/RESULT.md, on top of job 60 together +16 found and -23 extra on pb tuning, +6 and -15 on the 32 rows | open |
